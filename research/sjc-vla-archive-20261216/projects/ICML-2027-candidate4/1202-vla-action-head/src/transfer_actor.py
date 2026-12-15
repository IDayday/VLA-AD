"""Resident ReCogDrive policy process for the pinned HUGSIM loop."""
import argparse
import hashlib
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
import traceback
from time import perf_counter

import numpy as np
import torch

import features_online
import features_native_il
from transfer_contract import FROZEN, MODEL_SEED, STATE_KEYS, runtime_path


def to_cpu(value):
    return value.detach().to("cpu", dtype=torch.float32).numpy() if isinstance(value, torch.Tensor) else np.asarray(value, dtype=np.float32)


def decide(args, pipe):
    scratch = runtime_path(args.scratch)
    scratch.mkdir(exist_ok=True, parents=True)
    features_online.TASK = scratch
    features_native_il.TASK = scratch
    sys.path.insert(0, str(FROZEN))
    from hg_observations import ObservationHistory, to_lidar

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    driver = features_online.FrozenReCogDrive("cuda:0")
    native = args.kind == "native"
    if native:
        policy = features_native_il.NativeIL(seed=MODEL_SEED)
    else:
        from policy import DrivingPolicy

        policy = DrivingPolicy(args.checkpoint, "cuda:0")
    pipe.send({"status": "READY", "device": torch.cuda.get_device_name(),
               "visible": os.getenv("CUDA_VISIBLE_DEVICES", ""), "torch": str(torch.__version__)})
    history = None
    while True:
        event, *request = pipe.recv()
        if event == "QUIT":
            return
        if event == "BEGIN":
            scenario, noise = request
            history = ObservationHistory(scenario)
            pipe.send({"status": "BEGIN"})
            continue
        if event != "STEP" or history is None:
            raise ValueError(f"Unknown actor event {event}")
        rgb, info, step = request
        if set(info) != set(STATE_KEYS) or rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected current RGB and causal ego inputs")
        started = perf_counter()
        payload = history.payload({"rgb": {"CAM_FRONT": rgb}}, info, step)
        case = {**payload["case"], "images": [rgb]}
        conditions = driver.one(case, tokens=2800 if native else 64)
        token = case["token"]
        z, mask, aux = (conditions[k] for k in ("z", "mask", "aux"))
        features_seconds = perf_counter() - started
        seed = int(hashlib.sha256(f"{token}|{MODEL_SEED}|{noise}".encode()).hexdigest()[:8], 16)
        if native:
            pred = policy.predict(z, aux, token, noise)
        else:
            z = torch.as_tensor(z, device="cuda:0", dtype=torch.float32).bfloat16().float()
            mask = torch.as_tensor(mask, device="cuda:0", dtype=torch.bool)
            aux = torch.as_tensor(aux, device="cuda:0", dtype=torch.float32)
            with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                pred = policy.from_features(z, mask, aux)
        plan = to_cpu(pred)
        if plan.shape != (8, 3) or not np.isfinite(plan).all():
            raise ValueError(f"Expected finite rear-axle poses [8,3] at {token}")
        reply = {"status": "STEP", "choice": 0, "plan": to_lidar(plan),
                 "native_plan": plan.tolist(), "milliseconds": (perf_counter() - started) * 1000,
                 "seed": seed, "token": token, "features_seconds": features_seconds,
                 "max_device_reserved_gib": torch.cuda.max_memory_reserved() / (2 ** 30)}
        if step == 0:
            reply["initial_rgb_sha256"] = hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()
            reply["initial_state_sha256"] = hashlib.sha256(to_cpu(aux).tobytes()).hexdigest()
            reply["initial_rgb_shape"] = list(rgb.shape)
        pipe.send(reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", required=True, type=int)
    parser.add_argument("--kind", choices=("native", "learned"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    with Connection(args.fd) as pipe:
        try:
            decide(args, pipe)
        except BaseException:
            pipe.send({"status": "FAILED", "error": traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
