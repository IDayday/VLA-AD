"""Real HUGSIM native-IL and strict raw-1536 policy actors."""
import argparse
import hashlib
import importlib
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
import traceback
from time import perf_counter

import numpy as np
import torch

from features_data import TASK
from transfer_contract import FROZEN, MODEL_SEED, STATE_KEYS, runtime_path


def as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", dtype=torch.float32).numpy()
    return np.asarray(value, dtype=np.float32)


class FirstInput:
    """Record the first processed camera and effective prompt without changing them."""

    def __init__(self, prepare, padding):
        self.prepare = prepare
        self.padding = padding
        self.signature = None

    def __call__(self, case):
        inputs, aux = self.prepare(case)
        if self.signature is None:
            valid = inputs["attention_mask"][0].bool()
            n_valid = int(valid.sum())
            placement = torch.arange(valid.numel()) < n_valid
            if self.padding == "left":
                placement = placement.flip(0)
            if not torch.equal(valid, placement):
                raise ValueError(f"Unexpected {self.padding} padding at {case['token']}")
            token_ids = inputs["input_ids"][0, valid]
            positions = inputs["position_ids"][0, valid]
            if not torch.equal(positions, torch.arange(n_valid)):
                raise ValueError("Effective prompt RoPE positions changed")
            self.signature = {
                "camera_tensor_sha256": hashlib.sha256(
                    inputs["pixel_values"].contiguous().view(torch.uint16).numpy().tobytes()
                ).hexdigest(),
                "effective_prompt_sha256": hashlib.sha256(token_ids.numpy().tobytes()).hexdigest(),
                "rope_positions_sha256": hashlib.sha256(positions.numpy().tobytes()).hexdigest(),
                "valid_tokens": n_valid,
                "valid_offset": valid.numel() - n_valid if self.padding == "left" else 0,
                "padding": self.padding,
            }
        return inputs, aux


def drive(args, pipe):
    scratch = runtime_path(args.scratch)
    sys.path.insert(0, str(FROZEN))
    from hg_observations import ObservationHistory, to_lidar

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native = args.kind == "native"
    device = "cuda:0"
    if native:
        import features_native_il
        import features_online

        features_online.TASK = features_native_il.TASK = scratch
        frontend = features_online.FrozenReCogDrive(device)
        signature = FirstInput(frontend.prepare, "left")
        frontend.prepare = signature
        policy = features_native_il.NativeIL(seed=MODEL_SEED)
    else:
        from raw_vlm import RawVLM, RawVLMHUGSIM

        policy_type = importlib.import_module(args.policy_module).DrivingPolicy
        if policy_type.feature_width != args.feature_width or args.feature_width != 1536:
            raise ValueError("The strict actor must declare 1536 input features")
        policy = policy_type(args.checkpoint, device)
        # The exact existing RawVLM cache setup only accepts a raw_vlm root.
        relative = scratch.relative_to(TASK / "runtime")
        runtime = TASK / "runtime" / ("raw_vlm_" + relative.parts[0]) / Path(*relative.parts[1:])
        frontend = RawVLM(device, runtime=runtime)
        signature = FirstInput(frontend.inputs.prepare, "right")
        frontend.inputs.prepare = signature
    pipe.send({"status": "READY", "device": torch.cuda.get_device_name(),
               "visible": os.getenv("CUDA_VISIBLE_DEVICES", ""), "torch": str(torch.__version__),
               "policy_module": args.policy_module, "feature_width": args.feature_width,
               "observation_placement": signature.padding})
    history = None
    while True:
        event, *request = pipe.recv()
        if event == "QUIT":
            return
        if event == "BEGIN":
            scenario, noise = request
            history = ObservationHistory(scenario) if native else RawVLMHUGSIM(frontend, scenario)
            signature.signature = None
            pipe.send({"status": "BEGIN"})
            continue
        if event != "STEP" or history is None:
            raise ValueError(f"Unexpected actor event {event}")
        rgb, state, step = request
        if set(state) != set(STATE_KEYS) or rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected current CAM_FRONT and the six causal simulator state fields")
        obs = {"rgb": {"CAM_FRONT": rgb}}
        started = perf_counter()
        if native:
            case = {**history.payload(obs, state, step)["case"], "images": [rgb]}
            token = case["token"]
            conditions = frontend.one(case, tokens=2800)
        else:
            conditions = history.one(obs, state, step)
            token = conditions["token"]
        z, mask, aux = (conditions[key] for key in ("z", "mask", "aux"))
        if native:
            expected = (2800, 384)
        else:
            expected = (64, 1536)
            if z.dtype != torch.bfloat16 or mask.dtype != torch.bool:
                raise ValueError("Raw VLM cache and live features must use the same BF16 slots and boolean mask")
        if tuple(z.shape) != expected or tuple(mask.shape) != expected[:1] or tuple(aux.shape) != (24,):
            raise ValueError(f"Invalid VLM or ego input at {token}")
        tiles = int(conditions["visual_tiles"])
        n_valid = int(mask.sum())
        if not native:
            expected_mask = torch.arange(64, device=device)
            expected_mask = (expected_mask < 4 * tiles) | (expected_mask >= 52)
            if n_valid != 4 * tiles + 12 or not torch.equal(mask, expected_mask) or not bool(torch.isfinite(z).all()):
                raise ValueError(f"Invalid right-padded visual/text slots at {token}")
        features_seconds = perf_counter() - started
        seed = int(hashlib.sha256(f"{token}|{MODEL_SEED}|{noise}".encode()).hexdigest()[:8], 16)
        if native:
            pred = policy.predict(z, aux, token, noise)
        else:
            with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                pred = policy.from_features(z.float(), mask, aux)
        plan = as_numpy(pred)
        if plan.shape != (8, 3) or not np.isfinite(plan).all():
            raise ValueError(f"Invalid single rear-axle plan at {token}")
        control = to_lidar(plan)
        reply = {
            "status": "STEP", "choice": 0, "plan": control, "native_plan": plan.tolist(),
            "control_waypoints": control.tolist(), "token": token, "seed": seed,
            "milliseconds": (perf_counter() - started) * 1000, "features_seconds": features_seconds,
            "feature_shape": list(expected), "active_slots": n_valid, "visual_tiles": tiles,
            "max_device_reserved_gib": torch.cuda.max_memory_reserved() / (2 ** 30),
        }
        if step == 0:
            canonical_state = {key: np.asarray(state[key]).tolist() for key in STATE_KEYS}
            reply.update(
                initial_rgb_sha256=hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest(),
                initial_rgb_shape=list(rgb.shape),
                initial_state_sha256=hashlib.sha256(as_numpy(aux).tobytes()).hexdigest(),
                initial_simulator_state_sha256=hashlib.sha256(
                    json.dumps(canonical_state, sort_keys=True, allow_nan=False).encode()
                ).hexdigest(),
                **signature.signature,
            )
        pipe.send(reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--kind", choices=("native", "learned"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--policy-module")
    parser.add_argument("--feature-width", type=int, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    with Connection(args.fd) as pipe:
        try:
            drive(args, pipe)
        except BaseException:
            pipe.send({"status": "FAILED", "error": traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
