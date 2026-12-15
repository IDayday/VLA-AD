"""Generate a strict previous-observation reference on formal requests."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from credit_inertia import CACHE, PLAN, identity, publish, read
from credit_inertia_formal_data import SCOPES, SELECTED, frame_window, locked, population, previous_sensor, vehicle_schedule
from credit_inertia_history import history_from_three


def fixture(rows):
    chain = {next(row["chain"] for row in rows if row["synthetic"] == synthetic) for synthetic in (False, True)}
    return [row for row in rows if row["chain"] in chain]


def one_rank(rows, args):
    import torch
    from spatial_vlm import SpatialEncoder
    from spatial_vlm_formal import FrozenSpatialPolicy
    from spatial_vlm_head import SpatialFrame
    from vlm_prefix import ReCogDrivePrefix, configure_runtime

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configure_runtime(CACHE / "formal-history-runtime")
    indexes = np.array_split(np.arange(len(rows)), args.world)[args.rank]
    dest = args.output / f"rank-{args.rank:02d}.npz"
    receipt = dest.with_suffix(".json")
    contract = {"scope": args.scope, "rank": args.rank, "world": args.world, "indices": indexes.tolist(),
                "formal_weights_sha256": None if args.fixture else identity(SELECTED), "fixture": args.fixture}
    if receipt.is_file():
        if read(receipt) != {"status": "PASS", "contract": contract, "sha256": identity(dest)}:
            raise ValueError("A different historical inference was already accepted")
        return
    dev = torch.device("cuda:0")
    prefix_encoder = ReCogDrivePrefix(str(dev))
    spatial = SpatialEncoder(str(dev))
    policy = FrozenSpatialPolicy(read(PLAN)["model"], dev)
    commands, previous = [], []
    for offset in range(0, len(indexes), 16):
        pending, prefix, grid, camera, aux = [], [], [], [], []
        for i in indexes[offset:offset+16]:
            row = rows[i]
            index, frames = frame_window(row)
            ticks, valid = vehicle_schedule(row, frames)
            previous.append(ticks[-2].token)
            commands.append(-1)
            sensor = previous_sensor(row, frames, index) if valid else None
            if sensor is None:
                continue
            image, calibration = sensor
            features = prefix_encoder.encode(image, history_from_three(frames[:3]))
            vision, _ = spatial.encode(image)
            prefix.append(features["prefix"])
            grid.append(vision)
            camera.append(calibration)
            aux.append(features["aux"])
            pending.append(len(commands) - 1)
        if pending:
            p, g, c, a = [torch.as_tensor(np.stack(v), device=dev) for v in (prefix, grid, camera, aux)]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                chosen, menu = policy.decide(SpatialFrame(p, g, c), a)
            if menu.shape != (len(pending), 64) or not (chosen[:, None] == menu).any(1).all():
                raise ValueError("The prior policy changed its own disclosed K64 menu")
            for j, action in zip(pending, chosen.cpu().numpy(), strict=True):
                commands[j] = int(action)
    np.savez_compressed(dest, token=np.array([rows[i]["token"] for i in indexes]),
                        index=indexes, previous_token=np.asarray(previous), action_id=np.asarray(commands, dtype=np.int16))
    publish(receipt, {"status": "PASS", "contract": contract, "sha256": identity(dest)})


def launch(rows, use_history, args):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if len(devices) != args.world or len(set(devices)) != args.world:
        raise ValueError("The registered GPU assignment changed")
    tokens = [row["token"] for row in rows]
    args.output.mkdir(parents=True, exist_ok=True)
    if use_history:
        jobs = []
        for rank, dev in enumerate(devices):
            log = (args.output / f"worker-{rank:02d}.log").open("a")
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:], "--rank", str(rank)]
            worker = subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": dev}, stdout=log, stderr=subprocess.STDOUT)
            jobs.append((worker, log))
        codes = []
        for job, log in jobs:
            codes.append(job.wait())
            log.close()
        if any(codes):
            raise RuntimeError(f"Historical reference failed by rank {codes}")
        pieces = []
        for rank in range(args.world):
            dest = args.output / f"rank-{rank:02d}.npz"
            if read(dest.with_suffix(".json"))["sha256"] != identity(dest):
                raise ValueError("Altered historical rank data")
            with np.load(dest, allow_pickle=False) as src:
                pieces.append({key: src[key] for key in src.files})
        result = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
        if result["token"].tolist() != tokens or not np.array_equal(result["index"], np.arange(len(rows))):
            raise ValueError("Historical candidate output differs from the registered formal observations")
    else:
        result = {"token": np.asarray(tokens), "index": np.arange(len(rows)), "previous_token": np.full(len(rows), ""),
                  "action_id": np.full(len(rows), -1, dtype=np.int16)}
    output = args.output / "previous.npz"
    np.savez_compressed(output, **result)
    publish(args.output / "PASS.json", {"status": "PASS", "scope": args.scope, "sha256": identity(output),
            "formal_weights_sha256": None if args.fixture else identity(SELECTED), "fixture": args.fixture,
            "requests": len(rows), "prior_actions": int((result["action_id"] >= 0).sum()),
            "history_only": True, "enabled": use_history})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=SCOPES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--world", type=int, default=16)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(CACHE) or args.world != (1 if args.fixture else 16) or (
            args.fixture and args.scope != "NAVHARD"):
        parser.error("Use a task-local path, 16 GPUs, or the one-GPU NavHard plumbing fixture")
    rows = population(args.scope)
    if not args.fixture:
        locked()
    use_history = True  # Produce the common strict-reference interface independently of the frozen beta.
    if args.fixture:
        rows = fixture(rows)
    if args.rank is None:
        launch(rows, use_history, args)
    elif use_history:
        one_rank(rows, args)


if __name__ == "__main__":
    main()
