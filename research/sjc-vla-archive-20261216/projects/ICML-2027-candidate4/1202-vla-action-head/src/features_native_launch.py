"""Launch and merge a complete native ReCogDrive IL prediction split on DLC."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from features_data import TASK, PackedVLA, read_json
from features_navhard import NavHardCases
from features_online import MODEL_INFO
from features_pack import sha, train_val_rows


SCRIPT = Path(__file__).with_name("features_native_il.py")


def inspect_rank(folder, rank, tokens, recipe):
    prediction_file = folder / f"features_rank{rank:03d}.json"
    receipt_file = prediction_file.with_suffix(".receipt.json")
    if not prediction_file.is_file() or not receipt_file.is_file():
        return None
    plans = read_json(prediction_file)
    receipt = read_json(receipt_file)
    required = {key: recipe[key] for key in ("split", "world", "seed", "noise")}
    required.update(rank=rank, count=len(tokens), input_shape=[2800, 384], num_ddim_steps=5)
    if any(receipt[key] != value for key, value in required.items()):
        raise ValueError(f"Rank history disagrees with frozen recipe: {receipt_file}")
    if plans.keys() != set(tokens) or {item["token"] for item in receipt["per_scene"]} != set(tokens):
        raise ValueError(f"Rank coverage mismatch: {prediction_file}")
    arrays = np.asarray(list(plans.values()), dtype=np.float64)
    if arrays.shape != (len(tokens), 8, 3) or not np.isfinite(arrays).all():
        raise ValueError(f"Rank contains invalid poses: {prediction_file}")
    return plans, receipt


def expected_order(args):
    if args.feature_root:
        pack = PackedVLA(args.feature_root, args.split)
        if pack.feature_shape != (2800, 384):
            raise ValueError("The native head needs all 2,800 projection positions")
        tokens = []
        for folder, receipt in pack.chunks:
            array = np.load(folder / "token.npy", mmap_mode="r", allow_pickle=False)
            if array.shape != (receipt["count"],):
                raise ValueError(f"Invalid token array {folder}")
            tokens.extend(token.decode("ascii") for token in array)
        return tokens
    if args.split == "NAVHARD":
        return list(NavHardCases().cases)
    rows = train_val_rows()[args.split]
    rows.sort(key=lambda row: (row["raw_path"], row["frame_index"]))
    return [row["token"] for row in rows]


def atomic_json(path, data):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, allow_nan=False)
            handle.write("\n")
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def report(root, results, recipe, identity, wall_seconds):
    merged = {}
    timings = []
    for plans, receipt in results:
        if merged.keys() & plans.keys():
            raise ValueError("Duplicate token across prediction ranks")
        merged.update(plans)
        timings.extend(receipt["per_scene"][1:])
    if set(merged) != set(identity):
        raise ValueError("Merged predictions have incomplete token coverage")
    output = root / "features_predictions.json"
    atomic_json(output, {token: merged[token] for token in identity})
    atomic_json(root / "complete.json", {
        "status": "COMPLETE_NATIVE_RECOGDRIVE_IL_PREDICTIONS",
        "recipe": recipe, "predictions": str(output), "predictions_sha256": sha(output),
        "count": len(merged), "wall_s_on_this_launch": wall_seconds,
        "warm_sample_timings": len(timings),
        "frontend_p50_s": float(np.median([r["frontend_s"] for r in timings])),
        "head_p50_s": float(np.median([r["head_s"] for r in timings])),
        "head_p95_s": float(np.quantile([r["head_s"] for r in timings], .95)),
        "peak_reserved_gib_per_worker": max(receipt["peak_reserved_gib"] for _, receipt in results),
    })


def launch(args):
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = mask.split(",") if mask else [str(i) for i in range(torch.cuda.device_count())]
    if len(visible) != 16 or len(set(visible)) != 16:
        raise ValueError(f"Expected 16 distinct allocated devices, got {visible}")
    world = 16 * args.processes_per_device
    identity = expected_order(args)
    if len(identity) != len(set(identity)):
        raise ValueError("Duplicate source tokens")
    model = read_json(MODEL_INFO)["IL_checkpoint"]
    if sha(Path(model["path"])) != model["sha256"]:
        raise ValueError("Unexpected published IL checkpoint")
    recipe = {
        "split": args.split, "world": world, "seed": args.seed, "noise": args.noise,
        "devices": visible, "feature_root": str(args.feature_root) if args.feature_root else None,
        "native_script_sha256": sha(SCRIPT),
        "frontend_script_sha256": sha(SCRIPT.with_name("features_online.py")),
        "token_count": len(identity), "published_IL_checkpoint": model,
    }
    root = args.output.resolve()
    expected = [identity[rank::world] for rank in range(world)]
    root.mkdir(exist_ok=True, parents=True)
    plan = root / "plan.json"
    if plan.exists():
        if read_json(plan) != recipe:
            raise ValueError(f"Cannot resume with a different launch recipe: {root}")
    else:
        atomic_json(plan, recipe)
    if (root / "complete.json").exists():
        done = read_json(root / "complete.json")
        if (done["recipe"] != recipe or done["count"] != len(identity)
                or sha(root / "features_predictions.json") != done["predictions_sha256"]):
            raise ValueError("Merged receipt changed")
        return
    if (root / "features_predictions.json").exists():
        (root / "features_predictions.json").rename(root / f"incomplete-{uuid.uuid4().hex}.json")

    log_dir = root / f"launch-{uuid.uuid4().hex[:12]}"
    log_dir.mkdir()
    publish = None
    if os.getenv("COMPUTE_POOL_RUN_DIR"):
        sys.path.insert(0, "/mnt/workspace/compute-pool")
        from poollib.monitor import progress as publish
    started = time.monotonic()
    children = {}
    completed = {}
    try:
        for rank in range(world):
            previous = inspect_rank(root, rank, expected[rank], recipe)
            if previous is not None:
                completed[rank] = previous
                continue
            path = root / f"features_rank{rank:03d}.json"
            for stale in (path, path.with_suffix(".receipt.json")):
                if stale.exists():
                    stale.rename(log_dir / f"incomplete-{stale.name}")
            cmd = [
                sys.executable, "-u", "-B", str(SCRIPT), "--split", args.split,
                "--output", str(path), "--seed", str(args.seed), "--noise", str(args.noise),
                "--rank", str(rank), "--world", str(world),
            ]
            if args.feature_root:
                cmd.extend(["--feature-root", str(args.feature_root)])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible[rank % 16],
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            with (log_dir / f"rank{rank:03d}.log").open("x") as log:
                children[rank] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        previous = -1
        while len(completed) != world:
            for rank, process in children.items():
                code = process.poll()
                if code is None or rank in completed:
                    continue
                if code:
                    raise RuntimeError(f"Native IL rank {rank} failed with {code}; see {log_dir}")
                result = inspect_rank(root, rank, expected[rank], recipe)
                if result is None:
                    raise RuntimeError(f"Native IL rank {rank} did not publish results")
                completed[rank] = result
            count = sum(len(expected[rank]) for rank in completed)
            if count != previous:
                print(f"Committed {count}/{len(identity)} trajectories", flush=True)
                previous = count
            if publish is not None:
                publish(count, len(identity), f"original_IL_{args.split}")
            if len(completed) != world:
                time.sleep(5)
        report(root, list(completed.values()), recipe, identity, time.monotonic() - started)
    finally:
        for process in children.values():
            if process.poll() is None:
                process.terminate()
        for process in children.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("TUNE", "TEST", "NAVHARD"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--feature-root", type=Path)
    parser.add_argument("--processes-per-device", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--noise", type=int, default=0)
    args = parser.parse_args()
    runtime = TASK / "runtime"
    folder = args.output.resolve()
    if folder == runtime or not folder.is_relative_to(runtime) or not folder.relative_to(runtime).parts[0].startswith("features"):
        parser.error("Use a dedicated runtime/features* path within the task")
    args.output = folder
    if args.feature_root is not None:
        args.feature_root = args.feature_root.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)


if __name__ == "__main__":
    main()
