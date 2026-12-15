"""Plan, extract and audit independently committed NAVSIM feature chunks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from features_data import FORMAT, NAVHARD_INDEX, NAVSIM_INDEX, SPLITS, SUPERVISED, TASK, read_json
from features_online import MODEL_INFO, FrozenReCogDrive, RawCases


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha_legacy(handle)


def _sha_legacy(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        handle.write("\n")


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def train_val_rows():
    original = read_json(NAVSIM_INDEX)
    rows = original["rows"]
    splits = {}
    for split in ("TRAIN", "TUNE", "TEST"):
        splits[split] = []
        for index in original["indices"][split]:
            row = rows[index]
            if row["global_index"] != index or row["population"] != split:
                raise ValueError(f"Source index/partition mismatch for {index}")
            fields = ("token", "session", "log_name", "raw_path", "frame_index", "sensor_root")
            splits[split].append({"index": index, **{key: row[key] for key in fields}})
    for by in ("token", "session"):
        a, b, c = ({row[by] for row in splits[split]} for split in ("TRAIN", "TUNE", "TEST"))
        if a & b or a & c or b & c:
            raise ValueError(f"Cross-split overlap in source index: {by}")
    return splits


def prepare(args):
    splits = train_val_rows() if any(s != "NAVHARD" for s in args.split) else {}
    if "NAVHARD" in args.split:
        splits["NAVHARD"] = read_json(NAVHARD_INDEX)["cases"]
    if args.tokens == 2800 and args.dtype != "float32":
        raise ValueError("Use float32 for the uncompressed published-head conditions")
    for split in args.split:
        dest = args.root / split
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{split}.{uuid.uuid4().hex}")
        tmp.mkdir()
        try:
            rows = splits[split]
            count = len(rows)
            if args.limit is not None:
                rows = rows[:args.limit]
            if split == "NAVHARD":
                rows.sort(key=lambda row: row["index"])
            else:
                rows.sort(key=lambda row: (row["raw_path"], row["frame_index"]))
            if len({row["token"] for row in rows}) != len(rows):
                raise ValueError(f"Duplicate token in {split}")
            chunks = []
            for start in range(0, len(rows), args.chunk_size):
                items = rows[start:start + args.chunk_size]
                name = f"chunk{start // args.chunk_size:05d}"
                input_path = tmp / f"{name}.json"
                write_json(input_path, items)
                chunks.append({"name": name, "count": len(items), "sha256": sha(input_path)})
            source = NAVHARD_INDEX if split == "NAVHARD" else NAVSIM_INDEX
            plan = {
                "format": FORMAT, "split": split, "tokens": args.tokens, "width": 384,
                "dtype": args.dtype, "supervised": split in SUPERVISED,
                "count": len(rows), "full_count": count, "chunks": chunks,
                "source_index": {"path": str(source), "sha256": sha(source)},
                "source_model_manifest": {"path": str(MODEL_INFO), "sha256": sha(MODEL_INFO)},
            }
            plan["code"] = {name: sha(TASK / "src" / name)
                            for name in ("features_pack.py", "features_online.py", "features_data.py")}
            write_json(tmp / "plan.json", plan)
            if dest.exists():
                if read_json(dest / "plan.json") != plan:
                    raise ValueError(f"Existing plan differs: {dest}")
            else:
                tmp.rename(dest)
            print(f"{split}: {len(rows)}/{count} scenes, {len(chunks)} chunks", flush=True)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)


def receipt_ok(folder, item):
    path = folder / "complete.json"
    if not path.is_file():
        return False
    receipt = read_json(path)
    if receipt["plan_sha256"] != item["sha256"] or receipt["count"] != item["count"]:
        raise ValueError(f"Invalid receipt: {path}")
    for name in receipt["files"]:
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    return True


def chunk_extract(model, cases, split_dir, item, config):
    folder = split_dir / item["name"]
    if receipt_ok(folder, item):
        return
    source_path = split_dir / (item["name"] + ".json")
    if sha(source_path) != item["sha256"]:
        raise ValueError(f"Changed chunk input {source_path}")
    rows = read_json(source_path)
    if len(rows) != item["count"]:
        raise ValueError(f"Changed chunk size {source_path}")

    temp = split_dir / f".{item['name']}.{uuid.uuid4().hex}"
    temp.mkdir()
    begin = time.monotonic()
    try:
        supervised = config["supervised"]
        names = ["z", "mask", "aux"] + (["gt"] if supervised else [])
        arrays = {key: [] for key in names}
        tiles = []
        times = []
        with ThreadPoolExecutor(1) as loader:
            future = loader.submit(cases.one, rows[0], supervised=supervised)
            for offset, row in enumerate(rows):
                started = time.monotonic()
                case, gt = future.result()
                if offset + 1 < len(rows):
                    future = loader.submit(cases.one, rows[offset + 1], supervised=supervised)
                out = model.one(case, config["tokens"])
                if gt is not None:
                    out["gt"] = gt
                if not np.isfinite(out["aux"]).all() or (supervised and not np.isfinite(gt).all()):
                    raise ValueError(f"Invalid state for {row['token']}")
                for name in names:
                    arrays[name].append(out[name])
                tiles.append(out["visual_tiles"])
                times.append(time.monotonic() - started)
        outputs = {key: np.stack(values) for key, values in arrays.items()}
        if config["dtype"] == "bfloat16":
            outputs["z"] = torch.from_numpy(outputs["z"]).bfloat16().view(torch.uint16).numpy()
        outputs["index"] = np.asarray([row["index"] for row in rows], np.int64)
        outputs["token"] = np.asarray([row["token"].encode("ascii") for row in rows], dtype="S16")
        outputs["tiles"] = np.asarray(tiles, np.uint8)
        for key, array in outputs.items():
            with (temp / f"{key}.npy").open("xb") as handle:
                np.save(handle, array, allow_pickle=False)
        receipt = {
            "count": len(rows), "split": config["split"], "plan_sha256": item["sha256"],
            "tokens": config["tokens"], "dtype": config["dtype"], "created": stamp(),
            "transformers": sys.modules["transformers"].__version__, "torch": str(torch.__version__),
            "device": str(torch.cuda.get_device_name()),
            "seconds": time.monotonic() - begin,
            "per_sample_seconds": times,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
            "files": [f"{key}.npy" for key in outputs],
        }
        write_json(temp / "complete.json", receipt)
        try:
            temp.rename(folder)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not receipt_ok(folder, item):
                raise
        print(config["split"], item["name"], len(rows), round(receipt["seconds"], 3), flush=True)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def plan_jobs(root, splits, tune_every):
    configs = {}
    for split in splits:
        split_dir = root / split
        config = read_json(split_dir / "plan.json")
        if any(sha(TASK / "src" / name) != digest for name, digest in config.get("code", {}).items()):
            raise ValueError(f"Feature source changed after planning {split_dir}")
        configs[split] = [(split_dir, item, config) for item in config["chunks"]]
    if tune_every and "TRAIN" in configs and "TUNE" in configs:
        train, tune = configs.pop("TRAIN"), configs.pop("TUNE")
        first = []
        for j in range(max((len(train) + tune_every - 1) // tune_every, len(tune))):
            first.extend(train[tune_every * j:tune_every * (j + 1)])
            first.extend(tune[j:j + 1])
        return first + [job for jobs in configs.values() for job in jobs]
    return [job for jobs in configs.values() for job in jobs]


def retry_chunk(model, source, split_dir, item, config):
    for retry in range(4):
        try:
            chunk_extract(model, source, split_dir, item, config)
            return
        except OSError as error:
            if retry == 3 or error.errno not in (errno.ESTALE, errno.EAGAIN, errno.ETIMEDOUT, errno.EIO):
                raise
            time.sleep(2 ** retry)


def worker(args):
    jobs = plan_jobs(args.root, args.split, args.tune_every)[args.rank::args.world]
    jobs = [job for job in jobs if not receipt_ok(job[0] / job[1]["name"], job[1])]
    if not jobs:
        return
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = FrozenReCogDrive("cuda:0")
    source = RawCases(max_logs=args.max_logs)
    for split_dir, item, config in jobs:
        retry_chunk(model, source, split_dir, item, config)


def launch(args):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if devices == [""]:
        devices = [str(device) for device in range(torch.cuda.device_count())]
    if len(devices) != args.gpus or len(set(devices)) != len(devices):
        raise ValueError(f"Expected {args.gpus} distinct visible devices, found {devices}")
    if not 0 <= args.node_rank < args.nodes:
        raise ValueError("Invalid node rank")
    local_world = len(devices) * args.processes_per_device
    logs = args.root / "launches" / f"{args.node_rank}-{uuid.uuid4().hex[:10]}"
    logs.mkdir(parents=True, exist_ok=False)
    jobs = plan_jobs(args.root, args.split, args.tune_every)
    owned = [job for offset, job in enumerate(jobs)
             if offset % (args.nodes * local_world) // local_world == args.node_rank]
    total = sum(item["count"] for _, item, _ in owned)
    publish = None
    if total and os.getenv("COMPUTE_POOL_RUN_DIR"):
        sys.path.insert(0, "/mnt/workspace/compute-pool")
        from poollib.monitor import progress as publish
    previous = None
    children = []
    try:
        for local in range(local_world):
            rank = args.node_rank * local_world + local
            cmd = [
                sys.executable, "-u", "-B", __file__, "worker", "--root", str(args.root),
                "--split", *args.split, "--rank", str(rank), "--world", str(args.nodes * local_world),
                "--tune-every", str(args.tune_every), "--max-logs", str(args.max_logs),
            ]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[local % len(devices)])
            env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            with (logs / f"rank{rank:04d}.log").open("x") as handle:
                process = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env)
            children.append((rank, process))
        while True:
            states = [(rank, process.poll()) for rank, process in children]
            failures = [(rank, code) for rank, code in states if code not in (0, None)]
            if failures:
                raise RuntimeError(f"Workers failed {failures}. See {logs}")
            done = sum(item["count"] for path, item, _ in owned
                       if receipt_ok(path / item["name"], item))
            if done != previous:
                print(f"Committed {done}/{total} scenes", flush=True)
                previous = done
            if publish is not None:
                publish(done, total, "reCogDrive_features")
            if all(code == 0 for rank, code in states):
                break
            time.sleep(3)
    finally:
        for _, process in children:
            if process.poll() is None:
                process.terminate()
        for _, process in children:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def status(args):
    for split in args.split:
        path = args.root / split
        config = read_json(path / "plan.json")
        done = [item for item in config["chunks"] if receipt_ok(path / item["name"], item)]
        print(f"{split}: {sum(item['count'] for item in done)}/{config['count']} rows, "
              f"{len(done)}/{len(config['chunks'])} chunks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subs.add_parser("prepare")
    prepare_parser.add_argument("--tokens", type=int, choices=[32, 64, 2800], default=64)
    prepare_parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    prepare_parser.add_argument("--limit", type=int)
    prepare_parser.add_argument("--chunk-size", type=int, default=128)
    launch_parser = subs.add_parser("launch")
    launch_parser.add_argument("--gpus", type=int, choices=[1, 16], required=True)
    launch_parser.add_argument("--processes-per-device", type=int, choices=[1, 2, 3, 4], default=1)
    launch_parser.add_argument("--node-rank", type=int, default=0)
    launch_parser.add_argument("--nodes", type=int, default=1)
    worker_parser = subs.add_parser("worker")
    worker_parser.add_argument("--rank", type=int, required=True)
    worker_parser.add_argument("--world", type=int, required=True)
    status_parser = subs.add_parser("status")
    for item in (prepare_parser, launch_parser, worker_parser, status_parser):
        item.add_argument("--root", type=Path, required=True)
        item.add_argument("--split", choices=sorted(SPLITS), nargs="+", required=True)
    for item in (launch_parser, worker_parser):
        item.add_argument("--tune-every", type=int, default=4)
        item.add_argument("--max-logs", type=int, default=2)
    args = parser.parse_args()
    args.root = args.root.resolve()
    runtime = TASK / "runtime"
    if (args.root == runtime or not args.root.is_relative_to(runtime)
            or not args.root.relative_to(runtime).parts[0].startswith("features")):
        parser.error("Write outputs under runtime/features* in the task package")
    if len(args.split) != len(set(args.split)):
        parser.error("Split names must be unique")
    if args.command == "prepare" and (args.chunk_size < 1 or args.limit is not None and args.limit < 1):
        parser.error("--chunk-size and --limit must be positive")
    if args.command in ("worker", "launch") and (args.max_logs < 1 or args.tune_every < 0):
        parser.error("--max-logs must be positive and --tune-every must be nonnegative")
    {"prepare": prepare, "launch": launch, "worker": worker, "status": status}[args.command](args)


if __name__ == "__main__":
    main()
