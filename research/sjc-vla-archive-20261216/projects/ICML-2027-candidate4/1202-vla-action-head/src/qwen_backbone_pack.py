"""Prepare and extract front-only Qwen observations from this task's raw input plans."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep
import uuid

import numpy as np
import torch

from features_data import TASK, read_json
from features_online import RawCases
from features_pack import sha
from qwen_backbone import QwenBackbone, SLOTS, binding, runtime_path


COUNTS = {"TRAIN": 85813, "TUNE": 17475, "TEST": 12146, "NAVHARD": 5912}
SOURCE = TASK / "runtime/raw_vlm_causal_v1"
SMALL = TASK / "runtime/corpus-raw-smoke"
FORMAT = "qwen-drive-4b-front-only-raw-v1"
SOURCE_FILES = ("qwen_backbone.py", "qwen_backbone_pack.py", "features_online.py", "features_data.py")


def write_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, separators=(",", ":"), allow_nan=False)
        handle.write("\n")


def load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def environment():
    import transformers

    return {"python": sys.version.split()[0], "torch": str(torch.__version__), "cuda_sdk": torch.version.cuda,
            "transformers": transformers.__version__}


def source_rows(split, root=SOURCE):
    path = root / split / "plan.json"
    original = read_json(path)
    if original["split"] != split or original["count"] != COUNTS[split] or original["engineering_only"]:
        raise ValueError("Expected this task's complete raw observation plan")
    for chunk in original["chunks"]:
        item = path.parent / f"{chunk['name']}.json"
        if sha(item) != chunk["sha256"]:
            raise ValueError(f"Frozen raw input manifest changed: {item}")
        rows = read_json(item)
        if len(rows) != chunk["count"]:
            raise ValueError(f"Wrong raw input count in {item}")
        yield rows


def smoke_subset(split, blocks):
    if split in ("TRAIN", "TUNE"):
        ids = load(SMALL / split / "index.npy")
        if split == "TRAIN":
            near = load(SMALL / split / "partners.npy")
            valid = np.flatnonzero(near[:, 0] >= 0)[:4]
            wanted = set(ids[np.r_[valid, near[valid, 0]]].tolist())
        else:
            wanted = set(ids[:3].tolist())
        return [[row for block in blocks for row in block if row["index"] in wanted]]
    rows = [row for block in blocks for row in block]
    if split == "NAVHARD":
        return [[next(row for row in rows if len(row["token"]) == length) for length in (16, 17)]]
    return [rows[:2]]


def prepare(args):
    root = runtime_path(args.root)
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    stamp = binding(verify_weights=True)
    tmp = root.with_name(f".{root.name}-{uuid.uuid4().hex}")
    tmp.mkdir()
    try:
        for split in args.split:
            path = tmp / split
            path.mkdir()
            counts = Counter()
            tokens, indices = set(), set()
            rows_by_chunk = list(source_rows(split))
            for original in rows_by_chunk:
                for row in original:
                    token, index = row["token"], row["index"]
                    if (not isinstance(token, str) or not token or token in tokens or index in indices
                            or split == "NAVHARD" and len(token) != (17 if row["synthetic"] else 16)):
                        raise ValueError(f"Unexpected full raw key at {split}/{token}")
                    tokens.add(token)
                    indices.add(index)
                    counts[len(token)] += 1
            if len(tokens) != COUNTS[split] or (split == "NAVHARD" and counts != {16: 450, 17: 5462}):
                raise ValueError(f"Incomplete or truncated source key population: {split}/{counts}")
            rows_by_chunk = smoke_subset(split, rows_by_chunk) if args.smoke else rows_by_chunk
            chunks = []
            for i, rows in enumerate(rows_by_chunk):
                name = f"chunk{i:05d}"
                file = path / f"{name}.json"
                write_json(file, rows)
                chunks.append({"name": name, "count": len(rows), "sha256": sha(file)})
            plan = {"format": FORMAT, "split": split, "tokens": SLOTS, "width": stamp["observed_width_from_config"],
                    "dtype": "bfloat16", "supervised": False, "full_count": COUNTS[split],
                    "count": sum(c["count"] for c in chunks), "engineering": args.smoke,
                    "source_full_key_lengths": dict(counts), "chunks": chunks,
                    "source_plan": {"path": str(SOURCE / split / "plan.json"), "sha256": sha(SOURCE / split / "plan.json")},
                    "source_code": {name: sha(TASK / "src" / name) for name in SOURCE_FILES},
                    "backbone": stamp, "environment": environment()}
            write_json(path / "plan.json", plan)
            print(f"{split}: {plan['count']} prepared observations; source key lengths={dict(counts)}", flush=True)
        tmp.rename(root)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def input_rows(folder, item):
    path = folder / f"{item['name']}.json"
    if sha(path) != item["sha256"]:
        raise ValueError(f"Input chunk changed: {path}")
    rows = read_json(path)
    if len(rows) != item["count"]:
        raise ValueError("Wrong new input count")
    return rows


def accept(folder, item, plan, plan_hash, *, checksums=False):
    out = folder / item["name"]
    meta = out / "complete.json"
    if not meta.exists():
        return None
    proof = read_json(meta)
    if (proof["count"], proof["width"], proof["input_sha256"], proof["plan_sha256"]) != (
        item["count"], plan["width"], item["sha256"], plan_hash
    ):
        raise ValueError(f"Block identity mismatch: {out}")
    if checksums:
        for name, digest in proof["files"].items():
            if sha(out / name) != digest:
                raise ValueError(f"Committed feature array changed: {out}/{name}")
    return proof


def extract(runner, raw, file_dir, item, plan, plan_hash):
    rows = input_rows(file_dir, item)
    out = file_dir / item["name"]
    tmp = file_dir / f".{item['name']}-{uuid.uuid4().hex}"
    tmp.mkdir()
    timings, zs, masks, auxes, grids = [], [], [], [], []
    forward_seconds, io_seconds = [], []
    start = monotonic()
    try:
        for row in rows:
            now = monotonic()
            case, gt = raw.one(row, supervised=False)
            got = monotonic()
            if gt is not None or case["token"] != row["token"]:
                raise ValueError("Expected causal observations and exact untruncated token")
            result = runner.one(case)
            finish = monotonic()
            timings.append(finish - now)
            forward_seconds.append(finish - got)
            io_seconds.append(got - now)
            zs.append(result["z"]); masks.append(result["mask"]); auxes.append(result["aux"])
            grids.append(result["source_image_grid"])
        values = {"z": np.stack(zs), "mask": np.stack(masks), "aux": np.stack(auxes),
                  "source_grid": np.asarray(grids, dtype=np.int16),
                  "token": np.asarray([r["token"] for r in rows], dtype=str),
                  "index": np.asarray([r["index"] for r in rows], dtype=np.int64)}
        for label, value in values.items():
            np.save(tmp / f"{label}.npy", value, allow_pickle=False)
        if np.load(tmp / "token.npy", allow_pickle=False).tolist() != [r["token"] for r in rows]:
            raise ValueError("A scene token failed its exact storage round trip")
        receipt = {"count": len(rows), "width": plan["width"], "input_sha256": item["sha256"],
                   "plan_sha256": plan_hash, "time_s": monotonic() - start,
                   "forward_s": forward_seconds, "raw_log_decode_s": io_seconds, "seconds_per_case": timings,
                   "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                   "key_count": runner.key_count, "device": torch.cuda.get_device_name(),
                   "files": {path.name: sha(path) for path in tmp.iterdir()}}
        write_json(tmp / "complete.json", receipt)
        tmp.rename(out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(plan["split"], item["name"], len(rows), round(receipt["time_s"], 2), flush=True)


def jobs(root, splits):
    work = []
    for split in splits:
        folder = root / split
        p = folder / "plan.json"
        plan = read_json(p)
        if plan["format"] != FORMAT or plan["split"] != split or plan["environment"] != environment():
            raise ValueError("Frozen extraction profile differs")
        if plan["source_code"] != {name: sha(TASK / "src" / name) for name in SOURCE_FILES}:
            raise ValueError("Frozen extraction code changed")
        work.extend((folder, chunk, plan, sha(p)) for chunk in plan["chunks"])
    return work


def worker(args):
    root = runtime_path(args.root)
    if torch.cuda.device_count() != 1:
        raise ValueError("Worker must see exactly one PPU device")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    work = jobs(root, args.split)[args.rank::args.world]
    todo = [job for job in work if accept(*job) is None]
    if not todo:
        return
    runner = QwenBackbone("cuda:0", root / "worker-cache" / f"rank-{args.rank:03d}")
    raw = RawCases(max_logs=2)
    for job in todo:
        extract(runner, raw, *job)


def launch(args):
    root = runtime_path(args.root)
    work = jobs(root, args.split)
    if args.gpus == 1 and any(not j[2]["engineering"] for j in work):
        raise ValueError("Use 16 cards for full extraction")
    verified = binding(verify_weights=True)
    if any(j[2]["backbone"] != verified for j in work):
        raise ValueError("Released VLM or processor changed")
    selected = os.getenv("CUDA_VISIBLE_DEVICES")
    devices = selected.split(",") if selected is not None else list(map(str, range(torch.cuda.device_count())))
    if len(devices) != args.gpus or len(set(devices)) != args.gpus or torch.cuda.device_count() != args.gpus:
        raise ValueError("GPU count differs from launch")
    if any(torch.cuda.get_device_name(i) != "PPU-ZW810E" for i in range(args.gpus)):
        raise ValueError("Expected the observed PPU hardware")
    root_logs = root / f"launch-{uuid.uuid4().hex[:10]}"
    root_logs.mkdir()
    start = monotonic()
    workers = []
    device_slots = devices * args.processes
    pending = [job[0] / job[1]["name"] / "complete.json" for job in work]
    count, last = len(pending), -1
    lock = root / ".launch.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for rank, device in enumerate(device_slots[:len(work)]):
                cmd = [sys.executable, "-u", "-B", __file__, "worker", "--root", str(root), "--split", *args.split,
                       "--rank", str(rank), "--world", str(len(device_slots))]
                with (root_logs / f"rank-{rank:03d}.log").open("x") as log:
                    workers.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                                    stdout=log, stderr=subprocess.STDOUT))
            while True:
                status = [proc.poll() for proc in workers]
                if any(code not in (0, None) for code in status):
                    raise RuntimeError(f"Extraction failure {status}. Read {root_logs}")
                pending = [file for file in pending if not file.exists()]
                done = count - len(pending)
                if last != done:
                    print(f"Committed {done}/{count} observation blocks", flush=True)
                    last = done
                if all(code == 0 for code in status):
                    break
                sleep(5)
        finally:
            for proc in workers:
                if proc.poll() is None:
                    proc.terminate()
            for proc in workers:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    proofs = [accept(*job, checksums=True) for job in work]
    if any(p is None for p in proofs):
        raise ValueError("Incomplete frozen extraction")
    result = {"status": "complete", "rows": sum(p["count"] for p in proofs), "blocks": len(proofs),
              "seconds": monotonic() - start, "peak_reserved_gib": max(p["peak_reserved_gib"] for p in proofs)}
    write_json(root_logs / "complete.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--smoke", action="store_true")
    run = sub.add_parser("launch")
    run.add_argument("--gpus", type=int, choices=(1, 16), required=True)
    run.add_argument("--processes", type=int, choices=(1, 2), default=1)
    process = sub.add_parser("worker")
    process.add_argument("--rank", type=int, required=True)
    process.add_argument("--world", type=int, required=True)
    for mode in (prep, run, process):
        mode.add_argument("--root", type=Path, required=True)
        mode.add_argument("--split", choices=COUNTS, nargs="+", required=True)
    args = parser.parse_args()
    if len(set(args.split)) != len(args.split):
        parser.error("Split list contains duplicates")
    {"prepare": prepare, "launch": launch, "worker": worker}[args.command](args)


if __name__ == "__main__":
    main()
