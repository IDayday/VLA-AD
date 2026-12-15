"""Extract and atomically commit raw-1536 ReCogDrive features in the existing pack format."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from features_data import FORMAT, SPLITS, SUPERVISED, TASK, read_json
from features_online import RawCases
from features_pack import plan_jobs, receipt_ok, sha, stamp, write_json
from raw_vlm import RawVLM, SLOTS, VLM, VLM_SHA256, WIDTH, runtime_path


COHORT = ("TRAIN", "TUNE", "TEST", "NAVHARD")
EXPECTED = {"TRAIN": 85813, "TUNE": 17475, "TEST": 12146, "NAVHARD": 5912}
SOURCE_FILES = ("raw_vlm.py", "raw_vlm_pack.py", "features_online.py", "features_data.py", "features_pack.py")
MODEL_FILES = ("config.json", "configuration_intern_vit.py", "configuration_internvl_chat.py",
               "modeling_intern_vit.py", "modeling_internvl_chat.py", "conversation.py", "merges.txt",
               "tokenizer_config.json", "vocab.json", "added_tokens.json", "special_tokens_map.json")


def prepare(args):
    source = args.input_plans.resolve()
    model = {"path": str(VLM), "weights": {"path": str(VLM / "model.safetensors"), "sha256": VLM_SHA256},
             "metadata": {name: sha(VLM / name) for name in MODEL_FILES}}
    if args.verify_vlm and sha(VLM / "model.safetensors") != VLM_SHA256:
        raise ValueError("Published VLM weight hash mismatch")
    code = {name: sha(TASK / "src" / name) for name in SOURCE_FILES}
    for split in args.split:
        src = source / split
        original = read_json(src / "plan.json")
        if (original["format"] != FORMAT or original["split"] != split
                or original["full_count"] != EXPECTED[split]
                or original["supervised"] != (split in SUPERVISED)):
            raise ValueError(f"Unexpected source cohort at {src}")
        chunks = original["chunks"]
        if not args.smoke and (original["count"] != EXPECTED[split]
                               or any(row["count"] != 128 for row in chunks[:-1])):
            raise ValueError(f"Expected the complete frozen 128-row source blocks at {src}")
        plan = {
            "format": FORMAT, "split": split, "tokens": SLOTS, "width": WIDTH, "dtype": "bfloat16",
            "supervised": split in SUPERVISED, "count": original["count"], "full_count": original["full_count"],
            "chunks": chunks, "source_index": original["source_index"], "code": code, "source_vlm": model,
            "source_input_plan": {"path": str(src / "plan.json"), "sha256": sha(src / "plan.json")},
            "engineering_only": args.smoke,
        }
        dest = args.root / split
        if dest.exists():
            if read_json(dest / "plan.json") != plan:
                raise ValueError(f"Existing raw VLM plan differs: {dest}")
            continue
        temporary = args.root / f".{split}-{uuid.uuid4().hex}"
        temporary.mkdir()
        try:
            for chunk in chunks:
                name = chunk["name"] + ".json"
                copied = temporary / name
                shutil.copyfile(src / name, copied)
                if sha(copied) != chunk["sha256"]:
                    raise ValueError(f"Input block changed: {src / name}")
            write_json(temporary / "plan.json", plan)
            temporary.rename(dest)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        print(f"{split}: {plan['count']} samples in {len(chunks)} copied input blocks", flush=True)


def extract_chunk(model, cases, split, item, config):
    path = split / (item["name"] + ".json")
    if sha(path) != item["sha256"]:
        raise ValueError(f"Changed input block: {path}")
    rows = read_json(path)
    count = item["count"]
    if len(rows) != count:
        raise ValueError(f"Wrong input block length: {path}")
    started = time.monotonic()
    supervised = config["supervised"]
    arrays = {
        "z": np.empty((count, SLOTS, WIDTH), dtype=np.uint16),
        "mask": np.empty((count, SLOTS), dtype=np.bool_),
        "aux": np.empty((count, 24), dtype=np.float32),
        "index": np.asarray([row["index"] for row in rows], dtype=np.int64),
        "token": np.asarray([row["token"].encode("ascii") for row in rows], dtype="S"),
        "tiles": np.empty((count,), dtype=np.uint8),
    }
    if supervised:
        arrays["gt"] = np.empty((count, 8, 3), dtype=np.float32)

    durations = []
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(cases.one, rows[0], supervised=supervised)
        for index in range(count):
            one_started = time.monotonic()
            case, gt = pending.result()
            if index + 1 < count:
                pending = reader.submit(cases.one, rows[index + 1], supervised=supervised)
            out = model.one(case)
            for key in ("z", "mask", "aux"):
                arrays[key][index] = out[key]
            arrays["tiles"][index] = out["visual_tiles"]
            if supervised:
                if gt.shape != (8, 3) or not np.isfinite(gt).all():
                    raise ValueError(f"Invalid rear-axle target {case['token']}")
                arrays["gt"][index] = gt
            durations.append(time.monotonic() - one_started)

    temp = split / f".{item['name']}-{uuid.uuid4().hex}"
    temp.mkdir()
    try:
        for key, arr in arrays.items():
            np.save(temp / f"{key}.npy", arr, allow_pickle=False)
        receipt = {
            "split": config["split"], "count": count, "tokens": SLOTS, "width": WIDTH,
            "dtype": "bfloat16", "plan_sha256": item["sha256"],
            "plan_header_sha256": sha(split / "plan.json"), "created": stamp(),
            "device": torch.cuda.get_device_name(), "visible": os.getenv("CUDA_VISIBLE_DEVICES"),
            "torch": str(torch.__version__), "transformers": sys.modules["transformers"].__version__,
            "seconds": time.monotonic() - started, "per_sample_seconds": durations,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "files": [f"{key}.npy" for key in arrays],
        }
        write_json(temp / "complete.json", receipt)
        temp.rename(split / item["name"])
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f"{config['split']} {item['name']} {count} samples {receipt['seconds']:.2f}s", flush=True)


def worker(args):
    jobs = plan_jobs(args.root, args.split, args.tune_every)
    jobs = jobs[args.rank:] + jobs[:args.rank]
    cases = RawCases(max_logs=args.max_logs)
    model = None
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for destination, item, config in jobs:
        if (destination / item["name"] / "complete.json").is_file():
            continue
        with (destination / f".{item['name']}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if receipt_ok(destination / item["name"], item):
                continue
            if model is None:
                model = RawVLM("cuda:0", runtime=args.root / "worker-cache")
            for attempt in range(4):
                try:
                    extract_chunk(model, cases, destination, item, config)
                    break
                except OSError as error:
                    if attempt == 3 or error.errno not in (errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT):
                        raise
                    time.sleep(2**attempt)


def check_sources(root, splits):
    for split in splits:
        plan = read_json(root / split / "plan.json")
        if plan["width"] != WIDTH or plan["tokens"] != SLOTS or plan["dtype"] != "bfloat16":
            raise ValueError(f"Unexpected raw VLM feature contract for {split}")
        manifest = plan["source_vlm"]
        if manifest["path"] != str(VLM) or manifest["weights"]["sha256"] != VLM_SHA256:
            raise ValueError("Expected the published VLM exactly")
        if any(sha(VLM / key) != digest for key, digest in manifest["metadata"].items()):
            raise ValueError("Published VLM source or tokenizer changed")


def launch(args):
    devices = os.getenv("CUDA_VISIBLE_DEVICES")
    devices = devices.split(",") if devices else [str(index) for index in range(torch.cuda.device_count())]
    if len(devices) != args.gpus or len(set(devices)) != len(devices):
        raise ValueError(f"Expected exactly {args.gpus} allocated devices, found {devices}")
    check_sources(args.root, args.split)
    todo = plan_jobs(args.root, args.split, args.tune_every)
    if args.gpus == 1 and any(not config["engineering_only"] for _, _, config in todo):
        raise ValueError("The complete cohort uses 16 devices")
    total = sum(item["count"] for _, item, _ in todo)
    pending = list(todo)
    publish = None
    if os.getenv("COMPUTE_POOL_RUN_DIR"):
        sys.path.insert(0, "/mnt/workspace/compute-pool")
        from poollib.monitor import progress as publish
    logs = args.root / f"launch-{uuid.uuid4().hex[:10]}"
    logs.mkdir()
    children = []
    last = -1
    try:
        for rank in range(len(devices) * args.processes_per_device):
            cmd = [sys.executable, "-u", "-B", __file__, "worker", "--root", str(args.root),
                   "--split", *args.split, "--rank", str(rank), "--tune-every", str(args.tune_every),
                   "--max-logs", str(args.max_logs)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank % len(devices)], OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            with (logs / f"rank-{rank:03d}.log").open("x") as log:
                children.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        while True:
            codes = [process.poll() for process in children]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"Raw VLM workers failed {codes}; see {logs}")
            pending = [job for job in pending if not receipt_ok(job[0] / job[1]["name"], job[1])]
            count = total - sum(item["count"] for _, item, _ in pending)
            if count != last:
                print(f"Committed {count}/{total} raw VLM observations", flush=True)
                last = count
            if publish:
                publish(count, total, "recogdrive_raw_vlm_features")
            if all(code == 0 for code in codes):
                if pending:
                    raise RuntimeError(f"Ended with {len(pending)} incomplete blocks")
                break
            time.sleep(4)
    finally:
        for process in children:
            if process.poll() is None:
                process.terminate()
        for process in children:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def status(args):
    for split in args.split:
        root = args.root / split
        plan = read_json(root / "plan.json")
        good = [item for item in plan["chunks"] if receipt_ok(root / item["name"], item)]
        print(f"{split}: {sum(item['count'] for item in good)}/{plan['count']} rows, "
              f"{len(good)}/{len(plan['chunks'])} blocks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    launch_cmd = commands.add_parser("launch")
    worker_cmd = commands.add_parser("worker")
    status_cmd = commands.add_parser("status")
    prep.add_argument("--input-plans", type=Path, default=TASK / "runtime/features_v1")
    prep.add_argument("--smoke", action="store_true")
    prep.add_argument("--verify-vlm", action="store_true")
    launch_cmd.add_argument("--gpus", type=int, choices=(1, 16), required=True)
    launch_cmd.add_argument("--processes-per-device", type=int, choices=(1, 2), default=2)
    worker_cmd.add_argument("--rank", type=int, required=True)
    for entry in (prep, launch_cmd, worker_cmd, status_cmd):
        entry.add_argument("--root", type=Path, required=True)
        entry.add_argument("--split", choices=sorted(SPLITS), nargs="+", default=list(COHORT))
    for entry in (launch_cmd, worker_cmd):
        entry.add_argument("--tune-every", type=int, default=4)
        entry.add_argument("--max-logs", type=int, default=2)
    args = parser.parse_args()
    args.root = runtime_path(args.root)
    if len(args.split) != len(set(args.split)):
        parser.error("Split names must be unique")
    if args.command in ("launch", "worker") and (args.tune_every < 0 or args.max_logs < 1):
        parser.error("Invalid interleave or bounded log cache")
    if args.command == "prepare":
        args.root.mkdir(parents=True, exist_ok=True)
    if args.command in ("prepare", "launch"):
        with (args.root / ".launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            {"prepare": prepare, "launch": launch}[args.command](args)
    else:
        {"worker": worker, "status": status}[args.command](args)


if __name__ == "__main__":
    main()
