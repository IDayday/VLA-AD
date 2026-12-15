"""Prepare, resume, and compare sharded native Qwen observation exports."""
import argparse
from collections import Counter, defaultdict, deque
from contextlib import contextmanager, ExitStack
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

from qwen_backbone_pack import COUNTS, SOURCE, environment, input_rows, load, smoke_subset, source_rows, write_json
from qwen_native import INTEGRATION, OBSERVATION, QUERIES, SPLITS, TASK, VENDOR, backbone, native_path, observation_reference
from qwen_native_features import LAYOUT, MASK, SLOTS, WIDTH, NativeFeatures, check_pool

sha = backbone.sha
read_json = backbone.read_json
CODE = ("qwen_native_pack.py", "qwen_native_features.py", "qwen_native.py", "qwen_backbone.py",
        "qwen_backbone_pack.py", "features_online.py")
ARRAYS = ("z", "mask", "aux", "grid", "spans", "suffix_start", "total_tokens", "prompt_digest", "index", "token")


def sources():
    paths = [TASK / "src" / f for f in CODE]
    paths += [INTEGRATION, OBSERVATION, QUERIES, VENDOR / "scene.py", VENDOR / "modeling_qwen_drive.py"]
    return {str(path): sha(path) for path in paths}


def bind_source():
    lookup = defaultdict(dict)
    for query, row in read_json(QUERIES).items():
        for split in row["splits"]:
            token = row["token"]
            if token in lookup[split]:
                raise ValueError("Duplicate full native scene source key")
            lookup[split][token] = dict(row, query=query)
    grouped, source_identity = {}, {}
    for split in SPLITS:
        blocks, keys, identities, lengths = [], set(), set(), Counter()
        for block in source_rows(split):
            joined = []
            for row in block:
                token, index = row["token"], row["index"]
                case = {k: v for k, v in lookup[split][token].items() if k != "splits"}
                if token in keys or index in identities or len(token) != (17 if case.get("synthetic") else 16):
                    raise ValueError(f"Duplicate or truncated task scene {split}/{token}")
                for k in ("log_name", "raw_path", "sensor_root", "frame_index", "synthetic", "history_frame_tokens"):
                    if k in row and row[k] != case.get(k, False if k == "synthetic" else None):
                        raise ValueError(f"Mismatch of registered {k} at {split}/{token}")
                if "raw_states" in row:
                    case["task_navhard_state"] = {k: row[k] for k in ("images", "raw_states")}
                keys.add(token)
                identities.add(index)
                lengths[len(token)] += 1
                joined.append(dict(case, index=index))
            blocks.append(joined)
        if keys != set(lookup[split]) or len(keys) != COUNTS[split] or (
                split == "NAVHARD" and lengths != {16: 450, 17: 5462}):
            raise ValueError(f"Native Qwen and frozen experimental tokens differ at {split}")
        grouped[split] = blocks
        source_identity[split] = {"rows": len(keys), "key_lengths": dict(lengths),
                                  "raw_plan_sha256": sha(SOURCE / split / "plan.json")}
    return grouped, source_identity


def benchmark_blocks(blocks, public):
    by_log = defaultdict(list)
    for block in blocks:
        for row in block:
            by_log[row["log_name"]].append(row)
    public_keys = {r["token"] for r in public}
    preferred = list(dict.fromkeys(r["log_name"] for r in public))
    total_logs, blocks_per_log, block_size = 32, 2, 4
    logs = preferred + sorted(log for log, rows in by_log.items()
                              if len(rows) >= blocks_per_log * block_size and log not in preferred)
    active = logs[:total_logs]
    if len(active) != total_logs or any(len(by_log[log]) < blocks_per_log * block_size for log in active):
        raise ValueError("Insufficient multi-log real benchmark coverage")
    batches = []
    for log in active:
        rows = sorted(by_log[log], key=lambda row: (row["token"] not in public_keys, row["index"]))
        for step in range(blocks_per_log):
            batches.append(rows[step * block_size:(step + 1) * block_size])
    return batches


def prepare(args):
    root = native_path(args.plan)
    if root.exists():
        raise FileExistsError(root)
    check_pool()
    files = sources()
    asset = backbone.binding(verify_weights=True)
    blocks, identity = bind_source()
    dsw_train, = smoke_subset("TRAIN", blocks["TRAIN"])
    dsw_tune, = smoke_subset("TUNE", blocks["TUNE"])
    if not dsw_train or not dsw_tune:
        raise ValueError("No real training pairs or TUNE examples in the DSW plan")
    if args.profile == "dsw":
        selected = {"TRAIN": [[row] for row in dsw_train], "TUNE": [[row] for row in dsw_tune]}
    elif args.profile == "bench":
        selected = {"TRAIN": benchmark_blocks(blocks["TRAIN"], dsw_train)}
    else:
        selected = blocks
    temp = root.with_name(f".{root.name}-{uuid.uuid4().hex}")
    root.parent.mkdir(parents=True, exist_ok=True)
    temp.mkdir()
    try:
        for split, chunks in selected.items():
            folder = temp / split
            folder.mkdir()
            spec = []
            for i, rows in enumerate(chunks):
                name = f"chunk{i:05d}"
                path = folder / f"{name}.json"
                write_json(path, rows)
                spec.append({"name": name, "count": len(rows), "sha256": sha(path)})
            plan = dict(format=LAYOUT, profile=args.profile, split=split, width=WIDTH, dtype="bfloat16",
                        count=sum(row["count"] for row in spec), chunks=spec, sources=files,
                        backbone=asset, source_identity=identity, environment=environment(), supervised=False)
            write_json(folder / "plan.json", plan)
            print(split, plan["count"], len(spec), flush=True)
        temp.rename(root)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def jobs(plan_root, splits):
    planned, files = [], sources()
    runtime = environment()
    for split in splits:
        folder = plan_root / split
        path = folder / "plan.json"
        plan = read_json(path)
        if (plan["format"] != LAYOUT or plan["split"] != split or plan["sources"] != files
                or plan["width"] != WIDTH or plan["environment"] != runtime
                or plan["source_identity"][split]["raw_plan_sha256"] != sha(SOURCE / split / "plan.json")):
            raise ValueError(f"Frozen native extraction plan binding changed: {path}")
        digest = sha(path)
        planned.extend((folder, item, plan, digest) for item in plan["chunks"])
    return planned


def accepted(output, item, plan, digest, *, hashes=False):
    target = output / plan["split"] / item["name"]
    receipt = target / "complete.json"
    if not receipt.is_file():
        if target.exists():
            raise ValueError(f"Unexpected non-atomic block at {target}")
        return None
    result = read_json(receipt)
    expected = (item["count"], item["sha256"], digest, LAYOUT)
    if (result["count"], result["input_sha256"], result["plan_sha256"], result["format"]) != expected:
        raise ValueError(f"Committed native feature identity mismatch at {target}")
    if set(result["files"]) != {f"{name}.npy" for name in ARRAYS}:
        raise ValueError(f"Incomplete native feature hash coverage at {target}")
    if hashes:
        for name, sha256 in result["files"].items():
            if sha(target / name) != sha256:
                raise ValueError(f"Committed feature file changed at {target/name}")
    return result


@contextmanager
def claim(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True
            fcntl.flock(lock, fcntl.LOCK_UN)


def extract(runner, output, folder, item, plan, digest, rank):
    start = monotonic()
    rows = input_rows(folder, item)
    data, timings = defaultdict(list), []
    finish_times = []
    for case in rows:
        begun = monotonic()
        result = runner.one(case)
        timings.append(result.pop("seconds"))
        finish_times.append([begun, monotonic()])
        for name, value in result.items():
            data[name].append(value)
    arrays = {name: np.stack(items) for name, items in data.items()}
    arrays["index"] = np.asarray([r["index"] for r in rows], dtype=np.int64)
    arrays["token"] = np.asarray([r["token"] for r in rows], dtype=str)
    destination = output / plan["split"] / item["name"]
    temp = destination.with_name(f".{item['name']}-{uuid.uuid4().hex}")
    temp.mkdir()
    try:
        for name in ARRAYS:
            np.save(temp / f"{name}.npy", arrays[name], allow_pickle=False)
        if load(temp / "token.npy").tolist() != [r["token"] for r in rows] or not np.all(arrays["mask"] == MASK):
            raise ValueError("Feature output changed native token length or pooling mask")
        proof = dict(format=LAYOUT, count=len(rows), width=WIDTH, input_sha256=item["sha256"], plan_sha256=digest,
                     files={p.name: sha(p) for p in temp.iterdir()}, rank=rank,
                     device=torch.cuda.get_device_name(), visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                     e2e_seconds=monotonic()-start, stages_seconds=timings, sample_time_pairs=finish_times,
                     max_allocated_bytes=torch.cuda.max_memory_allocated(), max_reserved_bytes=torch.cuda.max_memory_reserved())
        write_json(temp / "complete.json", proof)
        temp.rename(destination)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f"{plan['split']} {item['name']} rank={rank} rows={len(rows)}", flush=True)


def worker(args):
    root, output = native_path(args.plan), native_path(args.out)
    if torch.cuda.device_count() != 1 or not 0 <= args.rank < args.world:
        raise ValueError("Worker must see one assigned card")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    work = jobs(root, args.split)
    benchmark = work[0][2]["profile"] in ("dsw", "bench")
    work = work[args.rank::args.world] if benchmark else work[args.rank:] + work[:args.rank]
    model = None
    for folder, item, plan, digest in work:
        if accepted(output, item, plan, digest) is not None:
            continue
        lock = output / plan["split"] / ".locks" / item["name"]
        with claim(lock) as held:
            if not held or accepted(output, item, plan, digest) is not None:
                continue
            if model is None:
                model = NativeFeatures(output / "worker-cache" / f"rank-{args.rank:03d}", "cuda:0",
                                       observation_reference())
            extract(model, output, folder, item, plan, digest, args.rank)


def launch(args):
    root, output = native_path(args.plan), native_path(args.out)
    pending_jobs = jobs(root, args.split)
    mode = pending_jobs[0][2]["profile"]
    verified = backbone.binding(verify_weights=args.verify_weights)
    if any(job[2]["backbone"] != verified or job[2]["profile"] != mode for job in pending_jobs):
        raise ValueError("Native release fingerprint changed")
    if (mode == "dsw") != (args.gpus == 1):
        raise ValueError("Use real 16-card allocation for bench and full profiles")
    allocation = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = allocation.split(",") if allocation else list(map(str, range(torch.cuda.device_count())))
    if len(set(devices)) != args.gpus or torch.cuda.device_count() != args.gpus:
        raise ValueError("Launch hardware does not match configured GPU count")
    if any(torch.cuda.get_device_name(i) != "PPU-ZW810E" for i in range(args.gpus)):
        raise ValueError("Expected the smoke-tested PPU")
    output.mkdir(exist_ok=True, parents=True)
    with claim(output / ".launch.lock") as held:
        if not held:
            raise ValueError("Another native launch is using this output")
        slots = devices * args.processes
        binding = dict(plan={job[2]["split"]: job[3] for job in pending_jobs}, format=LAYOUT, profile=mode)
        binding_path = output / "binding.json"
        if binding_path.exists():
            prior = read_json(binding_path)
            current = {**prior["plan"], **binding["plan"]}
            if any(current[split] != digest for split, digest in prior["plan"].items()) or (
                    prior["profile"], prior["format"]) != (mode, LAYOUT):
                raise ValueError("Cannot resume with a different native feature binding")
            if current != prior["plan"]:
                tmp = binding_path.with_suffix(".pending")
                write_json(tmp, {**binding, "plan": current})
                tmp.replace(binding_path)
        else:
            write_json(binding_path, binding)
        launch_dir = output / f"launch-{uuid.uuid4().hex[:10]}"
        launch_dir.mkdir()
        for split in args.split:
            (output / split / ".locks").mkdir(exist_ok=True, parents=True)
        waiting = deque(pending_jobs)
        initial = sum(accepted(output, j[1], j[2], j[3]) is not None for j in waiting)
        children = []
        started = monotonic()
        with ExitStack() as stack:
            try:
                for rank, card in enumerate(slots):
                    log = stack.enter_context((launch_dir / f"rank-{rank:03d}.log").open("x"))
                    cmd = [sys.executable, "-u", "-B", __file__, "worker", "--plan", str(root), "--out", str(output),
                           "--split", *args.split, "--rank", str(rank), "--world", str(len(slots))]
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=card, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
                    children.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
                previous = -1
                while True:
                    status = [proc.poll() for proc in children]
                    if any(code not in (0, None) for code in status):
                        raise RuntimeError(f"Native extraction worker failure {status}; see {launch_dir}")
                    waiting = deque(j for j in waiting if not (output / j[2]["split"] / j[1]["name"] / "complete.json").exists())
                    if len(waiting) != previous:
                        print(f"Remaining {len(waiting)}/{len(pending_jobs)} native blocks", flush=True)
                        previous = len(waiting)
                    if all(code == 0 for code in status):
                        break
                    sleep(1)
            finally:
                for proc in children:
                    if proc.poll() is None:
                        proc.terminate()
                for proc in children:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        elapsed = monotonic() - started
        results = [accepted(output, j[1], j[2], j[3], hashes=True) for j in pending_jobs]
        if any(r is None for r in results):
            raise RuntimeError("Incomplete native export")
        coverage = Counter()
        staging = defaultdict(list)
        for result in results:
            coverage[result["rank"]] += result["count"]
            staging[result["rank"]].extend(result["sample_time_pairs"])
        if mode == "bench" and initial == 0 and (len(coverage) != len(slots) or min(coverage.values()) < 2
                                                 or {r["visible"] for r in results} != set(devices)):
            raise ValueError("16-card throughput gate missed a physical card or a process")
        warm = [pair for spans in staging.values() for pair in sorted(spans)[1:]]
        warm_seconds = max(p[1] for p in warm) - min(p[0] for p in warm) if warm else 0
        payload = dict(status="complete", profile=mode, splits=args.split, blocks=len(results),
                       rows=sum(coverage.values()), rank_rows=coverage, devices=devices, processes=args.processes,
                       resumed_blocks=initial, seconds=elapsed, warm_rows=len(warm), warm_seconds=warm_seconds,
                       warm_throughput_rows_s=len(warm)/warm_seconds if warm_seconds else None,
                       median_warm_worker_seconds=float(np.median([p[1]-p[0] for p in warm])) if warm else None,
                       peak_reserved_gib=max(r["max_reserved_bytes"] for r in results)/2**30,
                       peak_allocated_gib=max(r["max_allocated_bytes"] for r in results)/2**30)
        if initial:
            payload["warm_throughput_rows_s"] = None
            payload["warm_timing_mixes_previous_launches"] = True
        write_json(launch_dir / "complete.json", payload)
        print(json.dumps(payload), flush=True)


def compare(args):
    plan_root, left, right = map(native_path, (args.plan, args.left, args.right))
    work = jobs(plan_root, args.split)
    numeric = {}
    rows = 0
    for folder, item, plan, digest in work:
        a, b = [accepted(root, item, plan, digest, hashes=True) for root in (left, right)]
        if a is None or b is None:
            raise FileNotFoundError(item["name"])
        rows += a["count"]
        for name in a["files"]:
            if a["files"][name] == b["files"][name]:
                continue
            paths = [root / plan["split"] / item["name"] / name for root in (left, right)]
            x, y = [load(path) for path in paths]
            info = {"unequal": int(np.count_nonzero(x != y)), "shape": list(x.shape)}
            if name == "z.npy":
                ax, bx = [torch.from_numpy(v.copy()).view(torch.bfloat16).float().numpy() for v in (x, y)]
                info["maximum_absolute"] = float(np.max(np.abs(ax-bx)))
            numeric[f"{plan['split']}/{item['name']}/{name}"] = info
    proof = {"rows": rows, "blocks": len(work), "bitwise_all_arrays": not numeric, "discrepancies": numeric}
    print(json.dumps(proof), flush=True)
    if args.receipt:
        write_json(native_path(args.receipt), proof)
    if numeric:
        raise ValueError("Native benchmark arrays are numerically different")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--profile", choices=("dsw", "bench", "full"), required=True)
    run = sub.add_parser("launch")
    run.add_argument("--gpus", type=int, choices=(1, 16), required=True)
    run.add_argument("--processes", type=int, choices=(1, 2), default=1)
    run.add_argument("--verify-weights", action="store_true")
    wk = sub.add_parser("worker")
    wk.add_argument("--rank", type=int, required=True)
    wk.add_argument("--world", type=int, required=True)
    cmp = sub.add_parser("compare")
    cmp.add_argument("--left", type=Path, required=True)
    cmp.add_argument("--right", type=Path, required=True)
    cmp.add_argument("--receipt", type=Path)
    for p in (prep, run, wk, cmp):
        p.add_argument("--plan", type=Path, required=True)
    for p in (run, wk):
        p.add_argument("--out", type=Path, required=True)
    for p in (run, wk, cmp):
        p.add_argument("--split", choices=SPLITS, nargs="+", required=True)
    args = parser.parse_args()
    if getattr(args, "split", None) and len(args.split) != len(set(args.split)):
        parser.error("Duplicate split")
    globals()[args.command](args)


if __name__ == "__main__":
    main()
