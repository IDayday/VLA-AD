"""Sharded original-camera inference from frozen final LoRA training receipts."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic, sleep
import uuid

import numpy as np
import torch

from features_data import TASK, read_json
from features_online import RawCases
from lora_vlm import public_binding
from lora_vlm_data import json_write, ref, runtime_path, signed
from lora_vlm_eval_input import COUNTS, observations, references, smoke_tune
from lora_vlm_eval_model import Online, bind_run, frozen_actor, verify_pair
from lora_vlm_train import environment


FORMAT = "candidate4-online-lora-final-epoch-original-rgb-v1"
FILES = ("lora_vlm_eval.py", "lora_vlm_eval.sh", "lora_vlm_eval_input.py", "lora_vlm_eval_model.py",
         "lora_vlm.py", "lora_vlm_data.py", "raw_vlm.py", "features_online.py",
         "features_data.py", "features_navhard.py", "continuous.py", "direct_actor.py", "action_head.py",
         "lora_vlm_train.py", "train_direct.py", "train_data.py")


def sources():
    return [ref(TASK / "src" / name) for name in FILES]


def parse_declaration(declaration):
    name, sep, path = declaration.partition("=")
    if not sep or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("Models must be specified as public-name=/path")
    return name, Path(path)


def freeze(args):
    root = runtime_path(args.root)
    if root.exists():
        raise FileExistsError(root)
    if args.split != "TUNE" and (not args.allow_frozen_test or args.smoke):
        raise ValueError("Frozen TEST and NavHard require --allow-frozen-test with full model receipts")
    if args.smoke != (args.gpus == 1):
        raise ValueError("Four-case DSW smoke uses one card; full evaluation uses 16")
    root.parent.mkdir(parents=True, exist_ok=True)
    base = public_binding()
    arms = {}
    for declared, loader in ((args.arm, lambda path: bind_run(path, base)), (args.baseline, frozen_actor)):
        for declaration in declared:
            name, path = parse_declaration(declaration)
            if name in arms or name in {"inputs", "profile.json", "complete.json"}:
                raise ValueError(f"Duplicate or reserved arm {name}")
            arms[name] = loader(path)
    if not any(arm["kind"] == "lora" for arm in arms.values()):
        raise ValueError("At least one completed LoRA training arm is required")
    verify_pair(arms)
    manifest_rows = smoke_tune() if args.smoke else observations(args.split)
    temp = root.with_name(f".{root.name}-{uuid.uuid4().hex}")
    temp.mkdir()
    try:
        inputs = temp / "inputs"
        inputs.mkdir()
        chunks = []
        for start in range(0, len(manifest_rows), args.chunk_size):
            name = f"chunk{len(chunks):05d}"
            chunk_rows = manifest_rows[start:start + args.chunk_size]
            path = inputs / f"{name}.json"
            json_write(path, chunk_rows)
            chunks.append({"name": name, "rows": len(chunk_rows), "sha256": ref(path)["sha256"]})
        profile = {"format": FORMAT, "split": args.split, "engineering": args.smoke, "rows": len(manifest_rows), "arms": arms,
                   "raw_split_files": [ref(path) for path in references(args.split)], "chunks": chunks,
                   "gpus": args.gpus, "processes_per_device": args.processes_per_device,
                   "public_vlm": base, "sources": sources(), "environment": environment(),
                   "observation": "Current original CAM_F0 and four causal ego states, 2800 right-padded tokens and raw 64x1536 BF16",
                   "output": "One eight-pose rear-axle [x,y,yaw] trajectory per token from the live final-epoch image encoder"}
        json_write(temp / "profile.json", profile)
        temp.rename(root)
        print(json.dumps({"profile": ref(root / "profile.json"), "scenes": len(manifest_rows), "chunks": len(chunks),
                          "arms": list(arms)}), flush=True)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def load_profile(root, expected=None):
    path = root / "profile.json"
    identity = ref(path)
    if expected is not None and identity["sha256"] != expected:
        raise ValueError("Worker profile SHA changed")
    profile = read_json(path)
    if profile["format"] != FORMAT or profile["rows"] != (4 if profile["engineering"] else COUNTS[profile["split"]]):
        raise ValueError("Profile population or format changed")
    return profile, identity


def source_rows(root, chunk):
    path = root / "inputs" / f"{chunk['name']}.json"
    signed(path, chunk["sha256"])
    rows = read_json(path)
    if len(rows) != chunk["rows"]:
        raise ValueError(f"Wrong prepared input count in {chunk['name']}")
    return rows


def destination(root, name, chunk):
    return root / name / "chunks" / chunk["name"]


def finished(out, chunk, arm, identity):
    path = out / "receipt.json"
    if not path.exists():
        return None
    data = read_json(path)
    if data["profile_sha256"] != identity["sha256"] or data["input"] != chunk or data["weights"] != arm["weights"]:
        raise ValueError(f"Receipt provenance altered at {path}")
    for name in ("plans.json", "observations.json"):
        signed(out / name, data["files"][name])
    return data


def worker(args):
    args.root = runtime_path(args.root)
    profile, identity = load_profile(args.root, args.profile_sha256)
    arm = profile["arms"][args.arm]
    world = profile["gpus"] * profile["processes_per_device"]
    if not 0 <= args.rank < world or torch.cuda.device_count() != 1:
        raise ValueError("Each rank must see exactly its allocated GPU")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    chosen = profile["chunks"][args.rank::world]
    waiting = [chunk for chunk in chosen if finished(destination(args.root, args.arm, chunk), chunk, arm, identity) is None]
    if not waiting:
        return
    private = args.root / args.arm / f"rank-{args.rank:02d}"
    private.mkdir(exist_ok=True, parents=True)
    began = monotonic()
    runner = Online(arm, profile["public_vlm"], "cuda:0", private / "cache")
    torch.cuda.synchronize()
    load_seconds = monotonic() - began
    raw = RawCases(max_logs=2)
    for chunk in waiting:
        began = monotonic()
        cases = source_rows(args.root, chunk)
        plans, digests = {}, {}
        first_case_seconds = None
        for row in cases:
            case, future = raw.one(row, supervised=False)
            if future is not None or case["token"] != row["token"]:
                raise ValueError("The inference data path must expose only causal observations")
            pose, digest, _ = runner.one(case)
            plans[case["token"]] = pose.tolist()
            digests[case["token"]] = digest
            if first_case_seconds is None:
                first_case_seconds = monotonic() - began
        out = destination(args.root, args.arm, chunk)
        out.parent.mkdir(exist_ok=True, parents=True)
        temp = out.with_name(f".{out.name}-{uuid.uuid4().hex}")
        temp.mkdir()
        try:
            json_write(temp / "plans.json", plans)
            json_write(temp / "observations.json", digests)
            row = {
                "format": FORMAT, "profile_sha256": identity["sha256"], "arm": args.arm, "weights": arm["weights"],
                "input": chunk, "rank": args.rank, "world": world, "model_load_seconds": load_seconds,
                "device": torch.cuda.get_device_name(0), "device_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "compute_seconds": monotonic() - began, "first_scene_seconds": first_case_seconds,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "files": {name: ref(temp / name)["sha256"] for name in ("plans.json", "observations.json")},
            }
            json_write(temp / "receipt.json", row)
            temp.rename(out)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
        print(f"{args.arm} rank {args.rank} {chunk['name']} {len(plans)} scenes {row['compute_seconds']:.2f} s", flush=True)


def collect(root, label, profile, identity):
    arm = profile["arms"][label]
    plans = {}
    obs = hashlib.sha256()
    rows = []
    for pos, chunk in enumerate(profile["chunks"]):
        path = destination(root, label, chunk)
        metadata = finished(path, chunk, arm, identity)
        if metadata is None:
            raise ValueError(f"Missing completed chunk {path}")
        expected_world = profile["gpus"] * profile["processes_per_device"]
        if metadata["arm"] != label or metadata["world"] != expected_world or metadata["rank"] != pos % expected_world:
            raise ValueError(f"Incorrect shard rank binding {path}")
        rows.append(metadata)
        expected = [item["token"] for item in source_rows(root, chunk)]
        block = read_json(path / "plans.json")
        digests = read_json(path / "observations.json")
        values = np.asarray(list(block.values()))
        if (list(block) != expected or list(digests) != expected or set(expected).intersection(plans)
                or values.shape != (len(expected), 8, 3) or not np.isfinite(values).all()
                or not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in digests.values())):
            raise ValueError(f"Unexpected token or numeric output at {path}")
        plans.update(block)
        for token, digest in digests.items():
            obs.update(token.encode("ascii") + b"\0")
            obs.update(bytes.fromhex(digest))
    if len(plans) != profile["rows"]:
        raise ValueError("Only complete observed populations can be released")
    pred = root / label / f"{profile['split']}-plans.json"
    if pred.exists():
        if read_json(pred) != plans:
            raise ValueError("Merged plans differ from released shards")
    else:
        json_write(pred, plans)
    row = {"format": FORMAT, "profile": identity, "arm": label, "weights": arm["weights"], "split": profile["split"],
           "engineering": profile["engineering"], "observations": len(plans), "original_input_sha256": obs.hexdigest(),
           "predictions": ref(pred), "chunks": [ref(destination(root, label, item) / "receipt.json") for item in profile["chunks"]],
           "sum_chunk_seconds": sum(item["compute_seconds"] for item in rows),
           "peak_per_process_reserved_gib": max(item["peak_reserved_gib"] for item in rows)}
    done = root / label / "complete.json"
    if done.exists():
        if read_json(done) != row:
            raise ValueError("Released arm receipt differs")
    else:
        json_write(done, row)
    print(json.dumps({key: value for key, value in row.items() if key != "chunks"}), flush=True)


def validate_launch(profile):
    if environment() != profile["environment"] or sources() != profile["sources"] or public_binding() != profile["public_vlm"]:
        raise ValueError("Frozen model, Python environment or source code changed")
    for item in profile["raw_split_files"]:
        signed(Path(item["path"]), item["sha256"])


def launch(args):
    root = args.root
    profile, identity = load_profile(root)
    if args.arm not in profile["arms"]:
        raise ValueError(f"Unknown frozen arm {args.arm}")
    validate_launch(profile)
    arm = profile["arms"][args.arm]
    lineage = [arm["weights"]]
    if arm["kind"] == "lora":
        lineage += [arm["run_complete"], arm["train_profile"], *(row["receipt"] for row in arm["epochs"])]
    for item in lineage:
        signed(Path(item["path"]), item["sha256"])
    roster = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = roster.split(",") if roster is not None else [str(i) for i in range(torch.cuda.device_count())]
    if len(devices) != profile["gpus"] or len(set(devices)) != len(devices) or len(devices) != torch.cuda.device_count():
        raise ValueError(f"Expected exactly {profile['gpus']} allocated PPU devices")
    if any(torch.cuda.get_device_name(i) != "PPU-ZW810E" for i in range(len(devices))):
        raise ValueError("Launch requires the measured PPU-ZW810E profile")
    folder = root / args.arm
    folder.mkdir(exist_ok=True)
    with (folder / ".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(root, args.arm, profile, identity, devices)


def supervise(root, label, profile, identity, devices):
    tasks = [(device, i) for i in range(profile["processes_per_device"]) for device in devices]
    logs = root / label / f"launch-{uuid.uuid4().hex[:10]}"
    logs.mkdir()
    pending = [destination(root, label, chunk) / "receipt.json" for chunk in profile["chunks"]]
    total = len(pending)
    before = -1
    workers = []
    begin = monotonic()
    publish = None
    if os.getenv("COMPUTE_POOL_RUN_DIR"):
        sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
        from poollib.monitor import progress as publish
    try:
        for rank, (device, _) in enumerate(tasks):
            if rank >= len(profile["chunks"]):
                break
            cmd = [sys.executable, "-u", "-B", __file__, "worker", "--root", str(root),
                   "--arm", label, "--rank", str(rank), "--profile-sha256", identity["sha256"]]
            with (logs / f"rank-{rank:02d}.log").open("x") as output:
                workers.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                                stdout=output, stderr=subprocess.STDOUT))
        while True:
            status = [proc.poll() for proc in workers]
            if any(code not in (None, 0) for code in status):
                raise RuntimeError(f"Evaluation workers did not complete successfully: {status}; logs {logs}")
            pending = [path for path in pending if not path.exists()]
            completed = total - len(pending)
            if completed != before:
                print(f"{label} completed {completed}/{total} chunks", flush=True)
                before = completed
            if publish is not None:
                publish(completed, total, f"lora_vlm_online_{label}")
            if all(code == 0 for code in status):
                break
            sleep(5)
        collect(root, label, profile, identity)
        print(f"{label} launch elapsed {monotonic() - begin:.1f} s", flush=True)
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


def compare(args):
    profile, identity = load_profile(args.root)
    reports = {}
    for name in args.arm or profile["arms"]:
        release = read_json(args.root / name / "complete.json")
        if (release["profile"] != identity or release["arm"] != name or release["weights"] != profile["arms"][name]["weights"]
                or release["split"] != profile["split"] or release["observations"] != profile["rows"]):
            raise ValueError("Arm releases do not belong to these frozen inputs")
        pred = release["predictions"]
        signed(Path(pred["path"]), pred["sha256"])
        reports[name] = {"predictions": pred, "original_input_sha256": release["original_input_sha256"]}
    if len(reports) < 2 or len({arm["original_input_sha256"] for arm in reports.values()}) != 1:
        raise ValueError("Arms must contain the same original preprocessed images, right-padded prompt and causal aux")
    out = args.root / "comparison.json"
    selected = {"profile": identity, "split": profile["split"], "engineering": profile["engineering"],
                "matched_observations": profile["rows"], "arms": reports}
    if out.exists():
        if read_json(out) != selected:
            raise ValueError("This comparison has already been released")
    else:
        json_write(out, selected)
    print(json.dumps(selected), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--split", choices=COUNTS, default="TUNE")
    prep.add_argument("--arm", action="append", default=[])
    prep.add_argument("--baseline", action="append", default=[])
    prep.add_argument("--allow-frozen-test", action="store_true")
    prep.add_argument("--smoke", action="store_true")
    prep.add_argument("--gpus", type=int, choices=(1, 16), required=True)
    prep.add_argument("--processes-per-device", type=int, choices=(1, 2), default=1)
    prep.add_argument("--chunk-size", type=int, default=128)
    run = sub.add_parser("launch")
    run.add_argument("--arm", required=True)
    rank = sub.add_parser("worker")
    rank.add_argument("--arm", required=True)
    rank.add_argument("--rank", type=int, required=True)
    rank.add_argument("--profile-sha256", required=True)
    pair = sub.add_parser("compare")
    pair.add_argument("--arm", action="append")
    for command in (prep, run, rank, pair):
        command.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    args.root = runtime_path(args.root)
    if args.command == "prepare" and not 1 <= args.chunk_size <= 512:
        parser.error("--chunk-size must be 1–512")
    {"prepare": freeze, "launch": launch, "worker": worker, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
