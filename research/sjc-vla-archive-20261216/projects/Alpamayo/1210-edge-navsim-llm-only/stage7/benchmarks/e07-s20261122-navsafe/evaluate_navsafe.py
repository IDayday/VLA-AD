"""Evaluate the validated epoch-seven Edge checkpoint with the NavSafe protocol."""
import argparse
from collections import Counter
import os
from pathlib import Path
import socket
from statistics import mean
import subprocess
import sys
import time

from navsafe_job import INSERT_DIMS_OFFSET, SMOKE, attempt, population
from poollib.common import atomic, read, sha
from poollib.monitor import progress

ROOT = Path(__file__).resolve().parent
STAGE = ROOT.parents[1]
STAGE4 = STAGE.parent / "stage4"
POOL = STAGE.parent.parent.parent / "compute-pool/pools/main"
CHECKPOINT_RECEIPT = STAGE / "extension/formal/train/epoch-07.json"
TASK_ID = "edge1210-s7-e07-s20261122-navsafe"
MARKER = Path(f"/dev/shm/{TASK_ID}-allowed")
ALLOWED = frozenset(("dlc1kgae4r1bi2iq", "dlc1tbxednwlxv82", "dlcvy04jvbvkwf4k", "dlcw7ybd7pcjmbu1"))
SEED = 20261122
RANKS = 16


def checkpoint():
    row = read(CHECKPOINT_RECEIPT)
    path = CHECKPOINT_RECEIPT.parent / "checkpoint-11095"
    assert (row["status"], row["epoch"], row["step"], row["checkpoint"]) == (
        "PASS", 7, 11095, str(path))
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        assert (path / name).stat().st_size == row["files"][name]
    return path


def verify_worker():
    host = socket.gethostname()
    owner = read(Path(os.environ["COMPUTE_POOL_RUN_DIR"]) / "OWNER.json")
    binding = read(POOL / "bindings" / f"{host}.json")
    job = owner["instance_id"]
    if (job not in ALLOWED or host != f"{job}-master-0" or host != owner["node"]
            or binding["status"] != "BOUND" or binding["instance_id"] != job
            or MARKER.read_text().strip() != host
            or len(owner["allocation"]["devices"]) != RANKS
            or os.environ["COMPUTE_POOL_TASK"] != TASK_ID):
        raise RuntimeError(f"NavSafe worker or queue identity is outside this submission: {host}")


def evaluate_scenes(path, out, bundles, rank):
    failures = []
    for bundle in bundles:
        target = out / bundle.name
        try:
            attempt(bundle, path, SEED, "plain", target, 29400 + rank)
            with (target / "render.log").open("rb") as stream:
                if any(b"PLYGaussianLoader provided path" in line and b"not a file" in line for line in stream):
                    raise RuntimeError(f"Edited asset missing in {bundle.name}")
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            atomic(target / f"failure-{time.time_ns()}.json", dict(rank=rank, error=repr(error)))
            failures.append(bundle.name)
            print(f"NavSafe scene {bundle.name} failed: {error}", file=sys.stderr, flush=True)
    if failures:
        raise RuntimeError(f"NavSafe rank {rank} incomplete: {', '.join(failures)}")


def evaluate_full(out, bundles):
    cpus = sorted(os.sched_getaffinity(0))
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == len(set(devices)) == RANKS and all(devices) and len(cpus) >= 96
    workers = []
    try:
        for rank, device in enumerate(devices):
            affinity = ",".join(map(str, cpus[rank::RANKS]))
            command = ["taskset", "-c", affinity, sys.executable, "-B", __file__, "--rank", str(rank)]
            with (out / f"rank-{rank:02d}.log").open("ab") as stream:
                workers.append(subprocess.Popen(
                    command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                    stdout=stream, stderr=subprocess.STDOUT))
        while any(worker.poll() is None for worker in workers):
            progress(sum((out / bundle.name / "accepted.json").is_file() for bundle in bundles),
                     len(bundles), "navsafe")
            time.sleep(15)
        failed = [rank for rank, worker in enumerate(workers) if worker.returncode]
        if failed:
            raise RuntimeError(f"Incomplete NavSafe ranks {failed}, see {out}")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            worker.wait()


def summarize(out, identity, smoke):
    rows = [read(out / scene / "accepted.json") for scene in identity["scenes"]]
    for scene, row in zip(identity["scenes"], rows, strict=True):
        assert (row["token"], row["variant"], row["seed"], row["insert_dims_offset"]) == (
            scene, "plain", SEED, INSERT_DIMS_OFFSET)
        assert row["status"] in ("scored", "unscorable")
    scored = [row for row in rows if row["status"] == "scored"]
    assert scored and (not smoke or len(scored) == len(SMOKE))
    receipt = dict(identity, status="PASS", coverage=len(rows), scored=len(scored),
                   mean_driving_score=mean(row["driving_score"] for row in scored),
                   success_rate=mean(row["success"] for row in scored),
                   terminations=dict(Counter(row["termination"] for row in rows)),
                   node=socket.gethostname(), output=str(out))
    atomic(ROOT / "records" / ("smoke.json" if smoke else "accepted.json"), receipt)
    print({k: receipt[k] for k in ("status", "coverage", "scored", "node", "mean_driving_score", "success_rate")},
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--rank", type=int, choices=range(RANKS))
    args = parser.parse_args()
    path = checkpoint()
    if args.smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        verify_worker()
    bundles = population()
    out = ROOT / ("dsw" if args.smoke else "formal")
    if args.smoke:
        bundles = [bundle for bundle in bundles if bundle.name in SMOKE]
        assert {bundle.name for bundle in bundles} == SMOKE
    if args.rank is not None:
        assert "," not in os.environ["CUDA_VISIBLE_DEVICES"]
        evaluate_scenes(path, out, bundles[args.rank::RANKS], args.rank)
        return
    runtime = read(STAGE4 / "records/navsafe-runtime.json")
    assert runtime["status"] == "PASS"
    assert all(sha(Path(runtime["source"]) / name) == fingerprint
               for name, fingerprint in runtime["source_digests"].items())
    identity = dict(epoch=7, checkpoint=str(path), seed=SEED, scenes=[bundle.name for bundle in bundles],
                    renderer="team_nurec_26.10_ppu_grpc", controller="lqr",
                    harmonizer="disabled", navsafe_commit=runtime["navsafe_commit"])
    identity_file = out / "identity.json"
    if identity_file.is_file():
        assert read(identity_file) == identity
    else:
        atomic(identity_file, identity)
    if args.smoke:
        evaluate_scenes(path, out, bundles, 0)
    else:
        evaluate_full(out, bundles)
        progress(len(bundles), len(bundles), "navsafe")
    summarize(out, identity, args.smoke)


if __name__ == "__main__":
    main()
