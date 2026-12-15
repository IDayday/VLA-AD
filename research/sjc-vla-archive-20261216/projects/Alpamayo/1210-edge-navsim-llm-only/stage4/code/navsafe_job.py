"""Evaluate NavSafe-Infinity with the team NuRec gRPC renderer and Edge policy."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
from statistics import mean
import subprocess
import sys
import time

from benchmark_inputs import EPOCH, RECORDS, ROOT, SEEDS, VARIANTS, require_worker, weights
from poollib.monitor import progress
from stage2_job import ELIGIBILITY, NODES, read, stamp, write


SOURCE = ROOT / "work/navsafe-source"
DATA = Path("/mnt/data/NavSafe/full_test")
TEAM = Path("/mnt/data/alpasim/0.197.0-ppu22")
HOST = TEAM / "public/envs/alpasim-common/bin/python"
SMOKE = {"00185dab0ba153b9", "03b66343e1ac5d68"}
INSERT_DIMS_OFFSET = "0,0,0"


def population():
    bundles = sorted(path for path in DATA.iterdir() if path.is_dir() and (path / "manifest.json").is_file())
    if len(bundles) != 280 or any(not (path / "arrow").is_dir() or not list(path.glob("*.usdz")) for path in bundles):
        raise RuntimeError("Incomplete 280-scene NavSafe-Infinity dataset")
    return bundles


def evaluator_environment(bundle, seed, port):
    extra = os.environ["PYTHONPATH"]
    paths = [str(SOURCE), str(ROOT / "work/navsafe-site"), str(ROOT / "code")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), NAVSAFE_EVAL_SEED=str(seed), NAVSAFE_DATA_ROOT=str(DATA.parent),
               PY123D_RECENTER="1", SFT_NAVSAFE_SCENE=bundle.name, NAVSAFE_VLA_PYTHON=os.environ["SFT_EDGE_PY"],
               NAVSAFE_VLA_EXTRA_PYTHONPATH=extra, NUREC_GRPC_HOST="127.0.0.1", NUREC_GRPC_PORT=str(port),
               NUREC_GRPC_CAM_RIG="recon", NUREC_GRPC_TIMEOUT_S="600", NUREC_GRPC_INSERT_CLASS="VEHICLE",
               NUREC_GRPC_STRICT="1", NAVSAFE_NUREC_CACHE_SIZE="8", NUREC_GRPC_ASSET_DIMS_OFFSET=INSERT_DIMS_OFFSET)
    cpu_torch = str(HOST.parent.parent / "lib/python3.12/site-packages/torch/lib")
    native_libs = [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p and p != cpu_torch]
    env["SFT_NAVSAFE_NATIVE_LIBS"] = os.pathsep.join(native_libs)
    env["LD_LIBRARY_PATH"] = os.pathsep.join([cpu_torch, *native_libs])
    if bundle.name == "5d12ad55fdd858e1":
        env["NAVSAFE_INSERT_CLASS_PER_SCENE"] = "1"
    handoff = subprocess.check_output([str(HOST), "-B", "-m", "navsafe.benchmark.scenario_cli", "bundle", "--handoff", str(bundle)],
                                      env=env, text=True, timeout=120)
    env["NUREC_GRPC_HANDOFF"] = handoff.strip()
    if not env["NUREC_GRPC_HANDOFF"]:
        raise RuntimeError(f"Missing NavSafe reconstruction handoff for {bundle.name}")
    return env


def wait_renderer(process, port):
    deadline = time.monotonic() + 420
    while time.monotonic() < deadline and process.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"NuRec gRPC failed to bind port {port}, exit={process.poll()}")


def coc_evidence(output, token):
    rows = [json.loads(line) for line in (output / "coc.jsonl").read_text().splitlines()]
    if not rows or any(row["token"] != token for row in rows):
        raise RuntimeError(f"Missing CoC generation records for {token}")
    return dict(steps=len(rows), nonempty=sum(bool(row["text"]) for row in rows),
                at_budget=sum(row["boundary_at_budget"] for row in rows))


def attempt(bundle, checkpoint, seed, variant, output, port):
    receipt = output / "accepted.json"
    if receipt.is_file():
        saved = read(receipt)
        if saved.get("insert_dims_offset") == INSERT_DIMS_OFFSET:
            if variant == "coc" and saved.get("coc") is None:
                saved["coc"] = coc_evidence(output, bundle.name)
                write(receipt, saved)
            return
        receipt.rename(receipt.with_name(f"accepted-prior-{time.time_ns()}.json"))
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "navsafe_metrics.json"
    if result_path.is_file():
        result_path.rename(result_path.with_name(f"metrics-prior-{time.time_ns()}.json"))
    env = evaluator_environment(bundle, seed, port)
    env["SFT_BENCHMARK_VARIANT"] = variant
    if variant == "coc":
        evidence = output / "coc.jsonl"
        if evidence.is_file():
            evidence.rename(evidence.with_name(f"coc-prior-{time.time_ns()}.jsonl"))
        env["SFT_NAVSAFE_EVIDENCE"] = str(evidence)
    env["NUREC_GRPC_ASSET_CACHE"] = str(output / "prescaled-assets")
    renderer_cache = ROOT / "work/navsafe-render-cache" / socket.gethostname() / str(port)
    render_env = dict(os.environ, ALPASIM_WORK_DIR=str(output / "render-work"),
                      ALPASIM_NATIVE_CACHE_DIR=str(renderer_cache), HF_HUB_OFFLINE="1")
    command = [TEAM / "bin/nurec-ppu", "serve-grpc", "--host", "127.0.0.1", "--port", str(port),
               "--enable-editing-actors", "--renderer", "default", "--cache-size", "8", "--artifact-glob", bundle / "*.usdz",
               "--download-cache-dir", output / "render-work/cache/downloaded-scenes"]
    with (output / "render.log").open("ab") as log:
        renderer = subprocess.Popen(list(map(str, command)), env=render_env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_renderer(renderer, port)
            command = [HOST, "-B", ROOT / "code/navsafe_eval_entry.py", "--scenario-source", "py123d",
                       "--py123d-data-root", bundle / "arrow", "--py123d-scene-index", "0", "--render-backend", "nurec_grpc",
                       "--model-type", "alpamayo_edge_e04", "--checkpoint", checkpoint, "--traffic-mode", "semi_reactive",
                       "--controller", "lqr", "--execution-mode", "controller", "--ego-replay-frames", "8", "--replan-rate", "5",
                       "--sim-dt", "0.1", "--eval-seed", str(seed), "--eval-frames", "1200", "--route-time-limit-s", "120",
                       "--terminate-on-collision", "--camera-resolution-scale", "1.0", "--recipe-dir",
                       SOURCE / "navsafe/benchmark/recipes/benchmark", "--output-dir", output]
            with (output / "eval.log").open("ab") as stream:
                evaluation = subprocess.run(list(map(str, command)), env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=3600)
        finally:
            if renderer.poll() is None:
                renderer.terminate()
                try:
                    renderer.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    renderer.kill()
                    renderer.wait()

    if not result_path.is_file():
        raise RuntimeError(f"NavSafe returned {evaluation.returncode} without metrics for {bundle.name}")
    metrics = read(result_path)
    status = metrics["status"]
    termination = metrics["termination"]["reason"]
    plans = read(output / "plan_records.json")["predictions"]
    if termination == "infra_failure" or not any(not row.get("is_warmup", False) for row in plans):
        raise RuntimeError(f"Incomplete NavSafe episode for {bundle.name}: {termination}")
    if status == "scored":
        score = metrics["metrics"]["driving_score"]
        success = metrics["metrics"]["success"]
        if evaluation.returncode != 0 or not math.isfinite(score):
            raise RuntimeError(f"Invalid NavSafe score for {bundle.name}")
    elif status == "unscorable":
        score = success = None
    else:
        raise RuntimeError(f"Unexpected NavSafe metrics status: {status}")
    generated = coc_evidence(output, bundle.name) if variant == "coc" else None
    write(receipt, dict(status=status, token=bundle.name, variant=variant, seed=seed, driving_score=score, success=success,
                        termination=termination, metrics=str(result_path), frames=metrics["frames"]["total"],
                        insert_dims_offset=INSERT_DIMS_OFFSET, coc=generated))


def aggregate(args, root, bundles, checkpoint, host, prefix, source_result=None):
    rows = [read(root / bundle.name / "accepted.json") for bundle in bundles]
    for bundle, row in zip(bundles, rows, strict=True):
        if ((row["token"], row["variant"], row["seed"], row["insert_dims_offset"]) !=
                (bundle.name, args.variant, args.seed, INSERT_DIMS_OFFSET)
                or row["status"] not in {"scored", "unscorable"}):
            raise RuntimeError(f"Invalid NavSafe receipt for {bundle.name}")
    scored = [row for row in rows if row["status"] == "scored"]
    if not scored:
        raise RuntimeError("No scorable NavSafe episodes")
    result = dict(status="PASS", variant=args.variant, epoch=EPOCH, seed=args.seed, coverage=len(rows),
                  scored=len(scored), mean_driving_score=mean(row["driving_score"] for row in scored),
                  success_rate=mean(row["success"] for row in scored), output=str(root), checkpoint=str(checkpoint),
                  renderer="team_nurec_26.10_ppu_grpc", insert_dims_offset=INSERT_DIMS_OFFSET,
                  harmonizer="disabled", controller="lqr", accepted_at=stamp(), node=host)
    if args.variant == "coc":
        result["coc"] = {key: sum(row["coc"][key] for row in rows) for key in ("steps", "nonempty", "at_budget")}
    if source_result is not None:
        result.update(aggregation_node=socket.gethostname(), public_rollout_result=str(source_result))
    write(RECORDS / f"{prefix}-{args.variant}-{args.seed}.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("seed", type=int, choices=SEEDS[:1])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--rank", type=int)
    mode.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    checkpoint = weights(args.variant)
    prefix = "dsw-navsafe" if args.smoke else "navsafe"
    root = ROOT / "runs" / prefix / args.variant / str(args.seed)
    bundles = population()
    if args.aggregate_only:
        task = f"edge1210-frozen-e04-navsafe-{args.variant}-s{args.seed}"
        source_result = ROOT.parents[2] / "compute-pool/pools/main/results" / f"{task}.json"
        source = read(source_result)
        if source["status"] not in {"COMPLETE", "FAILED"}:
            raise RuntimeError("The NavSafe rollout worker must exit before reaggregation")
        aggregate(args, root, bundles, checkpoint, source["node"], prefix, source_result)
        return
    if args.rank is None:
        host = require_worker(args.smoke)
    else:
        host = socket.gethostname()
        if (host not in {f"{node}-master-0" for node in NODES} or not ELIGIBILITY.is_file()
                or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 1):
            raise RuntimeError("A NavSafe rank requires one assigned card on an accepted worker")
        signal.signal(signal.SIGTERM, stop_rank)
    if args.smoke:
        bundles = [bundle for bundle in bundles if bundle.name in SMOKE]
        if len(bundles) != len(SMOKE):
            raise RuntimeError("Missing original or edited NavSafe smoke scene")
    if args.rank is not None or args.smoke:
        rank = args.rank or 0
        failed = []
        for bundle in bundles[rank::1 if args.smoke else 16]:
            output = root / bundle.name
            try:
                attempt(bundle, checkpoint, args.seed, args.variant, output, 29100 + rank)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                if args.smoke:
                    raise
                failed.append(bundle.name)
                write(output / f"failure-{time.time_ns()}.json",
                      dict(error=type(exc).__name__, detail=str(exc), rank=rank, failed_at=stamp()))
                print(f"NavSafe scene {bundle.name} failed: {exc}", file=sys.stderr, flush=True)
        if failed:
            raise RuntimeError(f"NavSafe scenes requiring a retry on rank {rank}: {', '.join(failed)}")
        if not args.smoke:
            return
    else:
        cpus = sorted(os.sched_getaffinity(0))
        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        root.mkdir(parents=True, exist_ok=True)
        workers = []
        try:
            for rank, device in enumerate(devices):
                command = ["taskset", "-c", ",".join(map(str, cpus[rank::16])), sys.executable, "-B", __file__,
                           args.variant, str(args.seed), "--rank", str(rank)]
                with (root / f"rank-{rank:02}.log").open("ab") as stream:
                    workers.append(subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                                                    stdout=stream, stderr=subprocess.STDOUT))
            while any(worker.poll() is None for worker in workers):
                progress(sum((root / bundle.name / "accepted.json").is_file() for bundle in bundles), len(bundles), "navsafe")
                time.sleep(15)
            failed_ranks = [rank for rank, worker in enumerate(workers) if worker.returncode != 0]
            if failed_ranks:
                raise RuntimeError(f"Incomplete NavSafe ranks {failed_ranks}; logs in {root}")
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            for worker in workers:
                worker.wait()
    aggregate(args, root, bundles, checkpoint, host, prefix)


def stop_rank(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    main()
