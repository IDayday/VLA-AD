"""Run the team NuRec renderer and the frozen NavSafe-∞ scorer."""
import argparse
import math
import os
from pathlib import Path
import signal
import socket
from statistics import mean
import subprocess
import sys
import time

from poollib.common import atomic, read
from poollib.monitor import progress
from select_checkpoint import ROOT, SEED

HERE = Path(__file__).resolve().parent
STAGE4 = ROOT.parent / "1210-edge-navsim-llm-only/stage4"
SOURCE = STAGE4 / "work/navsafe-source"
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
    paths = [str(SOURCE), str(STAGE4 / "work/navsafe-site"), str(HERE)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), NAVSAFE_EVAL_SEED=str(seed), NAVSAFE_DATA_ROOT=str(DATA.parent),
               PY123D_RECENTER="1", SFT_NAVSAFE_SCENE=bundle.name, NAVSAFE_VLA_PYTHON=os.environ["EDGE_VLA_PY"],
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


def attempt(bundle, checkpoint, output, port):
    receipt = output / "accepted.json"
    if receipt.is_file():
        saved = read(receipt)
        assert (saved["token"], saved["seed"], saved["checkpoint"]) == (bundle.name, SEED, str(checkpoint))
        return
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "navsafe_metrics.json"
    if result_path.is_file():
        result_path.rename(result_path.with_name(f"metrics-prior-{time.time_ns()}.json"))
    env = evaluator_environment(bundle, SEED, port)
    env["NUREC_GRPC_ASSET_CACHE"] = str(output / "prescaled-assets")
    cache = ROOT / "work/benchmark-navsafe-render-cache" / socket.gethostname() / str(port)
    render_env = dict(os.environ, ALPASIM_WORK_DIR=str(output / "render-work"),
                      ALPASIM_NATIVE_CACHE_DIR=str(cache), HF_HUB_OFFLINE="1")
    command = [TEAM / "bin/nurec-ppu", "serve-grpc", "--host", "127.0.0.1", "--port", port,
               "--enable-editing-actors", "--renderer", "default", "--cache-size", 8,
               "--artifact-glob", bundle / "*.usdz", "--download-cache-dir", output / "render-work/cache/downloaded-scenes"]
    render_log = output / "render.log"
    previous_bytes = render_log.stat().st_size if render_log.is_file() else 0
    with render_log.open("ab") as log:
        renderer = subprocess.Popen(list(map(str, command)), env=render_env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_renderer(renderer, port)
            command = [HOST, "-B", HERE / "navsafe_eval_entry.py", "--scenario-source", "py123d",
                       "--py123d-data-root", bundle / "arrow", "--py123d-scene-index", 0, "--render-backend", "nurec_grpc",
                       "--model-type", "alpamayo_edge_drivor", "--checkpoint", checkpoint, "--traffic-mode", "semi_reactive",
                       "--controller", "lqr", "--execution-mode", "controller", "--ego-replay-frames", 8, "--replan-rate", 5,
                       "--sim-dt", 0.1, "--eval-seed", SEED, "--eval-frames", 1200, "--route-time-limit-s", 120,
                       "--terminate-on-collision", "--camera-resolution-scale", 1.0, "--recipe-dir",
                       SOURCE / "navsafe/benchmark/recipes/benchmark", "--output-dir", output]
            with (output / "eval.log").open("ab") as stream:
                evaluation = subprocess.run(list(map(str, command)), env=env, stdout=stream,
                                            stderr=subprocess.STDOUT, timeout=3600)
        finally:
            if renderer.poll() is None:
                renderer.terminate()
                try:
                    renderer.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    renderer.kill()
                    renderer.wait()
    with render_log.open("rb") as stream:
        stream.seek(previous_bytes)
        invalid_asset = any(b"PLYGaussianLoader provided path" in line and b"not a file" in line for line in stream)
    if invalid_asset:
        raise RuntimeError(f"An edited scene asset could not be loaded for {bundle.name}")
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
        if evaluation.returncode or not math.isfinite(score):
            raise RuntimeError(f"Invalid NavSafe score for {bundle.name}")
    elif status == "unscorable":
        score = success = None
    else:
        raise RuntimeError(f"Unexpected NavSafe metrics status: {status}")
    atomic(receipt, dict(status=status, token=bundle.name, seed=SEED, checkpoint=str(checkpoint),
                         driving_score=score, success=success, termination=termination,
                         metrics=str(result_path), frames=metrics["frames"]["total"]))


def run_rank(checkpoint, output, rank):
    failed = []
    for bundle in population()[rank::16]:
        directory = output / bundle.name
        try:
            attempt(bundle, checkpoint, directory, 29100 + rank)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            atomic(directory / f"failure-{time.time_ns()}.json",
                   dict(rank=rank, scenario=bundle.name, error=repr(error)))
            failed.append(bundle.name)
    if failed:
        raise RuntimeError(f"NavSafe scenes requiring a retry on rank {rank}: {failed}")


def navsafe(checkpoint, output, smoke):
    output = output.resolve()
    bundles = population()
    output.mkdir(parents=True, exist_ok=True)
    if smoke:
        bundles = [b for b in bundles if b.name in SMOKE]
        assert {b.name for b in bundles} == SMOKE
        for bundle in bundles:
            attempt(bundle, checkpoint, output / bundle.name, 29100)
    else:
        cpus = sorted(os.sched_getaffinity(0))
        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        assert len(devices) == 16 and len(cpus) >= 96
        workers = []
        try:
            for rank, device in enumerate(devices):
                affinity = ",".join(map(str, cpus[rank::16]))
                with (output / f"rank-{rank:02d}.log").open("ab") as stream:
                    workers.append(subprocess.Popen(
                        ["taskset", "-c", affinity, sys.executable, "-B", __file__, str(checkpoint), str(output), str(rank)],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=device), stdout=stream, stderr=subprocess.STDOUT))
            while any(worker.poll() is None for worker in workers):
                done = sum((output / bundle.name / "accepted.json").is_file() for bundle in bundles)
                progress(done, len(bundles), "NavSafe")
                time.sleep(15)
            failures = [rank for rank, worker in enumerate(workers) if worker.returncode]
            if failures:
                raise RuntimeError(f"Incomplete NavSafe ranks {failures}. See {output}/rank-*.log")
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            for worker in workers:
                worker.wait()
    rows = [read(output / bundle.name / "accepted.json") for bundle in bundles]
    for bundle, row in zip(bundles, rows, strict=True):
        assert (row["token"], row["seed"], row["checkpoint"]) == (bundle.name, SEED, str(checkpoint))
    valid = [row for row in rows if row["status"] == "scored"]
    assert valid and all(row["status"] in ("scored", "unscorable") for row in rows)
    if not smoke:
        progress(len(rows), len(rows), "NavSafe")
    return dict(coverage=len(rows), scored=len(valid), protocol="team_nurec_26.10_ppu_grpc_lqr",
                scores=dict(mean_driving_score=mean(row["driving_score"] for row in valid),
                            success_rate=mean(row["success"] for row in valid)))


def stop_rank(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("rank", type=int)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop_rank)
    run_rank(args.checkpoint, args.output, args.rank)
