"""Start one isolated worker per allocated device without modifying the queue."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

from batch_contract import HEADS, INTEGRATION, MAIN_SEED, RESOURCES, SEEDS, TASK, exclusive, read, write

CODE = TASK / "code"
NAV_SPLITS = [(version, split) for version in (1, 2) for split in ("TRAIN", "TUNE", "TEST", "NAVHARD")
              if version == 2 or split != "NAVHARD"]
PILOTS = {"alpasim": "clipgt-026d6a39-bd8f-4175-bc61-fe50ed0403a3",
          "hugsim": "pandaset/scene-033-easy-00"}


def assignments(stage, ranks, smoke):
    field = "clip_id" if stage == "alpasim" else "scenario_id"
    population = [row[field] for row in read(RESOURCES / f"{stage}.json")]
    population.remove(PILOTS[stage])
    population.insert(0, PILOTS[stage])
    if smoke:
        population = population[:max(1, ranks // len(HEADS))]
    groups = [defaultdict(list) for _ in range(ranks)]
    for i, model in enumerate(HEADS):
        rank_ids = list(range(i, ranks, len(HEADS))) or [0]
        for j, scene in enumerate(population):
            groups[rank_ids[j % len(rank_ids)]][model].extend(
                {field: scene, "seed": seed} for seed in ((MAIN_SEED,) if smoke else SEEDS))
    return groups


def ready_alpa(root, head):
    done = set()
    for path in sorted(root.glob("attempt-*/receipts/*.json")):
        row = read(path)
        if row["success"] and row.get("replay") and row["model"] == f"qwen-{head}":
            key = row["clip_id"], row["seed"]
            if key in done:
                raise ValueError(f"Multiple valid receipts for {key}")
            done.add(key)
    return done


def closed(args, rank):
    groups = assignments(args.stage, args.ranks, args.smoke)
    worker = args.output / f"rank-{rank:02}"
    for head, cases in groups[rank].items():
        root = worker / head
        with exclusive(root / ".dispatch.lock"):
            if args.stage == "alpasim":
                done = ready_alpa(root, head)
                remaining = [row for row in cases if (row["clip_id"], row["seed"]) not in done]
                if not remaining:
                    continue
                attempt = len(list(root.glob("attempt-*")))
                cases_path = root / f"cases-{attempt:03}.json"
                write(cases_path, remaining)
                command = [CODE / "run_alpa.sh", head, root / f"attempt-{attempt:03}", "--cases", cases_path,
                           "--port-base", str(args.port_base + rank * 16)]
                if args.smoke:
                    command += ["--steps", "45"]
            else:
                cases_path = root / "cases.json"
                if cases_path.exists() and read(cases_path) != cases:
                    raise ValueError(f"HUGSIM placement changed in {root}")
                write(cases_path, cases)
                command = [CODE / "run_hug.sh", head, root / "eval", "--cases", cases_path]
            subprocess.run(command, check=True)


def nav(args, rank):
    cohort = TASK / "work/dsw-nav" if args.smoke else RESOURCES
    command = [INTEGRATION / "code/run_model.sh", CODE / "nav_run.py", "infer", args.output,
               "--queries", cohort / "nav-queries.json", "--ranks", str(args.ranks), "--rank", str(rank)]
    command.extend(["--chunk", "1" if args.smoke else str(args.chunk)])
    subprocess.run(command, check=True)


def scoring(args, rank):
    cohort = TASK / "work/dsw-nav" if args.smoke else RESOURCES
    for version, split in NAV_SPLITS:
        root = args.output / f"v{version}-{split}"
        subprocess.run([sys.executable, "-B", CODE / "nav_run.py", "score", root / "scores",
                        "--scoring", cohort / "nav-scoring.json", "--queries", cohort / "nav-queries.json",
                        "--predictions", args.predictions, "--version", str(version), "--split", split,
                        "--ranks", str(args.ranks), "--rank", str(rank)], check=True)


def summarize_nav(args):
    cohort = TASK / "work/dsw-nav" if args.smoke else RESOURCES
    for version, split in NAV_SPLITS:
        root = args.output / f"v{version}-{split}"
        subprocess.run([sys.executable, "-B", CODE / "nav_run.py", "combine", root / "summary",
                        "--scoring", cohort / "nav-scoring.json", "--scores", root / "scores",
                        "--version", str(version), "--split", split], check=True)


def supervise(args):
    import time

    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if args.stage != "nav-score" and (len(devices) != args.ranks or len(set(devices)) != args.ranks or "" in devices):
        raise ValueError(f"Expected {args.ranks} explicitly assigned GPU IDs, got {devices}")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < args.ranks:
        raise ValueError("Worker placement requires one or more cores per rank")
    config = {"stage": args.stage, "ranks": args.ranks, "smoke": args.smoke,
              "predictions": str(args.predictions) if args.predictions else None,
              "chunk": args.chunk}
    with exclusive(args.output / "dispatch.lock"), ExitStack() as logs:
        manifest = args.output / "dispatch.json"
        if manifest.exists() and read(manifest) != config:
            raise ValueError("Cannot resume this directory with a different evaluation contract")
        write(manifest, config)
        attempt = len(list(args.output.glob("dispatch-*.json")))
        write(args.output / f"dispatch-{attempt:03}.json", {
            "hostname": socket.gethostname(), "queue_task": os.environ.get("COMPUTE_POOL_TASK"),
            "devices": devices if args.stage != "nav-score" else [],
            "cpu_sets": [cpus[rank::args.ranks] for rank in range(args.ranks)]})
        if args.stage != "nav-score":
            runtime = args.output / f"environment-{attempt:03}.json"
            subprocess.run([INTEGRATION / "code/run_model.sh", CODE / "environment.py", runtime],
                           env=dict(os.environ, QWEN_DRIVE_RUN_CACHE=str(args.output / "cache" / "preflight")),
                           check=True)
            first_runtime = args.output / "environment-000.json"
            if first_runtime.is_file() and read(first_runtime) != read(runtime):
                raise ValueError("Runtime binding changed across attempts")
        children = {}
        try:
            for rank in range(args.ranks):
                limits = cpus[rank::args.ranks]
                command = ["taskset", "-c", ",".join(map(str, limits)), sys.executable,
                           "-B", __file__, *sys.argv[1:], "--rank", str(rank)]
                env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                           PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES=(
                               "" if args.stage == "nav-score" else devices[rank]),
                           QWEN_DRIVE_RUN_CACHE=str(args.output / "cache" / f"rank-{rank:02}"))
                log = logs.enter_context((args.output / f"rank-{rank:02}.{attempt:03}.log").open("x"))
                children[rank] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            while any(child.poll() is None for child in children.values()):
                time.sleep(3)
            statuses = {rank: child.returncode for rank, child in children.items()}
            write(args.output / "rank-status.json", statuses)
            if any(statuses.values()):
                return 1
            if args.stage == "nav-score":
                summarize_nav(args)
        finally:
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                if child.poll() is None:
                    child.wait(timeout=60)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("nav", "nav-score", "hugsim", "alpasim"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranks", type=int, default=16)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--port-base", type=int, default=19760)
    parser.add_argument("--chunk", type=int, default=96)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(TASK / "work"):
        parser.error("Use a batch-local output directory")
    if bool(args.predictions) != (args.stage == "nav-score"):
        parser.error("Specify --predictions only for navigation scoring")
    if args.ranks < 1 or (args.rank is not None and not 0 <= args.rank < args.ranks):
        parser.error("Invalid worker allocation")
    if args.rank is None:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        return supervise(args)
    {"nav": nav, "nav-score": scoring, "alpasim": closed, "hugsim": closed}[args.stage](args, args.rank)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
