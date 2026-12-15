"""Prepare or explicitly submit the three Pod-bound SFT tasks in the main pool."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from compose import compose
from configure_stage5 import configure
from node_entry import TRANSPORTS
from screen import PROJECT, STAGE, digest, read, write
from stage5_state import checkpoint_files, checkpoint_receipt


POOL = PROJECT.parent / "compute-pool"
CLI = POOL / "bin/pool"
MAIN = POOL / "pools/main"
NODES = ("dlc1eyurd7t0qa1g", "dlc1jonuvfsbuhmc", "dlc19z22h7q4016k")
EVAL_ADMISSION = "/dev/shm/edge1210-stage5-navtest"
DSW = STAGE / "records/dsw-accepted.json"
LAYOUT_COMPARISON = STAGE / "records/performance/training-batch-layout-comparison.json"


def marker(pod):
    return f"/dev/shm/edge1210-stage5-{pod}"


def acceptance(run):
    """Verify both epochs of the multicard short run, including rank RNG and continuation."""
    cluster = read(run / "cluster.json")
    if cluster["mode"] != "multicard-smoke":
        raise ValueError("A 48-card smoke receipt must come from a multicard-smoke trial")
    for phase in ("first-epoch", "resume"):
        for rank in range(3):
            if read(run / phase / f"done-rank-{rank}.json")["status"] != "PASS":
                raise ValueError(f"Rank {rank} did not finish {phase}")
    roster = read(run / "roster-accepted.json")
    for epoch in (1, 2):
        row = read(run / "train" / f"epoch-{epoch:02}.json")
        if (row["status"], row["epoch"], row["world_size"], row["step"], row["max_steps"]) != (
                "PASS", epoch, 48, epoch * roster["optimizer_steps_per_epoch"],
                2 * roster["optimizer_steps_per_epoch"]):
            raise ValueError(f"Invalid 48-card trial checkpoint at epoch {epoch}")
        path = Path(row["checkpoint"])
        if len(row["files"]) != len(checkpoint_files(48)) or checkpoint_receipt(path, 48) != row["files"]:
            raise ValueError(f"Checkpoint changed or is incomplete: {path}")
    if read(run / "train/training-audit-01.json")["status"] != "PASS":
        raise ValueError("Missing optimizer update evidence")
    if read(run / "train/training-audit-02.json")["status"] != "PASS":
        raise ValueError("No optimizer update after resuming the trial")
    return dict(status="PASS", world_size=48, resumed=True, trial=str(run), pods=cluster["pods"])


def cloud_lease(jobs, timeout):
    sys.path.insert(0, str(PROJECT.parent / "dlc-job-monitor"))
    from wait_for_jobs import get_job

    now = datetime.now(timezone.utc)
    with ThreadPoolExecutor(max_workers=3) as pool:
        replies = list(pool.map(lambda job: get_job(os.environ["REGION"], job, 10), jobs))
    by_node = {}
    for job, reply in zip(jobs, replies, strict=True):
        if (reply["JobId"], reply["Status"]) != (job, "Running"):
            raise ValueError(f"Formal training requires a live cloud job: {job}")
        started = datetime.fromisoformat(reply["GmtRunningTime"])
        ends = started + timedelta(minutes=reply["JobMaxRunningTimeMinutes"])
        by_node[job] = ends
    stop = min(*by_node.values(), now + timedelta(seconds=timeout)) - timedelta(minutes=20)
    if stop <= now:
        raise ValueError("The selected DLC jobs have insufficient lease remaining for a new training attempt")
    return dict(status="PASS", checked_at=now.isoformat(),
                estimated_lease_ends={job: value.isoformat() for job, value in by_node.items()},
                checkpoint_deadline=stop.timestamp(), checkpoint_deadline_utc=stop.isoformat())


def resume_point(canonical):
    output = canonical / "train"
    receipt = read(output / "resume-ready.json")
    checkpoint = Path(receipt["checkpoint"])
    if (checkpoint.parent != output or receipt["status"] != "PASS" or receipt["world_size"] != 48
            or len(receipt["files"]) != len(checkpoint_files(48))
            or receipt["files"] != checkpoint_receipt(checkpoint, 48)
            or not 0 < receipt["step"] < receipt["max_steps"]):
        raise ValueError(f"No valid incomplete 48-card run to resume at {output}")
    for attempt in (STAGE / "runs").iterdir():
        if not (attempt / "start.json").exists():
            continue
        cluster = read(attempt / "cluster.json")
        if Path(cluster.get("canonical_run", attempt)) != canonical:
            continue
        if any(not (MAIN / "results" / f"edge1210-mixed-{attempt.name}-r{rank}.json").exists()
               for rank in range(3)):
            raise ValueError(f"The previous training task is still active: {attempt}")
    return checkpoint


def prepare(args):
    if args.rdma_gradient_schedule != "native" and args.transport != "rdma-host":
        raise ValueError("Select host-staged RDMA for this gradient communication schedule")
    if args.rdma_gradient_schedule in ("staged", "ring-chunked", "packed") and not args.profile:
        raise ValueError("The custom gradient hook uses the profiled training entry point")
    root = STAGE / "runs" / args.run
    if (root / "start.json").exists():
        raise ValueError("The trial has already been released; use a new run name")
    if len(set(args.jobs)) != 3:
        raise ValueError("Each node rank requires a distinct DLC JobId")
    pods = [f"{job}-master-0" for job in args.jobs]
    canonical = args.resume_run.resolve() if args.resume_run else root
    layout = dict(global_batch=96, micro_batch=1, epochs=2 if args.mode == "multicard-smoke" else 8)
    if args.resume_run:
        if args.mode != "formal" or canonical.parent != STAGE / "runs" or canonical == root:
            raise ValueError("Resume a previous stage-five formal run into a new attempt identity")
        layout.update(read(canonical / "cluster.json").get("layout", {}))
    for name, value in layout.items():
        supplied = getattr(args, name)
        if args.resume_run and supplied is not None and supplied != value:
            raise ValueError(f"Cannot change {name} when resuming a formal run")
        setattr(args, name, value if supplied is None else supplied)
    if args.epochs < 1 or (args.mode == "multicard-smoke" and args.epochs != 2):
        raise ValueError("Use a positive epoch count and retain the two-epoch smoke protocol")
    layout = {name: getattr(args, name) for name in layout}
    cluster = dict(mode=args.mode, job_ids=args.jobs, pods=pods, rank_marker={p: marker(p) for p in pods}, layout=layout)
    if args.resume_run:
        cluster["canonical_run"] = str(canonical)
    cluster_path = root / "cluster.json"
    if cluster_path.exists() and read(cluster_path) != cluster:
        raise ValueError("The rank assignment changed; use a new trial name")
    write(cluster_path, cluster)
    roster = compose(root, args.mode, global_batch=args.global_batch, epochs=args.epochs)
    write(root / "roster-accepted.json", roster)
    checkpoint = None
    if args.resume_run:
        if read(canonical / "roster-accepted.json")["roster_sha256"] != roster["roster_sha256"]:
            raise ValueError("The candidate roster changed since the previous formal attempt")
        checkpoint = resume_point(canonical)
    deadline = 0
    if args.mode == "formal" and args.submit:
        lease = cloud_lease(args.jobs, args.timeout_seconds)
        write(root / "lease.json", lease)
        deadline = lease["checkpoint_deadline"]
    config = configure(args.mode, Path(roster["roster"]), canonical / "train", root / "config",
                       deadline=deadline, resume=checkpoint, all_parameters_used=args.all_parameters_used, **layout)
    return root, pods, config


def queue_commands(root, pods, config, args):
    name = f"edge1210-mixed-{root.name}"
    base = [CLI, "submit", "--group", name, "--exclusive", "--gpus", "16", "--cpus",
            "160", "--mem-gb", "1250", "--cwd", STAGE, "--label", "mode=production"]
    go = f"{root / 'start.json'}=START"
    sources = [STAGE / "code" / name for name in (
        "node_entry.py", "evaluate.sh", "train.sh", "environment.sh", "mixed_data.py", "sampling.py",
        "partial_joint.py", "stage5_audit.py", "stage5_state.py", "screen.py",
    )]
    sources += [STAGE.parent / "code/joint.py", config, root / "cluster.json", root / "roster-accepted.json", DSW]
    if args.mode == "formal":
        sources.append(STAGE / "code/formal_audit.py")
    if args.profile:
        sources.append(STAGE / "code/profiled_train.py")
    if args.micro_batch == 2:
        sources.append(STAGE / "code/batched_joint.py")
    audited = [item for source in sources for item in ("--code", source)]
    timeout = "14400" if args.mode == "multicard-smoke" else str(args.timeout_seconds)
    commands = []
    environment = ["--env", f"STAGE5_TRANSPORT={args.transport}"]
    if args.profile:
        environment += ["--env", f"STAGE5_PROFILE_DIR={root / 'timing'}"]
    if args.rdma_gradient_schedule != "native":
        environment += ["--env", "PCCL_ALGO=Ring", "--env", "PCCL_PROTO=Simple"]
    if args.rdma_gradient_schedule in ("staged", "packed"):
        environment += ["--env", "STAGE5_STAGED_ALLREDUCE=1"]
    if args.rdma_gradient_schedule == "packed":
        environment += ["--env", "STAGE5_PACK_ALLREDUCE=1"]
    if args.rdma_gradient_schedule == "ring-chunked":
        environment += ["--env", "STAGE5_CHUNK_ALLREDUCE=1"]
    for rank, pod in enumerate(pods):
        commands.append((f"{name}-r{rank}", [
            *base, "--priority", "1", "--stall-seconds", "2400", "--timeout-seconds", timeout,
            "--require-path", marker(pod), "--require-status", go, *environment, *audited,
            "--", "/bin/bash", STAGE / "code/evaluate.sh", "train", args.mode, root, str(rank)]))
    if args.mode == "formal" and not args.resume_run:
        for epoch in range(1, args.epochs + 1):
            commands.append((f"{name}-navtest-e{epoch:02}", [
                *base, "--priority", "2", "--stall-seconds", "1800", "--timeout-seconds", "7200",
                "--require-path", EVAL_ADMISSION, "--require-status", go,
                "--require-status", f"{root / 'train' / f'epoch-{epoch:02}.json'}=PASS",
                "--code", STAGE / "code/evaluate.sh", "--code", STAGE / "code/eval_stage5.py",
                "--", "/bin/bash", STAGE / "code/evaluate.sh", "eval", root, str(epoch)]))
    return [(task, [*map(str, argv[:2]), "--id", task, *map(str, argv[2:])]) for task, argv in commands]


def queue(args, root, pods, config):
    commands = queue_commands(root, pods, config, args)
    preview = root / "queue-preview.json"
    planned = dict(commands=[[task, argv] for task, argv in commands], config_sha256=digest(config),
                   roster_sha256=digest(root / "roster.json"))
    if (preview.exists() and read(preview) != planned
            and any((MAIN / "tasks" / f"{task}.json").exists() for task, _ in commands)):
        raise ValueError("A published definition belongs to a previous preview; choose a new run name")
    write(preview, planned)
    if not args.submit:
        return
    if not DSW.is_file() or read(DSW)["status"] != "PASS":
        raise ValueError("DSW single-card acceptance is required")
    if args.mode == "formal":
        if not args.multicard_trial:
            raise ValueError("A completed 48-card short trial is required before full training")
        write(root / "multicard-accepted.json", acceptance(args.multicard_trial.resolve()))
        if args.layout_trial:
            comparison = read(LAYOUT_COMPARISON)
            matches = [row for row in comparison["cases"] if row["trial"] == args.layout_trial]
            if len(matches) != 1:
                raise ValueError("Unknown batch-layout trial")
            case = matches[0]
            trial = STAGE / "work/performance" / f"real32-{args.layout_trial}"
            trial_cluster = read(trial / "cluster.json")
            if (comparison["status"], comparison["world_size"], case["status"], case["global_batch"],
                case["micro_batch"], case["transport"], case["rank_results"], trial_cluster["pods"],
                args.rdma_gradient_schedule, args.all_parameters_used) != (
                    "PASS", 48, "PASS", args.global_batch, args.micro_batch, args.transport, ["COMPLETE"] * 3,
                    pods, "staged", True):
                raise ValueError("Formal execution differs from the validated 48-card layout")
            write(root / "batch-layout-accepted.json", dict(status="PASS", comparison=str(LAYOUT_COMPARISON),
                  comparison_sha256=digest(LAYOUT_COMPARISON), measured=case))
    for job, pod in zip(args.jobs, pods):
        live = read(MAIN / "nodes" / pod / "LIVE.json")
        bound = read(MAIN / "bindings" / f"{pod}.json")
        hello = read(MAIN / "nodes" / pod / "HELLO.json")
        if (live.get("node"), live.get("instance_id"), bound.get("instance_id"), bound.get("status")) != (
                pod, job, job, "BOUND"):
            raise ValueError(f"No matching live main-pool binding for rank {pod}")
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(live["time"])).total_seconds()
        if age > 180 or hello["fingerprint"] != bound["fingerprint"] or len(hello["devices"]) != 16:
            raise ValueError(f"Stale or incompatible main-pool binding for {pod}")
    for job, pod in zip(args.jobs, pods):
        response = json.loads(subprocess.check_output([
            str(PROJECT.parent / "bin/dlc-connect"), "exec", job, "-o", "json", "--pod", pod,
            "--timeout", "30s", "--", "/bin/sh", "-c",
            'set -eu; test "$(hostname)" = "$1"; umask 022; touch "$2" "$3"; test -r "$2"',
            "mark-stage5", pod, marker(pod), EVAL_ADMISSION,
        ], text=True))
        if response.get("Code") != "Success" or response.get("RemoteExitCode") != 0:
            raise RuntimeError(f"Could not mark {pod}: {response.get('Code')} / {response.get('ExecutionState')} / "
                               f"{response.get('Message')} / {response.get('Stderr')}")
    for task, argv in commands:
        existing = MAIN / "tasks" / f"{task}.json"
        if existing.is_file():
            row = read(existing)
            actual = [item.replace("{workspace}", str(PROJECT.parent)) for item in row["argv"]]
            if actual != argv[argv.index("--") + 1:] or row["id"] != task:
                raise ValueError(f"Existing queue identity has a different command: {task}")
            write(root / "queue" / f"{task}.json", row)
            continue
        result = subprocess.run(argv, check=True, capture_output=True, text=True)
        write(root / "queue" / f"{task}.json", json.loads(result.stdout))
    # Every job remains blocked until all ranks and evaluations are published.
    write(root / "start.json", dict(status="START", pods=pods, ranks=3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("multicard-smoke", "formal"))
    parser.add_argument("run")
    parser.add_argument("--jobs", nargs=3, default=list(NODES))
    parser.add_argument("--multicard-trial", type=Path)
    parser.add_argument("--resume-run", type=Path)
    parser.add_argument("--global-batch", type=int, choices=(96, 192, 384))
    parser.add_argument("--micro-batch", type=int, choices=(1, 2))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--layout-trial")
    parser.add_argument("--transport", choices=TRANSPORTS, default="tcp")
    parser.add_argument("--rdma-gradient-schedule", choices=("native", "ring", "staged", "ring-chunked", "packed"),
                        default="native")
    parser.add_argument("--all-parameters-used", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=172800)
    parser.add_argument("--submit", action="store_true", help="Publish jobs to the public pool")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", args.run):
        parser.error("Use a short unique lowercase trial name")
    if any(not re.fullmatch(r"dlc[a-z0-9]+", job) for job in args.jobs):
        parser.error("Use actual DLC JobIds")
    root, pods, config = prepare(args)
    queue(args, root, pods, config)
    print(root, flush=True)
