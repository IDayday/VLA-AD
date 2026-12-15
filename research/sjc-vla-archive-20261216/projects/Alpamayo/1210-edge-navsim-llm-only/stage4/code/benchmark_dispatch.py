"""Prioritize the frozen epoch-4 benchmark jobs in the shared pool."""

import json
import subprocess
import time

from benchmark_inputs import RECORDS, ROOT, SEEDS, STAGE, VARIANTS
from dispatch import CLI, MARKER, POOL
from poollib.common import Pool, read, stamp
from poollib.monitor import snapshot
from prepare_annotations import B4, write


GROUP = "edge1210-frozen-e04-benchmarks"
RUNNERS = {"navtest": "run_navtest.sh", "navhard": "run_early.sh", "hugsim": "run_early.sh",
           "navsafe": "run_navsafe.sh"}
PLAN = {"navtest": (1, SEEDS[1:]), "navhard": (2, SEEDS), "hugsim": (3, SEEDS[:1]), "navsafe": (3, SEEDS[:1])}
G2_ADMISSION = RECORDS / "g2-evaluation-admission.json"
ALPASIM_RESULTS = [RECORDS / f"alpasim-{variant}-{SEEDS[0]}.json" for variant in VARIANTS]
NAVSAFE_RUNTIME = RECORDS / "navsafe-runtime.json"
EARLY = B4 / "selection/early_test"


def code_files(kind):
    local = ROOT / "code"
    files = [local / "benchmark_inputs.py", local / "environment.sh", local / RUNNERS[kind]]
    files += [STAGE / "code" / name for name in ("environment.sh", "stage2_job.py", "prepare_annotations.py",
                                                 "coc_checks.py", "continuation.py")]
    files += [STAGE.parent / "code" / name for name in ("environment.sh", "generation.py", "score_stream.py",
                                                       "campaign.py", "evaluate.py", "verify_frozen.py")]
    files += [STAGE / "native-navtest/code" / name for name in ("generation.py", "reeval_job.py")]
    files += [B4 / "selection/code" / name for name in ("generation.py", "run_evaluation.py", "visuals.py")]
    files += [B4 / "selection/index/accepted.json"]
    if kind == "navtest":
        files.append(local / "navtest_seeds.py")
    elif kind in ("navhard", "hugsim"):
        files += [local / name for name in ("early_bench.py", "native_agent.py", "navhard_predict.py",
                                            "hugsim_run.py", "hugsim_actor.py")]
        files += [EARLY / name for name in ("run.py", "hugsim_run.py", "hugsim_actor.py", "hugsim_idm_limit.py",
                                            "navhard_predict.py", "navhard_score.py", "index/navhard-accepted.json")]
    elif kind == "navsafe":
        files += list(local.glob("navsafe_*.py"))
        files.append(local / "native_agent.py")
        files.append(NAVSAFE_RUNTIME)
    return files


def task_id(kind, variant, seed):
    return f"edge1210-frozen-e04-{kind}-{variant}-s{seed}"


def submit(kind, variant, seed, priority, smoke):
    task = task_id(kind, variant, seed)
    definition = POOL / "tasks" / f"{task}.json"
    if definition.is_file():
        return
    branch = STAGE if variant == "coc" else STAGE.parent
    requires = [branch / "records/train-ready-04.json", smoke]
    if kind == "navsafe":
        requires.extend((RECORDS / "navsafe-inventory.json", NAVSAFE_RUNTIME))
    command = [CLI, "submit", "--id", task, "--group", GROUP, "--priority", str(priority), "--exclusive",
               "--gpus", "16", "--cpus", "160", "--mem-gb", "1380", "--cwd", ROOT,
               "--require-path", MARKER, "--label", "mode=production", "--stall-seconds", "1800"]
    for path in requires:
        command += ["--require-status", f"{path}=PASS"]
    for path in code_files(kind):
        command += ["--code", path]
    command += ["--", "/bin/bash", ROOT / "code" / RUNNERS[kind]]
    if kind in ("navhard", "hugsim"):
        command.append(kind)
    command += [variant, str(seed)]
    result = subprocess.run(list(map(str, command)), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Public pool rejected {task}: {result.stderr.strip()}")
    folder = RECORDS / "queue"
    folder.mkdir(exist_ok=True)
    write(folder / f"{task}.json", json.loads(result.stdout))


def queue():
    all_submitted = True
    for kind, (priority, seeds) in PLAN.items():
        if kind == "navsafe" and not NAVSAFE_RUNTIME.is_file():
            all_submitted = False
            continue
        for variant in VARIANTS:
            smoke = RECORDS / f"dsw-{kind}-{variant}-{seeds[0]}.json"
            if not smoke.is_file():
                all_submitted = False
                continue
            if read(smoke)["status"] != "PASS":
                raise RuntimeError(f"Benchmark smoke not accepted: {smoke}")
            for seed in seeds:
                submit(kind, variant, seed, priority, smoke)
    return all_submitted


def receipt_files():
    return [RECORDS / f"{kind}-{variant}-{seed}.json" for kind, (_, seeds) in PLAN.items()
            for variant in VARIANTS for seed in seeds]


def reaggregated_navsafe():
    settled = set()
    for variant in VARIANTS:
        seed = SEEDS[0]
        path = RECORDS / f"navsafe-{variant}-{seed}.json"
        if not path.is_file():
            continue
        task = task_id("navsafe", variant, seed)
        row = read(path)
        original = str(POOL / "results" / f"{task}.json")
        if (row["status"], row["coverage"], row.get("public_rollout_result")) == ("PASS", 280, original):
            settled.add(task)
    return settled


def main():
    from publish_report import render

    pool = Pool(POOL)
    last = None
    last_report = None
    primary = receipt_files()
    receipts = primary + ALPASIM_RESULTS
    while True:
        all_submitted = queue()
        state = snapshot(pool, GROUP, 180)
        tasks = state["tasks"]
        completed = {row["id"] for row in tasks if row["status"] == "COMPLETE"}
        recovered = reaggregated_navsafe()
        owned = {row["id"] for row in tasks} | {row["node"] for row in tasks if row.get("node")}
        active = [(row["id"], row["status"], row.get("node"), row.get("progress")) for row in tasks]
        alerts = [row for row in state["alerts"] if row["subject"] in owned - recovered]
        if (active, alerts) != last:
            print(json.dumps(dict(time=stamp(), tasks=active, alerts=alerts)), flush=True)
            last = (active, alerts)
        accepted = [str(path) for path in receipts if path.is_file() and read(path)["status"] == "PASS"]
        if read(G2_ADMISSION)["status"] != "PASS" and all(str(path) in accepted for path in primary):
            write(G2_ADMISSION, dict(status="PASS", reason="four_benchmarks_accepted_alpasim_deferred", checked_at=stamp()))
        settled = completed | recovered
        pool_finished = all(row["id"] in settled for row in tasks)
        finished = all_submitted and pool_finished and len(accepted) == len(receipts)
        if finished:
            write(RECORDS / "complete.json", dict(status="PASS", receipts=accepted, completed_at=stamp()))
        if (accepted, finished) != last_report:
            render()
            last_report = (accepted, finished)
        if finished:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
