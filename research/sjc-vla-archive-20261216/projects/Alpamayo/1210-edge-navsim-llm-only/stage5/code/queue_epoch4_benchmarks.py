"""Queue four main-seed NAVTEST runs, followed by four main-seed NAVHARD runs."""

import argparse
import json
from pathlib import Path
import subprocess

from screen import BATCH4, PROJECT, STAGE, read, write


CLI = PROJECT.parent / "compute-pool/bin/pool"
MAIN = PROJECT.parent / "compute-pool/pools/main"
SEED = 20261121
GATE = "epoch04-primary-benchmark-queue.json"


def jobs(run):
    local = STAGE / "code"
    bench = STAGE.parent / "stage4/code"
    selection = BATCH4 / "selection"
    early = selection / "early_test"
    navtest_code = [local / name for name in ("environment.sh", "eval_stage5.py", "screen.py", "stage5_state.py")]
    navtest_code += [selection / "code" / name for name in ("run_evaluation.py", "generation.py")]
    navtest_code += [STAGE.parent / "code" / name for name in ("generation.py", "score_stream.py", "verify_frozen.py")]
    navhard_code = [local / name for name in ("environment.sh", "navhard_stage5.py", "screen.py", "stage5_state.py")]
    navhard_code += [bench / name for name in ("early_bench.py", "benchmark_inputs.py", "native_agent.py",
                                              "navhard_predict.py")]
    navhard_code += [early / name for name in ("run.py", "navhard_predict.py", "navhard_score.py")]
    group = f"edge1210-mixed-{run.name}-e04-primary"
    epochs = range(1, 5)
    base_requires = [run / "train/epoch-04-paused.json", run / GATE]
    for kind, mem, files in (("navtest", 1250, navtest_code), ("navhard", 1380, navhard_code)):
        for epoch in epochs:
            ident = f"{group}-{kind}-e{epoch:02}"
            requires = [*base_requires, run / "train" / f"epoch-{epoch:02}.json"]
            argv = [CLI, "submit", "--id", ident, "--group", group, "--priority", 1, "--exclusive",
                    "--gpus", 16, "--cpus", 160, "--mem-gb", mem, "--cwd", STAGE,
                    "--label", "mode=production", "--require-path", "/dev/shm/edge1210-stage5-navtest",
                    "--stall-seconds", 1800, "--timeout-seconds", 7200]
            if kind == "navhard":
                command = [local / "run_navhard.sh", run, epoch]
            else:
                command = [local / "evaluate.sh", "eval", run, epoch]
            for path in requires:
                argv.extend(("--require-status", f"{path}=PASS"))
            for path in files:
                argv.extend(("--code", path))
            argv.extend(("--", "/bin/bash", *command))
            yield dict(id=ident, kind=kind, epoch=epoch, seed=SEED, priority=1, argv=list(map(str, argv)))


def queue(run):
    gate = run / GATE
    original_start = run / "start.json"
    original = read(original_start)
    previous_ids = [f"edge1210-mixed-{run.name}-navtest-e{epoch:02}" for epoch in range(1, 6)]
    previous_gate = run / "epoch04-benchmark-queue.json"
    if previous_gate.exists():
        earlier = read(previous_gate)
        if earlier["status"] != "SUPERSEDED":
            raise ValueError("Close the previous benchmark gate before publishing its replacement")
        previous_ids.extend(row["id"] for row in earlier["tasks"])
    if original["status"] not in ("START", "EPOCH04_CUTOVER"):
        raise ValueError("The canonical run has an unexpected start status")
    if (run / "train/epoch-05.json").exists():
        raise ValueError("An epoch-five checkpoint already exists")

    def no_previous_claims():
        for ident in previous_ids:
            if (MAIN / "claims" / ident / "OWNER.json").exists() or (MAIN / "results" / f"{ident}.json").exists():
                raise ValueError(f"Original benchmark already claimed or settled: {ident}")

    no_previous_claims()
    planned = list(jobs(run))
    for row in planned:
        task = MAIN / "tasks" / f"{row['id']}.json"
        definition = read(task) if task.exists() else json.loads(subprocess.check_output(row["argv"], text=True))
        command = row["argv"][row["argv"].index("--") + 1:]
        actual = [arg.replace("{workspace}", str(PROJECT.parent)) for arg in definition["argv"]]
        if definition["priority"] != row["priority"] or actual != command:
            raise ValueError(f"The public queue task differs from the requested evaluation: {row['id']}")

    # The previous definitions stay immutable in the pool. Their project-local
    # start gate prevents duplicate jobs from writing the same output directory.
    if original["status"] == "START":
        write(original_start, {**original, "status": "EPOCH04_CUTOVER"})
    no_previous_claims()
    manifest = dict(status="PASS", checkpoint_step=6184, superseded=previous_ids,
                    tasks=[{key: value for key, value in row.items() if key != "argv"} for row in planned])
    write(gate, manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    result = queue(args.run.resolve()) if args.submit else list(jobs(args.run.resolve()))
    print(json.dumps(result, ensure_ascii=False))
