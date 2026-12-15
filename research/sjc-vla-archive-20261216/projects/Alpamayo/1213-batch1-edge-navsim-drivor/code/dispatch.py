"""Submit single-node work through the shared pool and rank measured training durations."""
import argparse
from pathlib import Path
from statistics import mean, median, stdev
import subprocess

from assets import GROUPS, ROOT, read, write

POOL = ROOT.parent.parent / "compute-pool"
CATALOG = POOL / "pools/main/tasks"
PREFIX = "edge1213-drivor-b1"
SOURCE = ROOT / "code"


def submit(identifier, gpu, cpu, memory, priority, entry, arguments, status=(), after=None):
    task = f"{PREFIX}-{identifier}"
    path = CATALOG/f"{task}.json"
    if path.exists():
        actual = read(path)
        assert actual["id"] == task, path
        return task
    cli = [str(POOL/"bin/pool"), "submit", "--id", task, "--group", PREFIX,
           "--cwd", str(ROOT), "--gpus", str(gpu), "--cpus", str(cpu),
           "--mem-gb", str(memory), "--priority", str(priority), "--label", "mode=production"]
    for requirement in status:
        cli += ["--require-status", f"{requirement}=PASS"]
    if after:
        cli += ["--after", after]
    for path in sorted(SOURCE.glob("*.py")):
        cli += ["--code", str(path)]
    cli += ["--code", str(SOURCE/"environment.sh")]
    if entry == "run_fast.sh":
        cli += ["--code", str(ROOT/"code-fast/data.py")]
    cli += ["--", "/bin/bash", str(SOURCE/entry), *map(str, arguments)]
    result = subprocess.run(cli, text=True, stdout=subprocess.PIPE, check=True)
    print(result.stdout, end="", flush=True)
    return task


def smoke(groups, revision):
    output = {}
    for group in groups:
        receipts = sorted(ROOT.glob(f"runs/dsw-*-{group}/accepted.json"),
                          key=lambda path: path.stat().st_mtime, reverse=True)
        if not receipts:
            raise RuntimeError(f"No DSW receipt for {group}")
        gate = receipts[0]
        state = read(gate)
        assert state["status"] == "PASS" and state["group"] == group and state["rank_count"] == 1
        run = ROOT/f"runs/smoke16-{revision}-{group}"
        output[group] = submit(f"smoke16-{revision}-{group}", 16, 128, 384, 1, "run.sh",
                               ["smoke16", group, run], [gate, ROOT/"records/data-smoke.json"])
    write(ROOT/f"records/smoke16-{revision}-{''.join(groups)}-submission.json", output)


def estimate(revision):
    estimates = []
    for group in GROUPS:
        path = ROOT/f"runs/smoke16-{revision}-{group}/accepted.json"
        measured = read(path)
        assert measured["status"] == "PASS" and measured["rank_count"] == 16
        durations = measured["warm_step_seconds"]
        steps = measured["full_epoch_steps"]
        estimates.append(dict(group=group, node=measured["node"], measured_steps=len(durations),
                              epoch_steps=steps, mean_seconds=mean(durations), median_seconds=median(durations),
                              step_sd=stdev(durations), epoch_hours=mean(durations)*steps/3600,
                              ten_epoch_hours=10*mean(durations)*steps/3600,
                              peak_gib=measured["peak_gib"], scorer_processes=measured["scorer_processes"], source=str(path)))
    rows = sorted(estimates, key=lambda row: -row["ten_epoch_hours"])
    write(ROOT/"records/estimates.json", dict(status="PASS", method="Warm wall time × optimizer updates",
                                             rows=rows, selected=[row["group"] for row in rows[:2]]))
    return rows


def formal(revision, queue_eval, fast_input):
    estimates = estimate(revision)
    output = {}
    runner = "run_fast.sh" if fast_input else "run.sh"
    input_gates = [ROOT/"records/input-parity.json", ROOT/"runs/dsw-fast-g34/accepted.json"] if fast_input else []
    for row in estimates[:2]:
        group = row["group"]
        run = ROOT/f"runs/formal-{group}"
        task = submit(f"formal-{group}", 16, 128, 384, 1, runner,
                      ["train16", group, run], [Path(row["source"]), ROOT/"records/data-formal.json", *input_gates])
        output[group] = dict(training=task, directory=str(run), evaluation=[])
        write(ROOT/"records/formal-submission.json", output)
    if queue_eval:
        for group, receipt in output.items():
            run = Path(receipt["directory"])
            for epoch in range(1, 11):
                checkpoint = run/f"epoch-{epoch:02d}"
                dest = ROOT/f"runs/navtest-{group}/epoch-{epoch:02d}"
                predict = submit(f"navtest-{group}-e{epoch:02d}", 16, 56, 300, 2, "eval.sh",
                                 ["predict", checkpoint, dest], [checkpoint/"accepted.json"])
                scorers = [
                    submit(f"navtest-{group}-e{epoch:02d}-v{version}", 0, 17, 32, 2, "eval.sh",
                           ["score", checkpoint, dest, version], after=predict)
                    for version in (1, 2)
                ]
                receipt["evaluation"].append(dict(epoch=epoch, prediction=predict, scores=scorers))
                write(ROOT/"records/formal-submission.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "estimate", "formal"))
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--revision", default="r2")
    parser.add_argument("--queue-eval", action="store_true")
    parser.add_argument("--fast-input", action="store_true")
    args = parser.parse_args()
    if args.action == "smoke":
        smoke(args.groups, args.revision)
    elif args.action == "estimate":
        print(estimate(args.revision))
    else:
        formal(args.revision, args.queue_eval, args.fast_input)
