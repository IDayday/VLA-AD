"""Queue and validate the two extra NAVTEST and NAVHARD seeds on the selected weights."""
import argparse
from pathlib import Path
import sys
import time

from select_checkpoint import PRIMARY, ROOT, SEED, select, selection_path
from submit_benchmarks import EARLY, MARKER, POOL
from poollib.common import atomic, read
from poollib.monitor import snapshot
from poollib.queue import submit, verify_code


HERE = Path(__file__).resolve().parent
CAMPAIGN = "edge1214-drivor-b2-seed-panel"
SEEDS = (20261123, 20261126)
KINDS = {"navtest": 12146, "navhard": 5912}
LEDGER = ROOT / "records/benchmark-seed-panel.json"
SMOKES = {
    "navtest": ROOT / "runs/benchmark-smoke/navtest-20261123/reseed-verified.json",
    "navhard": ROOT / "runs/benchmark-smoke/navhard-20261126/reseed-verified.json",
}


def enqueue(group, selected, kind, seed):
    ident = f"{CAMPAIGN}-{kind}-{group}-e{selected['epoch']:02d}-s{seed}"
    checkpoint = Path(selected["checkpoint"])
    output = ROOT / "runs/benchmarks" / group / kind / f"epoch-{selected['epoch']:02d}" / f"seed-{seed}"
    inputs = Path(selected["navtest_receipt"])
    files = [*sorted((ROOT / "code").glob("*.py")), ROOT / "code/environment.sh", ROOT / "code-fast/data.py",
             HERE / "reseed/assets.py", HERE / "reseed/run.py", HERE / "select_checkpoint.py"]
    if kind == "navtest":
        upstream = ROOT / "eval-pipeline"
        files.extend((upstream / "run.py", upstream / "predict.py"))
    else:
        files.extend((HERE / "navhard_run.py", HERE / "navhard_predict.py", HERE / "navhard_score.py",
                      EARLY / "run.py", EARLY / "index/navhard-cases.json", EARLY / "index/navhard-pairs.json"))
    selected_path = selection_path(group)
    args = ["/bin/bash", str(HERE / "reseed/run.sh"), kind, str(seed), str(selected_path), str(output)]
    dependencies = [selected_path, checkpoint / "accepted.json", inputs, SMOKES[kind]]
    path = POOL.path / "tasks" / f"{ident}.json"
    if not path.is_file():
        submit(POOL, args, 128, 640, 16, ident, CAMPAIGN, priority=4, cwd=str(ROOT),
               labels={"mode": "production"}, required_paths=[MARKER],
               requires_status=[dict(path=str(x), status="PASS") for x in dependencies],
               code_files=[str(x) for x in files], timeout_seconds=14400)
    task = read(path)
    verify_code(POOL, task)
    assert [POOL.resolve(arg) for arg in task["argv"]] == args and task["required_paths"] == [MARKER]
    return dict(task=ident, directory=str(output), seed=seed, kind=kind, epoch=selected["epoch"])


def check():
    ledger = read(LEDGER) if LEDGER.is_file() else dict(status="PASS", seeds=[SEED, *SEEDS], jobs={})
    anchors = {}
    for group in PRIMARY:
        if selected := select(group):
            anchors[group] = selected
            jobs = ledger["jobs"].setdefault(group, {})
            for kind in KINDS:
                for seed in SEEDS:
                    key = f"{kind}-{seed}"
                    if key not in jobs:
                        jobs[key] = enqueue(group, selected, kind, seed)
                        atomic(LEDGER, ledger)
    view = snapshot(POOL, CAMPAIGN, heartbeat_seconds=180)
    active = {row["id"]: row for row in view["tasks"]}
    ids = {row["task"] for rows in ledger["jobs"].values() for row in rows.values()}
    nodes = {active[ident].get("node") for ident in ids & active.keys()}
    alerts = [item for item in view["alerts"] if item["subject"] in ids | nodes
              and item["code"] != "LIFETIME_UTILIZATION_UNHEALTHY"]
    results = {}
    for group, jobs in ledger["jobs"].items():
        results[group] = {}
        for key, row in jobs.items():
            record = active.get(row["task"], {})
            status = record.get("status", "MISSING")
            current = dict(row, status=status, node=record.get("node"))
            results[group][key] = current
            if not record:
                alerts.append(dict(code="MISSING_SEED_TASK", subject=row["task"]))
            if status != "COMPLETE":
                continue
            receipt = Path(row["directory"]) / "reseed-verified.json"
            try:
                result = read(receipt)
                assert (result["status"], result["group"], result["epoch"], result["seed"], result["checkpoint_sha256"],
                        result["selection_seed"], result["coverage"]) == ("PASS", group, row["epoch"], row["seed"],
                        anchors[group]["checkpoint_sha256"], SEED, KINDS[row["kind"]])
            except (OSError, KeyError, AssertionError, ValueError):
                alerts.append(dict(code="INVALID_SEED_RECEIPT", subject=row["task"], path=str(receipt)))
            else:
                current["accepted"] = str(receipt)
    return dict(time=view["time"], results=results, alerts=alerts,
                complete=len(ids) == len(PRIMARY) * len(KINDS) * len(SEEDS)
                and all(row.get("accepted") for rows in results.values() for row in rows.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        update = check()
        atomic(ROOT / "records/benchmark-seed-watch.json", update)
        if args.once or update["complete"] or update["alerts"]:
            print(update, flush=True)
            return 2 if update["alerts"] else 0
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
