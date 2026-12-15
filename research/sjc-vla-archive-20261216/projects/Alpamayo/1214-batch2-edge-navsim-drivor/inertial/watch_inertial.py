"""Monitor the twenty re-scoring tasks and nominate only changed best checkpoints."""

import csv
from pathlib import Path
import sys
import time

from common import COVERAGE, GROUPS, ROOT, SEED, atomic, read
from queue_inertial import CAMPAIGN, POOL, RECORD
from poollib.monitor import snapshot


def inspect():
    ledger = read(RECORD)
    tasks = {row["task"]: (group, row) for group, rows in ledger["tasks"].items() for row in rows}
    targets = set(tasks) | {ledger["setup"]}
    snapshot_data = snapshot(POOL, CAMPAIGN, heartbeat_seconds=180)
    found = {row["id"]: row for row in snapshot_data["tasks"] if row["id"] in targets}
    nodes = {row.get("node") for row in found.values()}
    alerts = [a for a in snapshot_data["alerts"] if a["subject"] in targets | nodes
              and a["code"] != "LIFETIME_UTILIZATION_UNHEALTHY"]
    status = {name: found[name]["status"] if name in found else "MISSING" for name in sorted(targets)}
    alerts.extend(dict(code="MISSING_INERTIAL_TASK", subject=task) for task in targets - found.keys())
    results = {group: [] for group in GROUPS}
    for task, (group, row) in tasks.items():
        if status[task] != "COMPLETE":
            continue
        f = Path(row["directory"]) / "accepted.json"
        try:
            result = read(f)
            assert (result["status"], result["group"], result["epoch"], result["coverage"], result["seed"]) == (
                "PASS", group, row["epoch"], COVERAGE, SEED)
            assert 0 <= result["changed"] <= result["pairs"] < COVERAGE
            results[group].append(dict(result, receipt=str(f)))
        except (OSError, ValueError, KeyError, AssertionError) as error:
            alerts.append(dict(code="INVALID_INERTIAL_RECEIPT", subject=task, error=repr(error)))
    return dict(time=snapshot_data["time"], statuses=status, accepted={group: len(rows) for group, rows in results.items()},
                results=results, alerts=alerts,
                complete=all(value == "COMPLETE" for value in status.values())
                and all(len(rows) == 10 for rows in results.values()))


def publish(results):
    scorecard = ROOT / "records/inertial-navtest-scorecard-20261122.csv"
    scratch = scorecard.with_suffix(".tmp")
    fields = ("model", "epoch", "seed", "base_pdms", "reranked_pdms", "delta_pdms",
              "base_epdms", "reranked_epdms", "delta_epdms", "paired_scenes", "changed_scenes",
              "base_compatibility", "reranked_compatibility", "receipt")
    choices = {}
    with scratch.open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(fields)
        for group, rows in results.items():
            base_selection = read(ROOT / "records" / f"benchmark-selected-{group}.json")
            before = max(rows, key=lambda row: (row["base"]["epdms"], row["base"]["pdms"], -row["epoch"]))
            after = max(rows, key=lambda row: (row["reranked"]["epdms"], row["reranked"]["pdms"], -row["epoch"]))
            assert before["epoch"] == base_selection["epoch"] and base_selection["primary"] == "epdms"
            checkpoint = ROOT / f"runs/formal-{group}/epoch-{after['epoch']:02d}"
            state = read(checkpoint / "accepted.json")
            assert (state["status"], state["group"], state["epoch"], state["state_sha256"]) == (
                "PASS", group, after["epoch"], after["checkpoint_sha256"])
            changes = before["epoch"] != after["epoch"]
            choices[group] = dict(status="PASS", seed=SEED, group=group, epoch=after["epoch"], primary="epdms",
                                  checkpoint=str(checkpoint), checkpoint_sha256=state["state_sha256"], changed=changes,
                                  prior_epoch=before["epoch"], prior_scores=before["base"], reranked=after["reranked"],
                                  navtest_receipt=after["receipt"])
            for row in sorted(rows, key=lambda x: x["epoch"]):
                values = [row[group][metric] for metric in ("pdms", "epdms") for group in ("base", "reranked", "delta")]
                out.writerow([group.upper(), row["epoch"], SEED, *(f"{x:.8f}" for x in values), row["pairs"],
                              row["changed"], row["compatibility"]["base"], row["compatibility"]["reranked"], row["receipt"]])
    scratch.replace(scorecard)
    for group, choice in choices.items():
        atomic(ROOT / "records" / f"inertial-selected-{group}.json", choice)
    atomic(ROOT / "records/inertial-best.json", dict(status="PASS", seed=SEED, groups=choices, scorecard=str(scorecard)))


def main():
    while True:
        status = inspect()
        if status["complete"] and not status["alerts"]:
            publish(status["results"])
        atomic(ROOT / "records/inertial-watch.json",
               {key: value for key, value in status.items() if key != "results"})
        if status["complete"] or status["alerts"]:
            print({key: value for key, value in status.items() if key != "results"}, flush=True)
            return 2 if status["alerts"] else 0
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
