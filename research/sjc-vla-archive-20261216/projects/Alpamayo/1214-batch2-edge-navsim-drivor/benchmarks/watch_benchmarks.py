"""Register ready selected weights and watch the cross-benchmark receipts."""

import argparse
from pathlib import Path
import sys
import time

from select_checkpoint import PRIMARY, ROOT, SEED, select
from submit_benchmarks import CAMPAIGN, LEDGER, POOL, SPECS, submit_benchmark
from poollib.common import atomic, read
from poollib.monitor import snapshot


COVERAGE = {"navhard": 5912, "hugsim": 436, "alpasim": 875, "navsafe": 280}


def state():
    ledger = read(LEDGER) if LEDGER.is_file() else dict(status="PASS", seed=SEED, jobs={})
    withdrawal = ROOT / "records/navsafe-withdrawal.json"
    withdrawn = {task for task, proof in read(withdrawal)["tasks"].items() if proof["status"] == "WITHDRAWN"} if withdrawal.is_file() else set()
    selections = {}
    for group in PRIMARY:
        if (selected := select(group)) is None:
            continue
        selections[group] = selected
        for kind in SPECS:
            smoke = ROOT / "runs" / "benchmark-smoke" / f"{kind}-g1" / "accepted.json"
            jobs = ledger["jobs"].setdefault(group, {})
            if kind not in jobs and smoke.is_file() and read(smoke)["status"] == "PASS":
                jobs[kind] = submit_benchmark(group, kind)
                atomic(LEDGER, ledger)
    view = snapshot(POOL, CAMPAIGN, heartbeat_seconds=180)
    schedule = {task["id"]: task for task in view["tasks"]}
    identifiers = {task["task"] for rows in ledger["jobs"].values() for task in rows.values()}
    owned_nodes = {schedule[task].get("node") for task in identifiers & schedule.keys()}
    alerts = [item for item in view["alerts"] if item["subject"] in identifiers | owned_nodes
              and item["subject"] not in withdrawn
              and item["code"] != "LIFETIME_UTILIZATION_UNHEALTHY"]
    results = {}
    for group, rows in ledger["jobs"].items():
        results[group] = {}
        for kind, task in rows.items():
            ident = task["task"]
            if ident in withdrawn:
                results[group][kind] = dict(task=ident, status="WITHDRAWN", receipt=str(withdrawal))
                continue
            current = schedule.get(ident, {})
            results[group][kind] = dict(task=ident, status=current.get("status", "MISSING"),
                                        node=current.get("node"))
            if current.get("status") != "COMPLETE":
                if not current:
                    alerts.append(dict(code="MISSING_BENCHMARK_TASK", subject=ident))
                continue
            path = Path(task["output"]) / "accepted.json"
            try:
                score = read(path)
                choice = selections[group]
                assert (score["status"], score["group"], score["epoch"], score["seed"], score["coverage"],
                        score["checkpoint_sha256"]) == ("PASS", group, choice["epoch"], SEED, COVERAGE[kind],
                                                        choice["checkpoint_sha256"])
                if kind == "navhard":
                    assert score["pairs"] == 225
            except (OSError, AssertionError, KeyError, ValueError):
                alerts.append(dict(code="INVALID_BENCHMARK_RECEIPT", subject=ident, path=str(path)))
            else:
                results[group][kind]["accepted"] = str(path)
    return dict(time=view["time"], selections={g: {"epoch": s["epoch"], "primary": s["primary"],
                                                   "value": s[s["primary"]]} for g, s in selections.items()},
                results=results, alerts=alerts, complete=len(identifiers) == len(PRIMARY) * len(SPECS)
                and all(r.get("accepted") or r["status"] == "WITHDRAWN" for rows in results.values() for r in rows.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        result = state()
        atomic(ROOT / "records/benchmark-watch.json", result)
        if args.once or result["complete"] or result["alerts"]:
            print(result, flush=True)
            return 2 if result["alerts"] else 0
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
