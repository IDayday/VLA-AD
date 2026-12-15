"""Wait quietly for queue submission, resumed updates or continuation completion."""
import argparse
import json
import sys
import time
from datetime import datetime, timezone

from continuation import DATA, END_EPOCH, GROUPS, IDENT, POOL, ROOT, RUNS, read
from dispatch import WORKSPACE

sys.path.insert(0, str(WORKSPACE / "compute-pool"))
from poollib.common import Pool, age
from poollib.monitor import snapshot

CAMPAIGN = Pool(POOL, workspace=WORKSPACE)
NODES = {f"{job}-master-0" for job in (ROOT / "configs/nodes.txt").read_text().splitlines()}
TRAIN = {group: f"{IDENT}-train-g{group}-e{END_EPOCH:03}" for group in GROUPS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("until", choices=("submitted", "resumed", "complete"))
    args = parser.parse_args()
    preflight = read(DATA / "preflight.json")
    due = datetime.fromisoformat(preflight["submit_at_utc"])
    while (seconds := (due - datetime.now(timezone.utc)).total_seconds()) > 0:
        time.sleep(min(60, seconds))
    unreadable = 0
    while True:
        try:
            control = read(DATA / "status.json") or {}
            state = snapshot(CAMPAIGN, IDENT)
            alerts = [record for record in state["alerts"]
                      if record["subject"].startswith(IDENT + "-") or record["subject"] in NODES]
            alerts = [record for record in alerts if not (
                record["code"] == "IDLE_FILL_SERVICE_ERROR"
                and record.get("details", {}).get("reason") == "service_exit"
                and record["details"].get("restart_count", 3) < 3
            )]
            errors = {group: row["error"] for group, row in control.get("groups", {}).items() if row.get("error")}
            if control.get("report_error"):
                errors["report"] = control["report_error"]
            freshness = age(control["updated_utc"]) if control else age(due.isoformat())
            if freshness > 210 and not (DATA / "completion.json").is_file():
                errors["controller"] = "Continuation controller heartbeat is stale"
            tasks = {item["id"]: item for item in state["tasks"]}
            resumed = {group: read(RUNS / f"g{group}" / "first-step.json") for group in GROUPS}
            finished = (DATA / "completion.json").is_file()
            done = {"submitted": set(TRAIN.values()) <= tasks.keys(),
                    "resumed": all(row and row.get("status") == "PASS" for row in resumed.values()),
                    "complete": finished}[args.until]
            unreadable = 0
        except (OSError, ValueError, KeyError) as exc:
            unreadable += 1
            if unreadable == 3:
                print(json.dumps({"event": "ATTENTION_REQUIRED", "error": str(exc)}), flush=True)
                return 2
            time.sleep(60)
            continue
        if alerts or errors or done:
            healthy = not (alerts or errors)
            print(json.dumps({"event": args.until.upper() if healthy else "ATTENTION_REQUIRED",
                              "utc": state["time"], "alerts": alerts, "errors": errors,
                              "training": {group: tasks.get(task) for group, task in TRAIN.items()},
                              "first_steps": resumed}), flush=True)
            return 0 if healthy else 2
        time.sleep(30 if args.until != "complete" else 60)


if __name__ == "__main__":
    raise SystemExit(main())
