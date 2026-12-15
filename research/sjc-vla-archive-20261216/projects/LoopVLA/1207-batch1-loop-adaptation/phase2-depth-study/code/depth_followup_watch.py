"""Wait in the foreground for the two stages, scoped to this public queue group."""
import argparse
import json
import sys
import time

from depth_followup import DATA, GROUPS, IDENT, RUNS, complete
from dispatch import POOL, WORKSPACE, read

sys.path.insert(0, str(WORKSPACE / "compute-pool"))
from poollib.common import Pool, age
from poollib.monitor import snapshot

CAMPAIGN = Pool(POOL, workspace=WORKSPACE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("until", choices=("selected", "resumed", "complete"))
    args = parser.parse_args()
    failures = 0
    while True:
        try:
            control = read(DATA / "status.json") or {}
            state = snapshot(CAMPAIGN, IDENT)
            nodes = {task.get("node") for task in state["tasks"] if task.get("node") and task["status"] == "RUNNING"}
            alerts = [alert for alert in state["alerts"]
                      if alert["subject"].startswith(IDENT + "-") or alert["subject"] in nodes]
            errors = {f"g{group}": row["error"] for stage in ("selected", "resumed")
                      for group, row in control.get(stage, {}).items() if row.get("error")}
            if control.get("error"):
                errors["controller"] = control["error"]
            fixed_finished = (DATA / "completion.json").exists()
            selection = read(DATA / "tune-selection.json")
            if selection:
                errors.update({f"selection-g{group}": row["error"] for group, row in selection["groups"].items()
                               if row.get("error")})
                if age(selection["time_utc"]) > 210 and not (DATA / "selection-completion.json").is_file():
                    errors["selection_heartbeat"] = "TUNE selection controller heartbeat is stale"
            finished = fixed_finished and (selection is None or (DATA / "selection-completion.json").is_file())
            if not fixed_finished and (not control.get("updated_utc") or age(control["updated_utc"]) > 210):
                errors["heartbeat"] = "Follow-up controller heartbeat is stale"
            resumed = {group: read(RUNS / f"g{group}" / "first-step.json") for group in GROUPS}
            done = {"selected": complete(control.get("selected", {})) and (DATA / "training-release.json").is_file(),
                    "resumed": all(row and row.get("status") == "PASS" for row in resumed.values()),
                    "complete": finished}[args.until]
        except (OSError, ValueError, KeyError) as error:
            failures += 1
            if failures == 3:
                print(json.dumps({"event": "ATTENTION_REQUIRED", "error": repr(error)}), flush=True)
                return 2
            time.sleep(60)
            continue
        failures = 0
        if alerts or errors or done:
            healthy = not (alerts or errors)
            print(json.dumps({"event": args.until.upper() if healthy else "ATTENTION_REQUIRED", "utc": state["time"],
                              "alerts": alerts, "errors": errors, "selected": control.get("selected", {}),
                              "first_steps": resumed, "tune_selection_complete": bool(selection and complete(selection["groups"])),
                              "active": [task for task in state["tasks"] if task["status"] != "COMPLETE"]}), flush=True)
            return 0 if healthy else 2
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
