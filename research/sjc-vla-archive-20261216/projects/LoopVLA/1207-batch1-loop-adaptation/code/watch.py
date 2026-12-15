"""Foreground wait for this experiment, using the public compute-pool monitor."""
import json
from pathlib import Path
import sys
import time

from dispatch import DATA, IDENT, POOL, ROOT, WORKSPACE, publish, read

sys.path.insert(0, str(WORKSPACE / "compute-pool"))
from poollib.common import Pool, age
from poollib.monitor import snapshot

POLL_SECONDS = 60
CAMPAIGN = Pool(POOL, workspace=WORKSPACE)
NODES = {f"{job}-master-0" for job in (ROOT / "configs/nodes.txt").read_text().splitlines()}
CURSOR = DATA / "foreground-watch.json"
REPORT = ROOT.parent / "doc/work-output" / ROOT.name / "report.html"


def verify_completion(task):
    parts = task.split("-")
    stage, group = parts[2:4]
    if stage == "train":
        epoch = int(parts[4][1:])
        run = ROOT / "runs" / group
        summary = read(run / f"end-{epoch:03}.json") or {}
        if summary.get("status") != "PASS" or summary.get("checkpoint_epoch") != epoch:
            return "Training segment did not publish its terminal receipt"
        for half in range(2 * epoch - 3, 2 * epoch + 1):
            receipt = read(run / "published" / f"half-{half:03}.json") or {}
            if receipt.get("status") != "PASS":
                return f"Missing checkpoint at epoch {half / 2:g}"
            if any(not (Path(receipt["checkpoint"]) / name).is_file() for name in receipt["files"]):
                return f"Incomplete checkpoint at epoch {half / 2:g}"
    elif stage in ("tune", "test"):
        half, seed = int(parts[4][1:]), int(parts[5][1:])
        folder = ROOT / "evaluations" / group / f"half-{half:03}" / stage.upper() / f"seed-{seed}"
        receipt = read(folder / "accepted.json") or {}
        expected = 17475 if stage == "tune" else 12146
        if any(receipt.get(v, {}).get("coverage") != expected or receipt[v].get("seed") != seed
               for v in ("v1", "v2")):
            return "Full split is not covered by both scorers"
    return None


def wait():
    previous = read(CURSOR) or {"completed": None}
    seen = previous.get("completed")
    unreadable = 0
    while True:
        try:
            state = snapshot(CAMPAIGN, IDENT)
            control = read(DATA / "status.json") or {}
            tasks = {task["id"]: task for task in state["tasks"]}
            alerts = [
                alert for alert in state["alerts"]
                if alert["subject"] in NODES or alert["subject"].startswith(IDENT + "-")
            ]
            alerts.extend(
                {"code": "CONTROLLER_VALIDATION", "subject": key, "reason": value}
                for key, value in control.get("validation_errors", {}).items()
            )
            alerts.extend(
                {"code": "CONTROLLER_TASK", "subject": f"g{group}", "reason": value["error"]}
                for group, value in control.get("groups", {}).items() if value.get("error")
            )
            complete = (
                len(control.get("groups", {})) == 4
                and all(x.get("complete") for x in control["groups"].values())
                and REPORT.is_file()
            )
            if not complete and (
                not control.get("updated_utc") or age(control["updated_utc"]) > 210
            ):
                alerts.append({"code": "CONTROLLER_HEARTBEAT_STALE", "subject": "dispatch"})
            completed = sorted(key for key, task in tasks.items() if task["status"] == "COMPLETE")
        except (OSError, ValueError, KeyError) as error:
            unreadable += 1
            if unreadable >= 3:
                print(json.dumps({"event": "ATTENTION_REQUIRED", "error": repr(error)}), flush=True)
                return 2
            time.sleep(POLL_SECONDS)
            continue

        unreadable = 0
        if seen is None:
            seen = completed
        new = sorted(set(completed) - set(seen))
        for task in new:
            reason = verify_completion(task)
            if reason:
                alerts.append({"code": "INCOMPLETE_RECEIPT", "subject": task, "reason": reason})
        publish(CURSOR, {"time_utc": state["time"], "completed": completed})
        if alerts or complete:
            event = "ATTENTION_REQUIRED" if alerts else "CAMPAIGN_COMPLETE"
            print(json.dumps({
                "event": event, "time_utc": state["time"], "alerts": alerts,
                "finished": new, "active": {
                    key: {"status": item["status"], "node": item.get("node")}
                    for key, item in tasks.items() if item["status"] != "COMPLETE"
                }, "controller": control,
            }, ensure_ascii=False), flush=True)
            return 2 if alerts else 0
        seen = completed
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(wait())
