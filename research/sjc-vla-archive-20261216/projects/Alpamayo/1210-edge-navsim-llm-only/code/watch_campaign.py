"""Run the public foreground monitor with the authorized task and node scope."""

import argparse
import json
from pathlib import Path
import sys
import time


TASK = Path(__file__).resolve().parents[1]
FACILITY = TASK.parents[1] / "compute-pool"
NODE = "dlc1eyurd7t0qa1g-master-0"
STEPS = 1317

sys.path.insert(0, str(FACILITY))
from poollib import monitor
from poollib.common import Pool, read, stamp


def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return None


def evidence():
    stage = optional(TASK / "records/live.json")
    if not stage or stage["status"] not in {"TRAIN", "NAVTEST"}:
        return None, []
    epoch = stage["epoch"]
    if stage["status"] == "TRAIN":
        progress = optional(TASK / "runs/train/progress.json")
        step = progress["step"] if progress else 0
        completed = max(0, min(STEPS, step - (epoch - 1) * STEPS))
        return (f"train-e{epoch:02}", completed, STEPS), []

    forecast = optional(TASK / "runs/navtest" / f"epoch-{epoch:02}" / "progress.json")
    if not forecast:
        return (f"navtest-e{epoch:02}", 0, 3 * 380), []
    if forecast["gpu_processes_per_card"] != 4 or forecast["cpu_score_workers_per_version"] != 16:
        return None, [{"code": "UNEXPECTED_NAVTEST_CONCURRENCY", "subject": NODE, "epoch": epoch}]
    return (f"navtest-e{epoch:02}", sum(forecast["blocks"].values()), 3 * forecast["total_blocks"]), []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", default="edge1210-frozen-vision-joint-a1")
    parser.add_argument("--group", default="edge1210-frozen-vision")
    args = parser.parse_args()
    pool = Pool(FACILITY / "pools/main")
    claim = pool.path / "claims" / args.id
    original_snapshot = monitor.snapshot
    consecutive_idle = 0
    last_state = None
    last_progress = None
    last_advance = time.monotonic()

    def scoped_snapshot(queue, group, heartbeat):
        nonlocal consecutive_idle, last_state, last_progress, last_advance
        key = None
        warnings = []
        owner = optional(claim / "OWNER.json")
        if owner is not None and (claim / "STARTED.json").is_file():
            if owner["node"] != NODE:
                warnings.append({"code": "WRONG_NODE", "subject": args.id})
            else:
                key, warnings = evidence()

        state = original_snapshot(queue, group, heartbeat)
        state["alerts"] = [row for row in state["alerts"] if row["subject"] in {args.id, NODE}] + warnings
        state["nodes"] = [row for row in state["nodes"] if row.get("node") == NODE]
        state["tasks"] = [row for row in state["tasks"] if row["id"] == args.id]
        queue_status = state["tasks"][0]["status"] if state["tasks"] else "MISSING"
        state["all_complete"] = queue_status == "COMPLETE"
        node = state["nodes"][0] if state["nodes"] else {}
        if queue_status == "RUNNING" and key is not None:
            state["alerts"] = [row for row in state["alerts"] if row["code"] != "TASK_PROGRESS_MISSING"]
            if last_progress is None or key[0] != last_progress[0] or key[1] > last_progress[1]:
                last_progress = key
                last_advance = time.monotonic()
            if time.monotonic() - last_advance > 1800:
                state["alerts"].append({"code": "TASK_STALLED", "subject": args.id, "progress": key})
        consecutive_idle = consecutive_idle + 1 if (
            node.get("status") == "READY_IDLE" and queue_status in {"QUEUED", "WAITING_DEPENDENCY"}
        ) else 0
        if consecutive_idle >= 3:
            state["alerts"].append({"code": "TASK_NOT_CLAIMED_WHILE_NODE_IDLE", "subject": args.id})
        if queue_status == "MISSING" and not state["alerts"]:
            state["alerts"].append({"code": "TASK_MISSING", "subject": args.id})

        checkpoint = (queue_status, node.get("status"), key)
        if checkpoint != last_state:
            print(json.dumps({"time": stamp(), "task": args.id, "queue": queue_status,
                              "node": node.get("status"), "progress": key}), flush=True)
            last_state = checkpoint
        return state

    monitor.snapshot = scoped_snapshot
    raise SystemExit(monitor.watch(pool, args.group, poll=60, heartbeat=180))


if __name__ == "__main__":
    main()
