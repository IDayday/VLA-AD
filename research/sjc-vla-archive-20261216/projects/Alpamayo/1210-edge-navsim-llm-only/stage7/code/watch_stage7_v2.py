"""Watch this campaign using the public pool's task and node snapshots."""
import json
import time

from campaign_stage7_v2 import EPOCHS, GROUP, POOL, RUN, STAGE
from poollib.common import atomic, read
from poollib.monitor import snapshot


def main():
    previous = None
    while True:
        state = snapshot(POOL, GROUP, heartbeat_seconds=180)
        tasks = state["tasks"]
        ids = {t["id"] for t in tasks}
        active_nodes = {t["node"] for t in tasks if t.get("node") and t["status"] == "RUNNING"}
        alerts = [a for a in state["alerts"] if a["subject"] in ids | active_nodes]
        step_file = RUN / "train/progress.json"
        train = read(step_file) if step_file.exists() else {}
        scores = [read(path) for path in sorted((STAGE / "records").glob("navtest-e*.json"))]
        brief = dict(tasks={t["id"].removeprefix(GROUP + "-"):
                             {"status": t["status"], "node": t.get("node")} for t in tasks},
                     train=train, scores=scores, alerts=alerts)
        atomic(STAGE / "records/live.json", dict(time=state["time"], **brief))
        if brief != previous:
            print(json.dumps(dict(time=state["time"], **brief), ensure_ascii=False), flush=True)
            previous = brief
        if alerts:
            return 2
        if len(scores) == EPOCHS and (STAGE / "records/train-complete.json").is_file() and state["all_complete"]:
            return 0
        time.sleep(40)


if __name__ == "__main__":
    raise SystemExit(main())
