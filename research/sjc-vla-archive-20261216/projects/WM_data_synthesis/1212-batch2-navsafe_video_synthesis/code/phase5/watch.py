"""Foreground handoff on checkpoint publication and public pool monitoring."""
import argparse
import sys
import time

from common import GROUP, REC, TASK, WORK, write
from queue_jobs import POOL_STATE, benchmark
sys.path.insert(0,str(TASK/"code/phase3"))
from pool_watch_v3 import campaign_view, monitor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--interval",type=int,default=30)
    a = p.parse_args()
    train_ids = [f"{GROUP}-{name}" for name in ("smoke16-r2","train-r3")]
    labels = ["baseline","e1","e2","e3","e4"]
    last = None
    while True:
        ids = train_ids + [f"{GROUP}-navsafe-{label}" for label in labels]
        # Additional attempts count only for the corresponding completed or active evaluation.
        for i,label in enumerate(labels,2):
            alternatives = sorted((POOL_STATE.path/"tasks").glob(f"{ids[i]}-v*.json"))
            if alternatives:
                ids[i] = alternatives[-1].stem
        view = monitor.snapshot(campaign_view(POOL_STATE,ids),GROUP,heartbeat_seconds=180)
        tasks = {r["id"]:r for r in view["tasks"]}
        active = {t["node"] for t in tasks.values() if t.get("node") and t["status"]=="RUNNING"}
        alerts = [r for r in view["alerts"] if r["subject"] in active or r["subject"] in ids]
        state = dict(tasks=list(tasks.values()), alerts=alerts)
        write(REC/"live.json",state)
        current = [(t["id"],t["status"],t.get("node"),t.get("progress",{}).get("completed")) for t in tasks.values()]
        if current != last:
            print(current,flush=True)
            last = current
        if alerts:
            print(alerts,flush=True)
            return 2
        for i,label in enumerate(labels,2):
            if ids[i] not in tasks:
                benchmark(label)
        if len(tasks)==len(ids) and all(task["status"]=="COMPLETE" for task in tasks.values()):
            from report import main as publish

            publish()
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    raise SystemExit(main())
