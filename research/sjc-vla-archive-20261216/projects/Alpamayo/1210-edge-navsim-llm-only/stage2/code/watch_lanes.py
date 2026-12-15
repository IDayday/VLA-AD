"""Watch both priority lanes through the public pool's foreground monitor."""

import json

from dispatch import COC_COMPLETE, GROUPS, POOL
from poollib import monitor
from poollib.common import Pool, read, stamp


def main():
    native_snapshot = monitor.snapshot
    last = None

    def scoped(pool, group, health_seconds):
        nonlocal last
        state = native_snapshot(pool, None, health_seconds)
        tasks = [row for row in state["tasks"] if row["group"] in GROUPS.values()]
        owned = {t["id"] for t in tasks}
        nodes = {t["node"] for t in tasks if t.get("node")}
        state["tasks"] = tasks
        state["alerts"] = [error for error in state["alerts"] if error["subject"] in (owned | nodes)]
        state["nodes"] = [row for row in state["nodes"] if row.get("node") in nodes]
        terminal = read(COC_COMPLETE)["terminal_epoch"] if COC_COMPLETE.is_file() else 0
        state["all_complete"] = (terminal > 0 and sum(t["group"] == GROUPS["coc"] for t in tasks) == 2 * terminal + 2
                                 and sum(t["group"] == GROUPS["plain"] for t in tasks) == 2 * terminal - 1
                                 and all(t["status"] == "COMPLETE" for t in tasks))
        counts = (sum(t["group"] == GROUPS["coc"] and "navtest" in t["id"] and t["status"] == "COMPLETE" for t in tasks),
                  sum(t["group"] == GROUPS["plain"] and "navtest" in t["id"] and t["status"] == "COMPLETE" for t in tasks))
        active = [(t["id"], t.get("progress"), t.get("node")) for t in tasks if t["status"] == "RUNNING"]
        key = (counts, active)
        if last != key:
            print(json.dumps(dict(time=stamp(), coc_scored=counts[0], plain_scored=counts[1], active=active)), flush=True)
            last = key
        return state

    monitor.snapshot = scoped
    raise SystemExit(monitor.watch(Pool(POOL), poll=60, heartbeat=180))


if __name__ == "__main__":
    main()
