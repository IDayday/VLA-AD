"""Monitor only this campaign and collect completed shard receipts."""
import argparse
from pathlib import Path
from statistics import fmean
import time

from poollib.common import Pool, atomic, read, sha
from poollib.monitor import snapshot

ROOT = Path(__file__).resolve().parent
POOL = Pool(Path("/mnt/workspace/compute-pool/pools/main"))
GROUP = "edge1210-s7-e07-s20261122-bench"


def hugsim_summary(plan):
    rows = {}
    for item in plan["hugsim"]:
        shard = item["shard"]
        accepted = read(ROOT/"records"/f"hugsim-{shard:02}.json")
        config = read(Path(accepted["output"])/"run.json")
        raw = read(Path(accepted["output"])/"summary.json")
        assert sha(item["path"]) == item["sha256"]
        partition = set(Path(item["path"]).read_text().splitlines())
        assert len(partition) == item["count"] and raw["scores"].keys() == partition
        assert not rows.keys() & partition
        assert (config["controller"],config["checkpoint"],config["seed"],config["mode"]) == (
            "corrected_heading_v1",plan["checkpoint"],plan["seed"],"single")
        rows.update(raw["scores"])
    assert len(rows) == 436
    metrics = next(iter(rows.values())).keys()
    scores = {m:fmean(row[m] for row in rows.values()) for m in metrics}
    atomic(ROOT/"records/hugsim-accepted.json",dict(status="PASS",controller="corrected_heading_v1",
           checkpoint=plan["checkpoint"],seed=plan["seed"],coverage=len(rows),scores=scores))
    print("HUGSIM",scores,flush=True)


def watch(ignore):
    old = None
    plan = read(ROOT/"plan.json")
    while True:
        raw = snapshot(POOL,GROUP,heartbeat_seconds=180)
        tasks = [t for t in raw["tasks"] if t["id"] not in ignore]
        relevant = {t["id"] for t in tasks} | {t.get("node") for t in tasks if t["status"]=="RUNNING"}
        alerts = [a for a in raw["alerts"] if a["subject"] in relevant]
        atomic(ROOT/"records/live.json",dict(time=raw["time"],tasks=tasks,alerts=alerts))
        brief = [(t["id"].removeprefix(GROUP+"-"),t["status"],t.get("node")) for t in tasks]
        if old != (brief,alerts):
            print(raw["time"],brief,alerts,flush=True)
            old = brief,alerts
        if not (ROOT/"records/hugsim-accepted.json").exists() and all(
                (ROOT/"records"/f"hugsim-{i:02}.json").exists() for i in range(5)):
            hugsim_summary(plan)
        if alerts:
            return 2
        if len(tasks) == 11 and all(t["status"] == "COMPLETE" for t in tasks):
            return 0
        time.sleep(40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ignore-terminal",action="append",default=[])
    raise SystemExit(watch(set(parser.parse_args().ignore_terminal)))
