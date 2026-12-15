"""Read the platform GPU metric using the public integration, scoped to four B23 jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math
import os
import sys
import time

from wait_for_stage import POOL, ROOT, read, stamp

sys.path.insert(0, "/mnt/workspace/compute-pool")
from poollib.lifetime import backend, summarize

OUT = ROOT / "resources/utilization_observer_v1"
REGION = os.environ.get("REGION", "cn-wulanchabu")


def collect(node_reference, now):
    model, Client, sanitize, fetch = backend()
    hello = read(POOL / "nodes" / node_reference["node"] / "HELLO.json")
    assert hello["shared_id"] == node_reference["shared_id"]
    job_id = hello["instance_id"]
    folder = OUT / job_id
    (folder / "metrics").mkdir(parents=True, exist_ok=True)
    client = Client(REGION, timeout=15, retries=1)
    job = sanitize(client.request("pai-dlc", "GetJob", job_id=job_id))
    assert job["JobId"] == job_id
    as_of = math.floor((now - 180)/60)*60
    finish = model.timestamp(job.get("GmtFinishTime"))
    if finish:
        as_of = min(as_of, finish)
    start = model.timestamp(job.get("GmtCreateTime"))
    segments, _ = model.timeline(job, start, as_of)
    old = read(folder / "STATE.json", {})
    points = {int(k):v for k,v in old.get("points", [])}
    if segments:
        required = min(r["start"] for r in segments)
        if points and old.get("as_of_epoch"):
            required = max(required, old["as_of_epoch"]-900)
        item = dict(job=job, segments=[dict(start=required, end=as_of, status="Running", forced_zero=False)])
        points.update(fetch(client, item, folder, REGION))
    summary = summarize(job, points, as_of, now)
    assert summary.get("GPU_count", 16) == len(hello["devices"]) == 16
    path = folder / "STATE.json"
    temp = path.with_suffix(".tmp")
    value = dict(summary, measured_at=stamp(), node=node_reference["node"], points=sorted(points.items()))
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)
    return dict(job=job_id, as_of=summary.get("as_of"), avg=summary["average_percent"], coverage=summary["coverage_percent"],
                status=summary["status"])


def safe_collect(node, now):
    try:
        return collect(node, now)
    except Exception as e:
        return dict(node=node["node"], status="ERROR", error_code=str(getattr(e, "code", type(e).__name__))[:100])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    ready = read(ROOT / "resources/NODE_PREFLIGHT_V2.json")["rows"]
    reason = {}
    while True:
        t = time.time()
        with ThreadPoolExecutor(2) as pool:
            values = list(pool.map(lambda n: safe_collect(n, t), ready))
        status = {r.get("job",r.get("node")): (r["status"],
                  "below" if r.get("avg") is None or r["avg"] < 75. else "meets" if r["avg"] < 80. else "target") for r in values}
        if a.once or status != reason:
            print(json.dumps(dict(time=stamp(), nodes=values)), flush=True)
        reason = status
        if a.once:
            break
        time.sleep(180)
