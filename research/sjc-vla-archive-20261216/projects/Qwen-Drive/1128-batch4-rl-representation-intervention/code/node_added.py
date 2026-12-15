"""Admit the additional cloud job after public readiness checks."""
from datetime import datetime, timezone
import json
import subprocess
import sys
import time

from prepare import PROJECT, WORK, read, write

JOB="dlc1w5979ncgqbmd"
workspace=PROJECT.parent
pool=workspace/"compute-pool/bin/pool"
state=workspace/"compute-pool/pools/main"
waiter=workspace/"dlc-job-monitor/wait_for_jobs.py"


def main():
    monitored=WORK/"node-wait"/"RESULT.json"
    deadline=time.monotonic()+72*3600
    while not monitored.exists() and time.monotonic()<deadline:
        time.sleep(15)
    report=read(monitored)
    assert report["event"]=="jobs_started",report
    while time.monotonic()<deadline:
        nodes=list((state/"nodes").glob(f"{JOB}-master-*"))
        if len(nodes)==1:
            path=nodes[0]
            try:
                hello=read(path/"HELLO.json")
                live=read(path/"LIVE.json")
            except (OSError, json.JSONDecodeError):
                time.sleep(10)
                continue
            last=datetime.fromisoformat(live["time"])
            if (datetime.now(timezone.utc)-last).total_seconds()<150:
                assert hello["instance_id"]==JOB and live["instance_id"]==JOB
                assert hello["session"]==live["session"] and len(hello["devices"])==16
                assert hello["cpu_count"]>=145 and hello["memory_gb"]>=261
                assert hello["labels"]["mode"]=="production"
                cloud=subprocess.run([sys.executable,"-B",str(waiter),JOB,"--check",
                                       "--run-dir",str(WORK/f"node-ready-{time.time_ns()}")],
                                      check=True,capture_output=True,text=True)
                if json.loads(cloud.stdout)["jobs"][0]["status"]=="Running":
                    break
        time.sleep(15)
    else:
        raise TimeoutError(JOB)
    binding=state/"bindings"/f"{path.name}.json"
    if not binding.exists():
        subprocess.run([str(pool),"bind","--job-id",JOB,"--node",path.name],check=True)
    record=read(binding)
    assert record["instance_id"]==JOB and record["fingerprint"]==hello["fingerprint"] and record["status"]=="BOUND"
    write(WORK/"node-added.json",{"status":"accepted","job_id":JOB,"node":path.name})
    print("Bound",JOB,flush=True)


if __name__=="__main__":
    main()
