"""Poll the six user-specified jobs using the shared DLC waiter's read-only API."""
from pathlib import Path
import json
import os
import sys
import time
import signal
import threading

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parents[2]/"dlc-job-monitor"))
from wait_for_jobs import wait_for_jobs
sys.path.insert(0,str(ROOT/"code"))
from source_data import write

JOBS=json.loads((ROOT/"records/monitored-node-ids.json").read_text())

if __name__=="__main__":
    stop=threading.Event()
    for s in (signal.SIGTERM,signal.SIGINT):signal.signal(s,lambda *_:stop.set())
    prior={}
    write(ROOT/"records/node-watch-owner.json",dict(pid=os.getpid(),job_ids=JOBS,
          facility=str(ROOT.parents[2]/"dlc-job-monitor/wait_for_jobs.py"),poll_seconds=30))
    while not stop.is_set():
        JOBS=json.loads((ROOT/"records/monitored-node-ids.json").read_text())
        code,state=wait_for_jobs(JOBS,os.environ["REGION"],os.environ.get("PAI_WORKSPACE_ID"),
                                 request_timeout=10,check=True,stop=stop)
        write(ROOT/"records/node-watch-latest.json",state)
        for row in state["jobs"]:
            value=(row["status"],row.get("error"))
            if prior.get(row["job_id"])!=value:
                event=dict(time=state["checked_at_utc"],**row)
                print(json.dumps(event),flush=True)
                with (ROOT/"records/node-watch-events.jsonl").open("a") as f:f.write(json.dumps(event)+"\n")
            prior[row["job_id"]]=value
        stop.wait(30)
