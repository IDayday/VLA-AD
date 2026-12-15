"""Keep the two explicitly assigned DLC queue observations current for the 48-hour research window."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TASK=Path(__file__).resolve().parents[1]
ROOT=TASK/"monitor"
JOBS=("dlcapsaa397jh5ti","dlcg9k5xnudm0dsu")
DEADLINE=datetime(2026,12,2,15,29,tzinfo=timezone.utc)
sys.path.insert(0,"/mnt/workspace/dlc-job-monitor")
import wait_for_jobs as public


def utc():return datetime.now(timezone.utc)


def load(p):
    try:return json.loads(p.read_text())
    except (FileNotFoundError,ValueError):return {}


def record(latest,rows,source,event):
    for r in rows:
        k=r["job_id"]
        if k not in JOBS:raise ValueError("Unexpected cloud job in this project")
        prev=latest.get(k,{})
        current={f:r.get(f) for f in ("job_id","status","checked_at_utc","error","reason_code")}
        latest[k]=current
        if current["status"]!=prev.get("status") or current["error"]!=prev.get("error"):
            with (ROOT/"queue-transitions.jsonl").open("a") as target:target.write(json.dumps(current)+"\n")
    public.save_json(ROOT/"queue-latest.json",{"jobs":[latest[k] for k in JOBS if k in latest],"watch_event":event,
                     "source":str(source),"deadline_utc":DEADLINE.isoformat(),"updated_utc":utc().isoformat(),
                     "pid":os.getpid(),"public_script":str(Path(public.__file__))})


def external_owner(folder):
    # Only look for this precise project-local wait. No process is stopped or modified.
    suffix=str(folder.resolve()).encode()
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:cmd=p.read_bytes().split(b"\0")
        except (OSError,PermissionError):continue
        if suffix in cmd and any(b"/dlc-job-monitor/wait_for_jobs.py" in x for x in cmd):return True
    return False


def next_dir():
    nums=[int(k.name.split("-")[-1]) for k in ROOT.glob("queue-[0-9]*") if k.is_dir() and k.name.split("-")[-1].isdigit()]
    path=ROOT/f"queue-{max(nums,default=0)+1:02d}";path.mkdir();return path


def follow():
    with (ROOT/"queue-follow.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        latest={r["job_id"]:r for r in load(ROOT/"queue-latest.json").get("jobs",[])}
        existing=sorted((p for p in ROOT.glob("queue-[0-9]*") if p.is_dir()),key=lambda p:int(p.name.split("-")[-1]))
        if existing:
            folder=existing[-1]
            while utc()<DEADLINE:
                terminal=load(folder/"RESULT.json");state=terminal or load(folder/"STATE.json")
                if state:record(latest,state.get("jobs",[]),folder,state.get("event","waiting"))
                if terminal or not external_owner(folder):break
                time.sleep(15)
        public.WAITING=public.WAITING|{"EnvPreparing","SanityChecking"}
        while utc()<DEADLINE:
            pending=[k for k in JOBS if latest.get(k,{}).get("status") in (None,"Creating","Queuing","Bidding","EnvPreparing","SanityChecking")]
            if not pending:
                record(latest,[],ROOT,"queue_tracking_complete");return
            folder=next_dir()
            def callback(data,terminal):
                public.save_json(folder/"STATE.json",data)
                if terminal:public.save_json(folder/"RESULT.json",data)
                record(latest,data["jobs"],folder,data["event"])
            region=os.environ.get("REGION","cn-wulanchabu");workspace=os.environ.get("PAI_WORKSPACE_ID","245760")
            code,result=public.wait_for_jobs(pending,region,workspace,poll=30.,request_timeout=10.,
                                             timeout=max(1.,(DEADLINE-utc()).total_seconds()),record=callback)
            if result["event"] in ("jobs_alert","cancelled","configuration_error") and utc()<DEADLINE:time.sleep(30)
        record(latest,[],ROOT,"research_window_ended")


def launch():
    pidfile=ROOT/"queue-follow.pid"
    if pidfile.exists():
        prior=pidfile.read_text().strip()
        p=Path("/proc")/prior/"cmdline"
        if p.is_file() and str(Path(__file__).resolve()).encode() in p.read_bytes():raise RuntimeError("Project monitor already running")
    with (ROOT/"queue-follow.log").open("a") as log:
        child=subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"follow"],cwd=TASK,
                               stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                               env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
    pidfile.write_text(str(child.pid)+"\n")
    print("queue monitor pid",child.pid,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("command",choices=("launch","follow"))
    a=p.parse_args();launch() if a.command=="launch" else follow()
