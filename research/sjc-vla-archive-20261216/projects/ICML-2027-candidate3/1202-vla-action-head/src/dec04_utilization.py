"""Align platform minute utilization with this job's actual science allocations."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from dec04_node import JOB,NODE,OUT,POOL,ROOT

sys.path.insert(0,"/mnt/workspace/dlc-gpu-report")
sys.path.insert(0,"/mnt/workspace/dlc-job-monitor")
from gpu_report.client import Client
from gpu_report.collect import fetch_metric
from wait_for_jobs import get_job


def dt(value):
    return datetime.fromisoformat(value.replace("Z","+00:00")).timestamp()


def main():
    job=get_job(os.environ["REGION"],JOB,12)
    now=int(time.time()//60)*60-120
    start=dt(job["GmtRunningTime"])
    data={"job":job,"segments":[{"start":start,"end":now}]}
    with TemporaryDirectory(dir=ROOT/"cache",prefix="util-reading-") as out:
        tmp=Path(out);(tmp/"metrics").mkdir()
        metric=fetch_metric(Client(os.environ["REGION"]),data,tmp,os.environ["REGION"])
    launch=dt(json.loads((OUT/"quota-start.json").read_bytes())["observed_utc"])
    pool=POOL/"pools/main"
    gpu=[]
    for spec in (pool/"tasks").glob("c3-1204-*.json"):
        obj=json.loads(spec.read_bytes())
        if not obj["resources"]["gpus"]:
            continue
        begun=pool/"claims"/spec.stem/"STARTED.json"
        if not begun.exists():continue
        started=json.loads(begun.read_bytes())
        owner=json.loads((begun.parent/"OWNER.json").read_bytes())
        if owner["node"]!=NODE:continue
        end=pool/"results"/(spec.stem+".json")
        stopped=dt(json.loads(end.read_bytes())["time"]) if end.exists() else now
        gpu.append((dt(started["time"]),stopped))
    def window(left):
        count=0;total=0.;classes={"gpu_research":[],"no_research_gpu_allocation":[],"transition":[]}
        for t,v in sorted(metric.items()):
            if t-60<left or t>now:continue
            inside=any(a<=t-60 and t<=b for a,b in gpu)
            overlaps=any(a<t and t-60<b for a,b in gpu)
            tag="gpu_research" if inside else "transition" if overlaps else "no_research_gpu_allocation"
            classes[tag].append(v);count+=1;total+=v
        whole_minutes=max(0,int(now//60)-int(-(-left//60)))
        return {"from_utc":datetime.fromtimestamp(left,timezone.utc).isoformat(),"to_utc":datetime.fromtimestamp(now,timezone.utc).isoformat(),
                "observed_minutes":count,"expected_full_minutes":whole_minutes,"mean_percent":total/count if count else None,
                "categories":{k:{"minutes":len(v),"mean_percent":sum(v)/len(v) if v else None} for k,v in classes.items()}}
    result={"status":"PASS","job":JOB,"gpu_count":16,"metric":"JOB_GPU_ACCELERATOR_DUTTY_UTIL",
            "interpretation":"full-minute platform utilization; a science allocation includes simulator/CPU waits, and an unallocated GPU minute may include pool idle-fill",
            "since_node_start":window(start),"since_resumed":window(launch),"last_60_minutes":window(max(start,now-3600)),
            "minute_points":[[t,v] for t,v in sorted(metric.items()) if start<t<=now]}
    path=OUT/"utilization.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(result["since_resumed"],flush=True)


if __name__=="__main__":
    main()
