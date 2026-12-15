"""Read official one-minute DLC job GPU utilization and current per-episode progress."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

JOB="dlcapsaa397jh5ti"
REGION="cn-wulanchabu"
ROOT=Path(__file__).resolve().parents[2]/"logs/hug"
QUEUE=Path("/mnt/workspace/compute-pool/pools/main")
GROUP="icml-drive-composition-1202-"
sys.path.insert(0,"/mnt/workspace/dlc-gpu-report")
from gpu_report.client import Client
from gpu_report.collect import fetch_metric


def main():
    label=sys.argv[1]
    run=sys.argv[2]
    start=json.loads((QUEUE/"claims"/(GROUP+label)/"STARTED.json").read_bytes())
    wall=start.get("time") or start.get("started") or start.get("started_at")
    if not isinstance(wall,str):
        raise ValueError(f"Expected timestamp; found {list(start)}")
    since=datetime.fromisoformat(wall).timestamp()
    out=ROOT/run/"utilization"
    (out/"metrics").mkdir(parents=True,exist_ok=True)
    result_file=QUEUE/"results"/(GROUP+label+".json")
    terminal=json.loads(result_file.read_bytes()) if result_file.exists() else None
    now=datetime.fromisoformat(terminal["time"]).timestamp() if terminal else time.time()
    client=Client(REGION)
    job=client.request("pai-dlc","GetJob",job_id=JOB)
    points=fetch_metric(client,dict(job=job,segments=[dict(start=since,end=now)]),out,REGION)
    steady={k:v for k,v in sorted(points.items()) if k-60>=since and k<=now}
    values=list(steady.values())
    result=dict(job=JOB,run=run,start_utc=wall,end_utc=datetime.fromtimestamp(now,timezone.utc).isoformat(),
                status=terminal["status"] if terminal else "RUNNING",coverage_pct=100*60*len(values)/(now-since),
                allocated_gpu_hours=16*(now-since)/3600,
                minutes=len(values),mean_pct=sum(values)/len(values) if values else None,
                latest=list(steady.items())[-10:])
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))

if __name__=="__main__":
    main()
