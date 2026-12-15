"""Read cloud utilization only for an authorized node and an explicit scientific task interval."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time

from node import JOBS
sys.path.insert(0,'/mnt/workspace/dlc-gpu-report')
from gpu_report.client import Client
from gpu_report.collect import fetch_metric


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',choices=sorted(JOBS),required=True);p.add_argument('--start',required=True);p.add_argument('--end');p.add_argument('--output',type=Path,required=True);a=p.parse_args();name=os.getenv('REGION','cn-wulanchabu');client=Client(name,timeout=15,retries=1)
    job=client.request('pai-dlc','GetJob',job_id=a.job)
    if job['JobId']!=a.job:raise ValueError('Job mismatch')
    start=datetime.fromisoformat(a.start).timestamp();end=datetime.fromisoformat(a.end).timestamp() if a.end else time.time()-180
    (a.output/'metrics').mkdir(parents=True,exist_ok=True)
    points=fetch_metric(client,dict(job=job,segments=[dict(start=start,end=end)]),a.output,name)
    # Use only full minutes inside the requested interval. The cloud metric is averaged over the job's 16 devices.
    v=[(t,x) for t,x in sorted(points.items()) if t>=start and t+60<=end];expected=max(0,int(end//60)-int(-(-start//60)))
    result=dict(job=a.job,start=datetime.fromtimestamp(start,timezone.utc).isoformat(),end=datetime.fromtimestamp(end,timezone.utc).isoformat(),full_minutes_expected=expected,reported=len(v),mean_percent=sum(x for _,x in v)/len(v) if v else None,minimum_percent=min((x for _,x in v),default=None),maximum_percent=max((x for _,x in v),default=None))
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
