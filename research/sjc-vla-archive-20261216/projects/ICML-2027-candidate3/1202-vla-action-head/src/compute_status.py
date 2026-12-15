"""Archive platform-reported accelerator use for one phase on the bound node."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,'/mnt/workspace/dlc-gpu-report')
from gpu_report.client import Client
from gpu_report.collect import fetch_metric

p=argparse.ArgumentParser();p.add_argument('--start',required=True);p.add_argument('--end');p.add_argument('--out',type=Path,required=True)
a=p.parse_args();start=datetime.fromisoformat(a.start).timestamp();end=datetime.fromisoformat(a.end).timestamp() if a.end else datetime.now(timezone.utc).timestamp()
job='dlcapsaa397jh5ti';region=os.environ['REGION'];c=Client(region);j=c.request('pai-dlc','GetJob',job_id=job)
(a.out/'metrics').mkdir(parents=True,exist_ok=True)
points=fetch_metric(c,{'job':j,'segments':[{'start':start,'end':end}]},a.out,region)
vals=[v for t,v in points.items() if t-60>=start and t<=end]
summary={'metric':'JOB_GPU_ACCELERATOR_DUTTY_UTIL','job':job,'start_utc':datetime.fromtimestamp(start,timezone.utc).isoformat(),
         'end_utc':datetime.fromtimestamp(end,timezone.utc).isoformat(),'complete_minute_samples':len(vals),
         'mean_percent':statistics.mean(vals) if vals else None,'range_percent':[min(vals),max(vals)] if vals else None,
         'requested_cards':j.get('RequestGPU'),'status':j['Status'],'images':[s.get('Image') for s in j.get('JobSpecs',[])]}
(a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
