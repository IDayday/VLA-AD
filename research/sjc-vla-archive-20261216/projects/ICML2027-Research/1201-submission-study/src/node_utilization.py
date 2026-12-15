"""Read the shared platform metric for the admitted jobs and store receipts in this study."""
import math
import sys
import time
from pathlib import Path
from dlc_scope import JOBS
from study_common import TASK,save

sys.path.insert(0,"/mnt/workspace/compute-pool")
from poollib.lifetime import backend,summarize


def report(jid):
    model,Client,sanitize,fetch=backend()
    client=Client("cn-wulanchabu",timeout=15,retries=1)
    job=sanitize(client.request("pai-dlc","GetJob",job_id=jid))
    now=time.time()
    cutoff=math.floor((now-180)/60)*60
    segments,_=model.timeline(job,model.timestamp(job["GmtCreateTime"]),cutoff)
    if not segments:return
    first=min(v["start"] for v in segments)
    dest=TASK/"monitor/utilization"/jid
    (dest/"metrics").mkdir(parents=True,exist_ok=True)
    points=fetch(client,{"job":job,"segments":[{"start":first,"end":cutoff,"status":"Running","forced_zero":False}]},dest,"cn-wulanchabu")
    s=summarize(job,points,cutoff,now)
    save(dest/"summary.json",s)
    print(jid,{k:s.get(k) for k in ("average_percent","coverage_percent","status","GPU_count")},flush=True)


if __name__=="__main__":
    for jid in sorted(JOBS):
        if (TASK/"monitor"/("admitted-"+jid+".json")).is_file():report(jid)
