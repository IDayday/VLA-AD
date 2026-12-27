"""A fixed-duration raw utilization observation during the formal training run."""
import argparse
import datetime
import json
from pathlib import Path
import statistics
import subprocess
import time

p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,required=True)
p.add_argument("--seconds",type=float,default=90.)
p.add_argument("--interval",type=float,default=.2)
a=p.parse_args()
start=time.monotonic()
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
devices={i:[] for i in range(16)}
errors=[]
with a.out.with_suffix(".jsonl").open("w") as sink:
    tick=start
    while time.monotonic()-start<a.seconds:
        r=subprocess.run(["nvidia-smi","--query-gpu=index,utilization.gpu,memory.used",
                          "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=10)
        row=dict(elapsed=time.monotonic()-start,returncode=r.returncode,raw=r.stdout.strip().splitlines())
        sink.write(json.dumps(row)+"\n")
        for line in row["raw"]:
            try:
                index,util,memory=map(float,line.split(","))
                devices[int(index)].append((util,memory))
            except (ValueError,KeyError):
                errors.append(dict(elapsed=row["elapsed"],error="unparsed device row"))
        if r.returncode:
            errors.append(dict(elapsed=row["elapsed"],error="device query failed",returncode=r.returncode))
        tick+=a.interval
        time.sleep(max(0,tick-time.monotonic()))
summary=dict(start_utc=stamp,duration_seconds=time.monotonic()-start,requested_interval=a.interval,
             scope="fixed window during formal training, including waits and saves",
             training_devices=list(range(12)),evaluation_devices=list(range(12,16)),errors=errors,
             devices={str(i):dict(samples=len(rows),mean_utilization=statistics.mean(x[0] for x in rows),
                                   mean_memory_mib=statistics.mean(x[1] for x in rows))
                      for i,rows in devices.items() if rows})
a.out.with_suffix(".json").write_text(json.dumps(summary,indent=2)+"\n")
