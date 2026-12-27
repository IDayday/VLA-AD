"""Raw per-device runtime observations; no experimental-result analysis."""
import argparse
import datetime
import json
import subprocess
import time
from pathlib import Path
from runtime32 import settings
from queue32 import read_progress

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--interval",type=float,default=5.)
a = p.parse_args()
while True:
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    root = Path(a.out).parent/"seed901931"
    runtime = {}
    for arm in read_progress(root/"queue.json").get("arms",[]):
        folder = root/"training"/arm
        status = read_progress(folder/"runtime.json")
        runtime[arm] = dict(profile=status.get("profile",{}).get("version"),
                           start_step=status.get("start_step"),
                           step=read_progress(folder/"progress.json").get("step"))
    with open(a.out, "a") as f:
        f.write(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                               monotonic=time.monotonic(),selected_profile=settings()["version"],runtime=runtime,
                               returncode=r.returncode, devices=r.stdout.strip().splitlines()))+"\n")
    time.sleep(a.interval)
