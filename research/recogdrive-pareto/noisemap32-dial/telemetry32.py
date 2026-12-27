"""Raw per-device runtime observations; no experimental-result analysis."""
import argparse
import datetime
import json
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
a = p.parse_args()
while True:
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                               returncode=r.returncode, devices=r.stdout.strip().splitlines()))+"\n")
    time.sleep(30)
