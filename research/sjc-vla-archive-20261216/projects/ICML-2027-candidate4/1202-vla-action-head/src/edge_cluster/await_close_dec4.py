"""Dispatch the already registered closing science as soon as the quota monitor signals."""
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

TASK=Path(__file__).resolve().parents[2]
sample=TASK/"records/quota-45-samples.jsonl"
receipt=TASK/"records/edge-cluster/wind-down-submissions-dec4.json"

if __name__=="__main__":
    while not receipt.exists():
        latest=json.loads(sample.read_text().splitlines()[-1])
        if latest["event"]=="wind_down" and latest["remaining"]<=45:
            subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("wind_down_dec4.py"))],cwd=TASK,check=True)
            break
        sleep(5)
