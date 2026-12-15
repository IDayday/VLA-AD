"""Refresh the single scientific delivery when a pending panel produces its requested analysis."""
import subprocess
import sys
import time
from pathlib import Path
from delivery import COMMON, LOGS, OUT, PANELS, read


def available():
    return {run for run,(_,_,extras) in PANELS.items()
            if all((LOGS/run/name).is_file() for name in ("acceptance.json","executed-motion-cases.jsonl",*COMMON,*extras))}


if __name__=="__main__":
    driver=Path(__file__).with_name("delivery.py")
    while True:
        ready=available()
        index=OUT/"closed-loop-evidence.json"
        published={run for run,p in read(index)["panels"].items() if p["scientific_status"]=="verified"} if index.is_file() else set()
        if published!=ready:
            subprocess.run([sys.executable,"-B",driver],check=True)
        if len(ready)==len(PANELS):
            subprocess.run([sys.executable,"-B",driver,"--require-complete"],check=True)
            break
        time.sleep(30)
