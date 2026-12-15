"""Use the public pool monitor, reporting only this task and its current node."""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parents[2]/"compute-pool"))
from poollib.common import Pool
from poollib.monitor import snapshot
from source_data import read,write

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seconds",type=int,default=600)
    args=parser.parse_args()
    pool=Pool(ROOT.parents[2]/"compute-pool/pools/main")
    start=time.monotonic()
    group="edge1210-s6-smoke16-v1"
    previous=None
    while True:
        state=snapshot(pool,group,180)
        subjects={t["id"] for t in state["tasks"]}
        subjects.update(t["node"] for t in state["tasks"] if "node" in t)
        state["nodes"]=[n for n in state["nodes"] if n.get("node") in subjects]
        state["alerts"]=[a for a in state["alerts"] if a["subject"] in subjects]
        write(ROOT/"records/smoke16-live.json",state)
        view={k:state[k] for k in ("time","tasks","alerts","all_complete")}
        if view!=previous:
            print(json.dumps(view),flush=True)
            previous=view
        if state["alerts"]:
            raise SystemExit(2)
        if state["all_complete"]:
            raise SystemExit(0)
        if time.monotonic()-start>=args.seconds:
            raise SystemExit(3)
        time.sleep(20)
