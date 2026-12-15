"""Follow this study's public-pool receipts and alert on relevant failures."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from study_common import TASK,save
from dlc_scope import JOBS

POOL=Path("/mnt/workspace/compute-pool/pools/main")
PREFIX="icml27-driving-1201-"


def safe_read(p):
    for _ in range(8):
        try:return json.loads(p.read_bytes())
        except (OSError,ValueError):
            time.sleep(.12)
    raise RuntimeError(f"Could not read a current public receipt: {p}")


def snap(names):
    result={}
    for name in names:
        task=PREFIX+name
        file=POOL/"results"/(task+".json")
        claim=POOL/"claims"/task
        invalid=POOL/"invalid"/(task+".json")
        if file.is_file():result[name]=safe_read(file).get("status","unknown_result")
        elif invalid.is_file():result[name]="INVALID"
        else:result[name]="CLAIMED" if claim.is_dir() else "QUEUED"
    nodes={}
    for jid in sorted(JOBS):
        for p in (POOL/"nodes").glob(jid+"-*/LIVE.json"):
            j=safe_read(p)
            nodes[jid]={"status":j["status"],"time":j["time"],
                        "tasks":[t["id"] for t in j.get("tasks",[])],"file_age_s":round(time.time()-p.stat().st_mtime,1)}
    return {"utc":datetime.now(timezone.utc).isoformat(),"tasks":result,"nodes":nodes}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--poll",type=int,default=15)
    cli.add_argument("--once",action="store_true")
    cli.add_argument("--acknowledged",action="append",default=[],help="Retain this known failure in the snapshot while monitoring independent stages")
    args=cli.parse_args()
    previous={}
    while True:
        names=[f.stem for f in sorted((TASK/"monitor/pool-submissions").glob("*.json"))]
        v=snap(names)
        save(TASK/"monitor/study-queue.json",v)
        changes={k:s for k,s in v["tasks"].items() if previous.get(k)!=s}
        if changes:
            out={"utc":v["utc"],"changed":changes}
            with (TASK/"monitor/study-transitions.jsonl").open("a") as file:file.write(json.dumps(out)+"\n")
            print(json.dumps(out),flush=True)
        if args.once:break
        if any(s not in ("QUEUED","CLAIMED","COMPLETE") for name,s in v["tasks"].items() if name not in args.acknowledged):raise SystemExit(2)
        if names and all(s=="COMPLETE" for s in v["tasks"].values()):break
        previous=v["tasks"]
        time.sleep(args.poll)
