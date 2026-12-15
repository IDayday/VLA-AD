"""Track real on-policy HUGSIM frames against archived native episode lengths."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import statistics
import time

ROOT=Path(__file__).resolve().parents[2]/"logs/hug"
BASE=Path("/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/hugsim-full")

def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None

def archive():
    rows=defaultdict(list)
    for f in BASE.glob("part-*/rank-??/*/eval/acceptance.json"):
        for row in read(f)["evidence"]:
            c=row["case"]
            rows[c["scenario_id"],c["seed"]].append(row["evidence"]["decisions"])
    return {k:statistics.mean(v) for k,v in rows.items()}

def progress(run,historical):
    root=ROOT/run
    cases=read(root/"protocol.json")["cases"]
    completed=started=frames=0
    remaining=0.
    for row in cases:
        path=root/"episodes"/row["scenario_id"]/str(row["seed"])/row["arm"]
        previous=historical.get((row["scenario_id"],row["seed"]))
        if previous is None:
            previous=statistics.median(frames for (scene,_),frames in historical.items() if scene==row["scenario_id"])
        accepted=read(path/"accepted.json")
        if accepted:
            completed+=1
            frames+=accepted["frames"]
        else:
            current=0
            for live in path.glob("attempt-*/LIVE.json"):
                v=read(live)
                if v:
                    current=max(current,v["frames"])
            frames+=current
            started+=int(path.is_dir())
            remaining+=max(previous-current,0.)
    now=time.time()
    log=root/"progress.jsonl"
    previous=[]
    if log.exists():
        previous=[json.loads(line) for line in log.read_text().splitlines() if line]
    recent=[row for row in previous if now-900<=row["time"]<=now-180 and row["frames"]>0]
    fps=None
    if recent and recent[0]["frames"]<frames:
        fps=(frames-recent[0]["frames"])/(now-recent[0]["time"])
    row=dict(run=run,time=now,utc=datetime.now(timezone.utc).isoformat(),accepted=completed,
             assigned=len(cases),started_pending=started,frames=frames,estimated_frames_left=remaining,
             measured_fps=fps,estimated_remaining_minutes=remaining/fps/60 if fps else None)
    with log.open("a") as stream:
        stream.write(json.dumps(row,separators=(",",":"))+"\n")
    print(json.dumps(row),flush=True)
    return completed==len(cases)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+")
    p.add_argument("--every",type=int)
    args=p.parse_args()
    h=archive()
    while True:
        states=[progress(run,h) for run in args.runs]
        if all(states) or not args.every:
            break
        time.sleep(args.every)
