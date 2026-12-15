"""Print only family-level artifact coverage for this project."""
from pathlib import Path
import json
from datetime import datetime,timezone,timedelta
r=Path(__file__).resolve().parents[1]
print(datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S CST"))
for kind in ("projection","v2","edge","public_recog","calibration"):
    d=r/"results"/kind
    if not d.is_dir():continue
    for run in sorted(d.iterdir()):
        if not run.is_dir() or any(x in run.name for x in ("smoke","dsw","cache")):continue
        p=run/"acceptance.json"
        if p.exists():
            j=json.loads(p.read_bytes());print(kind,run.name,j.get("status"),j.get("scenes",j.get("n","")))
        elif (run/"raw").is_dir():print(kind,run.name,"raw shards",len(list((run/"raw").glob("*.gz"))))
for name in ["h81-a1","projection81-a1","clock81-a1"]:
    p=r/"logs/hug"/name
    if p.exists():
        print("HUG",name,sum(1 for _ in (p/"episodes").glob("*/*/*/*/accepted.json")),"accepted episodes")
