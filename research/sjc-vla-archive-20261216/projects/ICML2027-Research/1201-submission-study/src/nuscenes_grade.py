"""Open nuScenes confirmation annotations only after all native candidates have been decoded."""
import os
import subprocess
import sys
from study_common import TASK,load


if __name__=="__main__":
    rows=load(TASK/"inputs/nuscenes/confirmation-visual.json")["cases"]
    root=TASK/"results/nuscenes"
    required={r["token"] for r in rows}
    got={p.stem for p in (root/"confirmation-infer").glob("*.json") if not p.stem.startswith("rank-")}
    if got!=required or len(got)!=24:raise ValueError("Missing or duplicate held-out VLA predictions")
    commands=(("prepare.py","boxes","--split","confirmation"),("geometry.py","--split","confirmation"),
              ("decisions.py","--split","confirmation"),("choices.py",))
    for script,*args in commands:
        subprocess.run([sys.executable,"-B",str(TASK/"src/nuscenes"/script),*args],cwd=TASK,
                       env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"},check=True)
