"""Match the registered DSW smoke to a held 16-device run, then execute the full recipe."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

p=argparse.ArgumentParser()
for name in ["gate","reference","receipt","grid","out","trainer"]:p.add_argument("--"+name,type=Path,required=True)
p.add_argument("--trial",required=True)
a=p.parse_args()
gate=json.loads((a.gate/"receipt.json").read_text())
if gate["failures"] or len(set(gate["devices"]))!=16 or len(gate["completed"])<16:raise ValueError("Incomplete 16-card smoke")
rows=[json.loads((base/"TUNE-plans.json").read_text()) for base in [a.reference,a.gate/a.trial]]
if set(rows[0])!=set(rows[1]):raise ValueError("Different genuine input scenes")
x,y=[np.array([r[t] for t in sorted(r)]) for r in rows]
dist=np.linalg.norm(x[:,:,:2]-y[:,:,:2],axis=-1)
result=dict(devices=16,scenes=len(x),trial=a.trial,rms_xy_m=float((dist**2).mean()**.5),max_xy_m=float(dist.max()))
if result["rms_xy_m"]>.01 or result["max_xy_m"]>.05:raise ValueError(result)
a.receipt.write_text(json.dumps(result,indent=2)+"\n")
os.execv(sys.executable,[sys.executable,"-u","-B","src/continuous_grid.py","--trainer",str(a.trainer),"--grid",str(a.grid),"--out",str(a.out),"--devices","16"])
