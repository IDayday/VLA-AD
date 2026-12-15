import json
import os
from pathlib import Path
import sys
import numpy as np
root=Path("runtime/fused_direct_smoke16")
r=json.loads((root/"receipt.json").read_text()); assert not r["failures"] and len(set(r["devices"]))==16 and len(r["completed"])==16
name=json.loads(Path("config/fused-direct-smoke.json").read_text())["trials"][0]["name"]
rows=[json.loads((p/name/"TUNE-plans.json").read_text()) for p in [root,Path("runtime/fused_direct_grid_gate")]]
assert set(rows[0])==set(rows[1])
a,b=[np.array([rw[k] for k in sorted(rw)]) for rw in rows]
error=np.linalg.norm(a[:,:,:2]-b[:,:,:2],axis=-1)
assert error.max()<.05 and np.mean(error**2)**.5<.01
Path("records/fused-direct-16-gate.json").write_text(json.dumps(dict(devices=16,scenes=len(a),max_xy_error_m=float(error.max()),rms_xy_error_m=float(np.mean(error**2)**.5)),indent=2)+"\n")
os.execv(sys.executable,[sys.executable,"-u","-B","src/fused_direct_grid.py","--grid","config/fused-direct-grid16.json","--out","runs/fused-direct","--devices","16"])
