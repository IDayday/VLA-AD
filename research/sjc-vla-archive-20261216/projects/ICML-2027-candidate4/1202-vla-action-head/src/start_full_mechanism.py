"""Gate the full raw-VLM trial grid on a real sixteen-device end-to-end update."""
import json
import os
from pathlib import Path
import sys
import numpy as np

root=Path('runs/raw-mechanism-smoke')
packet=json.loads((root/'receipt.json').read_text())
if len(packet['completed'])!=16 or packet['failures'] or len(set(packet['devices']))!=16:
    raise ValueError('Incomplete raw feature or optimization lanes')
trials=json.loads(Path('config/raw-mechanism-smoke.json').read_text())['trials']
exposures={}
for trial in trials:
    outcome=json.loads((root/trial['name']/'complete.json').read_text())
    exposures.setdefault(trial['seed'],set()).add(outcome['first_exposure_sha256'])
if any(len(s)!=1 for s in exposures.values()):raise ValueError('Different label exposures under the same seed')
ref=Path('runtime/continuous-raw-gpu-reference');run=root/'reliable-s1'
a,b=(json.loads((p/'TUNE-plans.json').read_text()) for p in (ref,run));tokens=sorted(a)
if set(a)!=set(b):raise ValueError('Cross-device token mismatch')
pa,pb=(np.array([d[t] for t in tokens]) for d in (a,b));err=np.linalg.norm(pa[...,:2]-pb[...,:2],axis=-1)
check=dict(devices=16,scenes=len(tokens),max_xy_m=float(err.max()),rms_xy_m=float(np.sqrt((err**2).mean())),identical_exposures=True)
Path('records/raw-mechanism-16.json').write_text(json.dumps(check,indent=2)+'\n');print(check,flush=True)
if check['rms_xy_m']>.01 or check['max_xy_m']>.05:raise ValueError('Investigate cross-hardware optimization drift')
os.execv(sys.executable,[sys.executable,'-B','-u','src/continuous_grid.py','--grid','config/raw-mechanism-grid.json','--out','runs/raw-mechanism-v1','--devices','16'])
