"""Verify the 32 objective implementations on sixteen devices before the all-TRAIN screen."""
import json
import os
from pathlib import Path
import sys
import numpy as np

root=Path('runs/level-smoke');expected=json.loads(Path('config/level-smoke.json').read_text())['trials'];receipt=json.loads((root/'receipt.json').read_text());assert not receipt['failures'] and set(receipt['completed'])=={i['name'] for i in expected} and len(set(receipt['devices']))==16
ref,run=[json.loads((p/'TUNE-plans.json').read_text()) for p in (Path('runtime/level-head-reference'),root/'levels-s1')];assert set(ref)==set(run);a,b=[np.array([r[t] for t in sorted(ref)]) for r in (ref,run)];delta=np.linalg.norm(a[:,:,:2]-b[:,:,:2],axis=-1);res=dict(devices=16,trials=len(expected),scenes=len(a),max_xy_m=float(delta.max()),rms_xy_m=float(np.sqrt((delta**2).mean())))
Path('records/level-head-16.json').write_text(json.dumps(res,indent=2)+'\n');print(res,flush=True)
if res['rms_xy_m']>.01 or res['max_xy_m']>.05:raise ValueError('Investigate the objective update across DSW and DLC')
os.execv(sys.executable,[sys.executable,'-u','-B','src/continuous_grid.py','--trainer','src/level_train.py','--grid','config/level-screen.json','--out','runs/level-screen','--devices','16'])
