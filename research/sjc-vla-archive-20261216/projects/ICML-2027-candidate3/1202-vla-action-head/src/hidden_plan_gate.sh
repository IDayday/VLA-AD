#!/usr/bin/env bash
set -euo pipefail
python -B -u src/hidden_plan_train.py --fixture --epochs 2 --batch 8 --wave 1 --out runs/hidden-plan-gate
python -B - <<'PY'
import sys,numpy as np
from pathlib import Path
sys.path.insert(0,'src')
from pack_labels import atomic_json
r=Path('runs/hidden-plan-gate')
with np.load(r/'self_row-s1202/evaluation.npz') as a,np.load('runs/hidden-plan-dsw/self_row-s1202/evaluation.npz') as b:
    np.testing.assert_array_equal(a['token'],b['token'])
    err=float(np.abs(a['probability']-b['probability']).max())
    if err>.0002:raise ValueError('Study output differs between DSW and target')
atomic_json(r/'DSW-PARITY.json',{'status':'PASS','ranks':16,'max_probability_error':err})
PY
