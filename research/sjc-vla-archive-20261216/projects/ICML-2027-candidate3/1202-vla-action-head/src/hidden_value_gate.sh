#!/usr/bin/env bash
set -euo pipefail
python -B -u src/hidden_value_control.py --fixture --epochs 2 --batch 8 --out runs/hidden-value-gate
python -B - <<'PY'
import sys,numpy as np
from pathlib import Path
sys.path.insert(0,'src')
from pack_labels import atomic_json
root=Path('runs/hidden-value-gate')
with np.load('runs/hidden-value-dsw-r2/self-factor-s1202/evaluation.npz') as a,np.load(root/'self-factor-s1202/evaluation.npz') as b:
    np.testing.assert_array_equal(a['token'],b['token']);err=float(np.abs(a['values']-b['values']).max())
    if err>.0002:raise ValueError('Changed four-frame conditional values on target')
atomic_json(root/'DSW-PARITY.json',{'status':'PASS','ranks':16,'max_error':err})
PY
