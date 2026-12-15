#!/usr/bin/env bash
set -euo pipefail
python -B -u src/side_training.py --fixture --epochs 2 --batch 8 --out runs/side-camera-gate-v1
python -B - <<'PY'
import numpy as np,sys
from pathlib import Path
sys.path.insert(0,'src')
from pack_labels import atomic_json
path=Path('runs/side-camera-gate-v1')
with np.load('runs/side-camera-dsw-r2/swapped-s1202/evaluation.npz') as a,np.load(path/'swapped-s1202/evaluation.npz') as b:
    np.testing.assert_array_equal(a['token'],b['token']);err=float(np.abs(a['delta']-b['delta']).max())
    if err>.0002:raise ValueError('DSW-matched camera prediction changed')
atomic_json(path/'DSW-PARITY.json',{'status':'PASS','physical_ranks':16,'maximum_error':err})
PY
