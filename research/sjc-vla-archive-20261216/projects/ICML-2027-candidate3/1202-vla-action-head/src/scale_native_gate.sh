#!/usr/bin/env bash
set -euo pipefail
python -B -u src/scale_native_train.py --fixture --scale full --epochs 2 --batch 8 --out runs/scale-native-gate
python -B - <<'PY'
import sys,numpy as np
from pathlib import Path
sys.path.insert(0,'src')
from pack_labels import atomic_json
p=Path('runs/scale-native-gate');q=Path('runs/scale-native-dsw')
with np.load(p/'v2-s1202/evaluation.npz') as a,np.load(q/'v2-s1202/evaluation.npz') as b:
    np.testing.assert_array_equal(a['token'],b['token']);err=float(np.abs(a['delta']-b['delta']).max())
    if err>.0002:raise ValueError('PPU and DSW predictions disagree')
atomic_json(p/'DSW-PARITY.json',{'status':'PASS','ranks':16,'max_delta_error':err,'offline_train_fixture':32})
PY
