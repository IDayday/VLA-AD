#!/usr/bin/env bash
set -euo pipefail
python -B -u src/policy_credit_train.py --smoke --wave 1 --epochs 2 --batch 8 --out runs/policy-credit-gate-v1
python -B - <<'PY'
import json,numpy as np,sys
from pathlib import Path
sys.path.insert(0,'src')
from pack_labels import atomic_json
root=Path('runs/policy-credit-gate-v1')
assert json.loads((root/'wave-1-PASS.json').read_bytes())['status']=='PASS'
name=Path('joint-s1202')/'evaluation.npz'
with np.load(root/name) as x,np.load(Path('runs/policy-credit-dsw')/name) as d:
    assert np.array_equal(x['token'],d['token'])
    err=float(np.max(np.abs(x['delta']-d['delta'])))
    assert err<=2e-4,err
atomic_json(root/'DSW-PARITY.json',{'status':'PASS','world':16,'training_recipe_count':10,'physical_inputs':16,'actual_EC_edges':11,'residual_logit_max_error':err})
PY
