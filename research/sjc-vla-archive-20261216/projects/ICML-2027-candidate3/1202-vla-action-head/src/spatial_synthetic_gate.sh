#!/usr/bin/env bash
set -euo pipefail
python -B -u src/spatial_synthetic_train.py --fixture --scale small --credit joint --epochs 2 --batch 8 --extra 6 --out runs/spatial-synthetic-fit-gate
python -B - <<'PY'
import json,numpy as np,sys
from pathlib import Path
sys.path.insert(0,'src')
from pack_labels import atomic_json
a=Path('runs/spatial-synthetic-fit-dsw/synthetic_both-s1202');b=Path('runs/spatial-synthetic-fit-gate')
assert json.loads((b/'PASS.json').read_text())['physical_ranks']==16
errors={}
for population in ['real','synthetic']:
    with np.load(a/(population+'.npz')) as local,np.load(b/'synthetic_both-s1202'/(population+'.npz')) as remote:
        np.testing.assert_array_equal(local['token'],remote['token'])
        error=float(np.abs(local['delta']-remote['delta']).max())
        assert error<.0002,error
        errors[population]=error
atomic_json(b/'DSW-PARITY.json',{'status':'PASS','ranks':16,'paired_readouts':errors,'real_inputs':16,'synthetic_inputs':4})
PY
