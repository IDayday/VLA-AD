#!/usr/bin/env bash
set -euo pipefail
python -B src/whole_field.py --check
python -B -u src/whole_field.py --smoke --epochs 2 --batch 2 --out runs/whole-field-16gate-v1
python -B - <<'PY'
from pathlib import Path
import json,numpy as np,sys
sys.path.insert(0,'src')
from pack_labels import atomic_json
root=Path('runs/whole-field-16gate-v1')
assert json.loads((root/'PASS.json').read_bytes())['status']=='PASS'
key=Path('ordered12-s1202/reference-84.npz')
with np.load(root/key) as a,np.load(Path('runs/whole-field-dsw')/key) as b:
    assert a.files==b.files
    errors={k:float(np.abs(a[k]-b[k]).max()) for k in a.files}
    assert max(errors.values())<2e-4,errors
atomic_json(root/'DSW-PARITY.json',{'status':'PASS','world':16,'models':16,'actual_training_scenes':2,'maximum_gap':max(errors.values())})
PY
