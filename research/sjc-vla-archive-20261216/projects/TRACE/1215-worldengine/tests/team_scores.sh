#!/bin/bash
set -eu
src=$PWD
root=/mnt/data/WorldEngine
out=$src/work/scores-team-final
mkdir "$out";cd "$out"
unset PYTHONPATH WE_ASSETS WE_CHECKPOINT_ROOT WORLDENGINE_ROOT WE_DEV_OVERLAY
export WE_WORK="$out/cache"
for version in 1 2; do
    "$root/bin/we" evaluate "$version" "$src/tests/raw.json" "$out"
done
python3 -B - "$src" <<'PY'
import json,sys,numpy as np
from pathlib import Path
src=Path(sys.argv[1]);report={}
for version in [1,2]:
    value=json.load(open(f'v{version}.json'))
    reference=json.load(open(src/f'work/eval-only/v{version}.json'))
    baseline=json.load(open(src/f'receipts/parity-v{version}.json'))
    assert value['count']==reference['count']==3
    assert value['adjacent']==reference['adjacent']
    assert abs(value['mean_100']-baseline['score_100'])<1e-7
    assert value['mean_100']>0
    assert [r['token'] for r in value['rows']]==[r['token'] for r in reference['rows']]
    def collect(data):
        return np.array([[r[f] for f in baseline['metrics']] for r in data['rows']],dtype=float)
    actual=collect(value);expected=collect(reference)
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-7,equal_nan=True)
    report[value['version']]=dict(samples=value['count'],columns=len(baseline['metrics']),max_abs_diff=float(np.nanmax(np.abs(actual-expected))),pairs=len(value['adjacent']),score_100=value['mean_100'])
print(report)
(src/'receipts/team-original-scores.json').write_text(json.dumps(report,indent=1))
PY
