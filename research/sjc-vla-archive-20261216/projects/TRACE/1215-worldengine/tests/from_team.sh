#!/bin/bash
set -eu
src=$PWD
if test -n "${WE_TEST_ROOT:-}"; then root="$WE_TEST_ROOT"; elif test -d /mnt/data/WorldEngine; then root=/mnt/data/WorldEngine; else root=$(python3 -B -c 'import json;print(json.load(open("receipts/staging.json"))["root"])'); fi
out=$PWD/work/team-${1:?}
mkdir -p "$out"
cd "$out"
unset PYTHONPATH WE_ASSETS WE_CHECKPOINT_ROOT WORLDENGINE_ROOT
export WE_WORK="$out/cache"
"$root/bin/we" check
"$root/bin/we" inventory navtest --token ddc1271ea57154bc
"$root/bin/we" drive --scene "$root/data/sim_engine/scenarios/original/navtest/chunks/ddc1271ea57154bc.pkl" --split navtest --out "$out/driving" --planner "$root/examples/constant_speed.py" --steps 12
for v in 1 2; do "$root/bin/we" evaluate "$v" "$out/driving/score-input-v$v.json" "$out/results"; done
python3 -B - "$src" <<'PY'
import sys,json
from pathlib import Path
src=Path(sys.argv[1])
r=json.load(open('driving/complete.json'));assert r['images']==128
a={'images':r['images'],'device':r['device'],'scene':r['scene'],'seed':r['seed'],'versions':{}}
for v in (1,2):
 x=json.load(open(f'results/v{v}.json'));y=json.load(open(src/f'work/navtest-eval/v{v}.json'))
 assert x['count']==y['count'] and x['adjacent']==y['adjacent'] and x['rows']==y['rows']
 a['versions'][str(v)]=dict(count=x['count'],pairs=len(x['adjacent']),matched=True)
Path('accepted.json').write_text(json.dumps(a,indent=1));print(a)
PY
