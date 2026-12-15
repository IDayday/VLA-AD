#!/bin/bash
set -eu
src=$PWD
root=${WE_TEST_ROOT:-/mnt/data/WorldEngine}
out=$PWD/work/bwm-team-${1:?}
mkdir "$out"
cd "$out"
unset PYTHONPATH WE_ASSETS WE_CHECKPOINT_ROOT WORLDENGINE_ROOT WE_DEV_OVERLAY
export WE_WORK="$out/cache"
for action in --validate run --publish; do
    if test "$action" = run; then set --; else set -- "$action"; fi
    "$root/bin/we" bwm --tokens e66adfccc5f85491 --attempts 3 --out "$out/scenes" "$@"
done
python3 -B - "$root" <<'PY'
from pathlib import Path
import pickle,sys,json,hashlib
p=Path('scenes/published/variants/all_scenarios.pkl')
sys.path[:0]=[f'{sys.argv[1]}/runtime/{x}' for x in ('deps','geometry','common','navsim2')]
raw=p.read_bytes()
bundle=pickle.loads(raw)
result=dict(count=len(bundle),sha256=hashlib.sha256(raw).hexdigest(),scenes={})
assert len(bundle)>0
for name,scene in bundle.items():
    m=scene['metadata']
    asset=m['digitaltwin_asset_id']
    assert (Path(sys.argv[1])/'data/sim_engine/assets/navtrain/assets'/asset/'background'/(asset+'.ckpt')).is_file()
    result['scenes'][name]=dict(asset=asset,frames=scene['log_length'])
Path('accepted.json').write_text(json.dumps(result,indent=1));print(result)
PY
