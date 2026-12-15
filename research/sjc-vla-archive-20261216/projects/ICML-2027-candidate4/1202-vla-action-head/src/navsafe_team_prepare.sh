#!/usr/bin/env bash
set -euo pipefail
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
base="$task/runtime/navsafe_senior_ppu"
source=/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation
mode="${1:---engine-only}"
[[ "$mode" == '--engine-only' || "$mode" == '--install-runtime' ]] || exit 2
mkdir -p "$base/logs" "$base/env/native" "$base/env/ppu"
if [[ ! -f "$base/engine/.candidate4-source-ready" ]]; then
  export TEAM_NAVSAFE_SOURCE="$source" TEAM_NAVSAFE_LOCAL="$base"
  python3 -B - <<'PY'
import os
from pathlib import Path
import shutil
from uuid import uuid4

source=Path(os.environ['TEAM_NAVSAFE_SOURCE'])
target=Path(os.environ['TEAM_NAVSAFE_LOCAL'])/'engine'
if target.exists():
    raise FileExistsError('Investigate an existing incomplete engine before preparing a fresh one')
stage=target.with_name(f'{target.name}-{uuid4().hex}')
stage.mkdir()
for name in ('NavSafe-infty/navsafe','deps/py123d','deps/site','dlc_deployment/vendor'):
    dest=stage/('vendor' if name.endswith('vendor') else name)
    shutil.copytree(source/name,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'),symlinks=True)
files=('nurec_appearance.py','ppu_real_scene_static_probe.py','ppu_rigid_actor_probe.py','ppu_sky_sampler.py',
       'ppu_ppisp_legacy.py','ppu_actor_gait.py','ppu_recipe_adapter.py','ppu_harmonizer_probe.py',
       'observation_bridge.py','classify_event_outcome.py','runtime_code/hg_runtime_native_v2.py','NavSafe-infty/pyproject.toml',
       'NuRec/nurec/models/background_sampling_test.py')
for name in files:
    dest=stage/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source/name,dest)
fix={
    'NavSafe-infty/navsafe/render/ppu_experimental.py':(
       "ROOT=Path('/mnt/workspace/project/1127-navsafe-repair-evaluation')","ROOT=Path(os.environ['NAVSAFE_TEAM_ENGINE'])"),
    'NavSafe-infty/navsafe/engine/registry.py':(
       'navsafe.policy.sensor.representation_repair','navsafe_team_policy'),
}
for name,(anchor,replacement) in fix.items():
    p=stage/name;s=p.read_text()
    if s.count(anchor)!=1:
        raise ValueError('Unrecognized historical runtime source')
    p.write_text(s.replace(anchor,replacement))
(stage/'models').symlink_to(source/'models',target_is_directory=True)
(stage/'.candidate4-source-ready').touch()
stage.rename(target)
PY
fi
extract() {
  local file="$1" dst="$2"
  [[ -f "$dst/.candidate4-$file-complete" ]] && return
  tar --no-same-owner -xf "$source/dlc_deployment/$file.tar" -C "$dst" >>"$base/logs/extract-$file.log" 2>&1
  touch "$dst/.candidate4-$file-complete"
}
if [[ "$mode" == '--install-runtime' ]]; then
  extract py310-runtime "$base/env" &
  py_pid=$!
fi
extract native-runtime "$base/env/native" &
native_pid=$!
( extract ppu-runtime "$base/env/ppu"; extract ppu-headers "$base/env/ppu"; extract ppu-compilers "$base/env/ppu" ) &
ppu_pid=$!
wait "$native_pid"
wait "$ppu_pid"
if [[ "$mode" == '--install-runtime' ]]; then
  wait "$py_pid"
  extract python-headers "$base/env"
  touch "$base/env/.candidate4-complete"
fi
if [[ ! -e "$base/catalog280.json" && ! -e "$base/source-provenance.json" ]]; then
  python3 -B "$task/src/navsafe_team_manifest.py"
fi
