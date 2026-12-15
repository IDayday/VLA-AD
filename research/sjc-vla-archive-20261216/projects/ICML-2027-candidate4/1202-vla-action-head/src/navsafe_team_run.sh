#!/usr/bin/env bash
set -euo pipefail
task=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
base="$task/runtime/navsafe_senior_ppu"
export C4_NAVSAFE_HOST_PYTHON="${C4_NAVSAFE_HOST_PYTHON:-$(command -v python3)}"
export C4_NAVSAFE_HOST_PATH="${C4_NAVSAFE_HOST_PATH:-$PATH}"
export C4_NAVSAFE_HOST_LD_LIBRARY_PATH="${C4_NAVSAFE_HOST_LD_LIBRARY_PATH:-${LD_LIBRARY_PATH:-}}"
if [[ "${1:-}" != '--private-mounts' ]]; then
  for name in PPU_HOME PPU_PATH PPU_SDK CUDA_HOME CUDA_PATH CUDA_SDK CUDA_TOOLKIT_ROOT CUDNN_HOME TRITON_LIBCUDA_PATH LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH; do
    if [[ -v "$name" ]]; then export "C4_NAVSAFE_ORIGINAL_${name}=${!name}"; fi
  done
  export NAVSAFE_TEAM_PARENT_MOUNT_NS="$(readlink /proc/self/ns/mnt)"
  exec unshare --user --map-root-user --mount --propagation private "$task/src/navsafe_team_run.sh" --private-mounts "$@"
fi
shift
if [[ -z "${NAVSAFE_TEAM_PARENT_MOUNT_NS:-}" || "$(readlink /proc/self/ns/mnt)" == "$NAVSAFE_TEAM_PARENT_MOUNT_NS" ]]; then
  printf '%s\n' 'Private mount modifications require a fresh namespace' >&2
  exit 2
fi
mount --bind /mnt/workspace /mnt/workspace
mount --bind "$base" "$base"
mount -o remount,bind,ro /mnt/workspace
for src in /mnt/zhangt_workspace /mnt/data_and_weight /mnt/yehr_workspace /mnt/data /mnt/LLM_weight /mnt/sjc_workspace; do
  if [[ -d "$src" ]]; then mount --bind "$src" "$src"; mount -o remount,bind,ro "$src"; fi
done
if [[ -n "${NAVSAFE_TEAM_LANE_CACHE:-}" ]]; then
  export NAVSAFE_WORKER_RUNTIME="$base/cache/$NAVSAFE_TEAM_LANE_CACHE"
fi
if [[ "${NAVSAFE_TEAM_FAST_PREFIX:-0}" == 1 && ! -f "$base/env/.candidate4-complete" ]]; then
  stage="$base/fast_py310"
  archive=/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/dlc_deployment
  mkdir -p "$stage"
  mount -t tmpfs -o size=8G tmpfs "$stage"
  tar --no-same-owner --exclude='*/__pycache__/*' --exclude='*/glm/doc/*' -xf "$archive/py310-runtime.tar" -C "$stage"
  tar --no-same-owner -xf "$archive/python-headers.tar" -C "$stage"
  touch "$stage/.candidate4-complete"
  export NAVSAFE_TEAM_PYHOME="$stage"
fi
pyhome="${NAVSAFE_TEAM_PYHOME:-$base/env}"
for pair in libGL.so.1:libGL.so.1.7.0 libGLX.so.0:libGLX.so.0.0.0 libGLdispatch.so.0:libGLdispatch.so.0.0.0; do
  [[ -e "$pyhome/${pair%%:*}" || -L "$pyhome/${pair%%:*}" ]] || ln -s "${pair##*:}" "$pyhome/${pair%%:*}"
done
mkdir -p "$base/env/ppu/CUDA_SDK"
pushd "$base/env/ppu/CUDA_SDK" >/dev/null
for pair in include:../cuda-include lib:../../native/lib lib64:../../native/lib bin:../cuda-bin; do
  [[ -e "${pair%%:*}" || -L "${pair%%:*}" ]] || ln -s "${pair##*:}" "${pair%%:*}"
done
popd >/dev/null
source "$task/src/navsafe_team_env.sh"
if [[ "${1:-}" == '--preflight' ]]; then
  exec "$NAVSAFE_TEAM_PY310" -B -c 'import sys,torch,gsplat,cv2,py123d; print(sys.version,torch.__version__,gsplat.__version__, torch.cuda.get_device_name(0), float(torch.ones(2,device="cuda").sum())); import navsafe.render.ppu_experimental; print("PPU renderer import passed")'
fi
if [[ "${1:-}" == '--matrix' ]]; then
  shift
  exec "$NAVSAFE_TEAM_PY310" -u -B "$task/src/navsafe_team_matrix.py" "$@"
fi
exec "$NAVSAFE_TEAM_PY310" -u -B "$task/src/navsafe_team_run_scene.py" "$@"
