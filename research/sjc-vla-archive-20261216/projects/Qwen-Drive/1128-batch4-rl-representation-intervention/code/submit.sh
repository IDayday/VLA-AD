#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/.."
task="$PWD"
pool="$(cd ../.. && pwd)/compute-pool/bin/pool"
group=qwen1128-b4-p1
phase="$1"; mode="$2"; suffix="$3"
id="$group-$phase-$mode$suffix"
deps=(--require-status "$task/work/dsw/rank-0.json=accepted")
priority=10
if [[ "$mode" == gate ]]; then priority=8; fi
if [[ "$mode" == added ]]; then deps+=(--require-status "$task/work/node-added.json=accepted"); priority=11; fi
if [[ "$phase" == recheck ]]; then deps+=(--require-status "$task/work/main/acceptance.json=accepted"); fi
if [[ "$mode" == primary && "$phase" == main ]]; then
  deps+=(--require-status "$task/work/gate-dlcecowzv1nijwr0-master-0/acceptance.json=accepted")
fi
receipt="$task/work/$id-submission.json"
src=(prepare infer smoke pipeline score_campaign summarize)
entry=pipeline
if [[ "$suffix" == -v3 || "$suffix" == -v4 ]]; then
  entry=optimized_pipeline
  src+=(infer_stable optimized_pipeline prefill_reuse)
  deps+=(--require-status "$task/work/norm-recovery-dsw.json=accepted")
fi
if [[ "$suffix" == -v4 ]]; then
  entry=shared_claim_pipeline
  src+=(shared_claim_pipeline cpfs_claims)
  deps+=(--require-status "$task/work/cross-node-claims.json=accepted"
         --require-status "$task/work/v3-drained.json=accepted")
fi
code_args=()
for f in "${src[@]}"; do code_args+=(--code "$task/code/$f.py"); done
"$pool" submit --id "$id" --group "$group" --gpus 16 --cpus 144 --mem-gb 260 \
  --priority "$priority" --label mode=production --cwd "$task" \
  --require-path /usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libcudart.so.12.9.37 \
  "${deps[@]}" "${code_args[@]}" \
  --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env OMP_NUM_THREADS=1 \
  --env "QWEN_DRIVE_RUN_CACHE=$task/work/runtime" -- \
  "$task/../1125-qwen_drive_integration/code/run_model.sh" "$task/code/$entry.py" "$mode" "$phase" > "$receipt"
python -B -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["id"])' "$receipt"
