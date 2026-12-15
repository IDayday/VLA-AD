#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/.."
task="$PWD"
pool="$(cd ../.. && pwd)/compute-pool/bin/pool"
phase="$1"
id="qwen1128-b4-p1-$phase-eight-v4"
deps=(--require-status "$task/work/node-eight-admitted.json=accepted"
      --require-status "$task/work/norm-recovery-dsw.json=accepted"
      --require-status "$task/work/cross-node-claims.json=accepted"
      --require-status "$task/work/v3-drained.json=accepted")
if [[ "$phase" == recheck ]]; then deps+=(--require-status "$task/work/main/acceptance.json=accepted"); fi
code_args=()
for f in launch_eight shared_claim_pipeline cpfs_claims optimized_pipeline pipeline infer infer_stable prefill_reuse prepare score_campaign smoke summarize; do
  code_args+=(--code "$task/code/$f.py")
done
"$pool" submit --id "$id" --group qwen1128-b4-p1 --gpus 8 --cpus 72 --mem-gb 130 --priority 12   --label qwen-batch4-eight=admitted --cwd "$task" "${deps[@]}" "${code_args[@]}"   --require-path /usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libcudart.so.12.9.37   --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env OMP_NUM_THREADS=1   --env "QWEN_DRIVE_RUN_CACHE=$task/work/runtime" --   "$task/../1125-qwen_drive_integration/code/run_model.sh" "$task/code/launch_eight.py" "$phase"   > "$task/work/$id-submission.json"
python -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$task/work/$id-submission.json"
