#!/usr/bin/env bash
set -euo pipefail
task=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$task"
dsw=$(realpath -e "$1")/ACCEPTANCE.json
puffer_dependency=${2:-trace-b1p1-privileged875-score}
pool=/mnt/workspace/compute-pool/bin/pool
group=trace-b1p3-edge-navsafe
cwd='{workspace}/TRACE/1210-batch1-pufferdrive_teacher'
out=output/navsafe-edge
model=alpamayo2_edge
weights=/mnt/LLM_weight/nvidia/Alpamayo2-Edge/config.json
puffer="$task/output/privileged875/scored/ACCEPTANCE.json"

python3 -B - "$dsw" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
assert result['status'] == 'SCORED' and result['model'] == 'alpamayo2_edge'
assert result['overall']['scored'] == 2 and set(result['by_recipe']) == {'edited', 'unedited'}
assert result['edge_inference']['queries'] >= 4
PY
mapfile -t gate_tokens < <(python3 -B -c 'import json; from pathlib import Path; a=json.loads(Path("output/navsafe/ops/dlc-native-smoke16-submit.json").read_text())["argv"]; print("\n".join(a[i+1] for i,v in enumerate(a) if v=="--token"))')
[[ ${#gate_tokens[@]} -eq 16 ]]
gate_args=()
for token in "${gate_tokens[@]}"; do
    gate_args+=(--token "$token")
done

gpu_args=(--group "$group" --priority 1 --cwd "$cwd" --gpus 16 --cpus 128 --mem-gb 768
          --require-path "$weights" --require-path /mnt/data/NavSafe/full_test/0057ce5b81c35a81/manifest.json
          --require-path /mnt/data/alpasim/0.197.0-ppu22/bin/nurec-ppu
          --code "$cwd/code/navsafe_eval.py" --code "$cwd/code/navsafe_edge_policy.py"
          --code "$cwd/code/navsafe_edge_worker.py" --code "$cwd/code/trace_nurec_rpc.py"
          --code "$cwd/vendor/NavSafe-infty/navsafe/evaluation/evaluator.py"
          --code "$cwd/vendor/NavSafe-infty/navsafe/policy/factory.py"
          --code "$cwd/vendor/NavSafe-infty/navsafe/render/nurec_grpc.py")
score_args=(--group "$group" --priority 1 --cwd "$cwd" --gpus 0 --cpus 8 --mem-gb 48
            --code "$cwd/code/navsafe_score.sh" --code "$cwd/code/navsafe_score.py")

"$pool" submit --id "$group-gate" "${gpu_args[@]}" --after "$puffer_dependency" \
    --require-status "$puffer=SCORED" --require-status "$dsw=SCORED" \
    -- '{python}' code/navsafe_eval.py "$out/dlc-gate16" --port-base 31500 --model "$model" \
    "${gate_args[@]}" > "$out/ops/gate-submit.json"
"$pool" submit --id "$group-gate-score" "${score_args[@]}" --after "$group-gate" \
    -- /bin/bash code/navsafe_score.sh "$out/dlc-gate16" > "$out/ops/gate-score-submit.json"
"$pool" submit --id "$group-full" "${gpu_args[@]}" --after "$group-gate-score" \
    --require-status "$task/$out/dlc-gate16/ACCEPTANCE.json=SCORED" \
    -- '{python}' code/navsafe_eval.py "$out/dlc-full280" --port-base 31600 --model "$model" \
    > "$out/ops/full-submit.json"
"$pool" submit --id "$group-score" "${score_args[@]}" --after "$group-full" \
    --code "$cwd/code/report.py" \
    -- /bin/bash -c 'set -e; bash code/navsafe_score.sh "$1" --full; exec python3 -B code/report.py' \
    score "$out/dlc-full280" > "$out/ops/score-submit.json"
