#!/bin/bash
# Wait for validation to finish before reading each checkpoint.
set -euo pipefail
umask 077
export PYTHONPATH="$R/code:$G:$PYTHONPATH"
mkdir -p "$P1/curves"
exec 4>"$FEATURE_LOCAL/curves.lock"
flock -n 4
epochs=(1 5 20 50 100 150 200)
while true;do
  count=0
  for epoch in "${epochs[@]}"; do
    dest=$P1/curves/$epoch
    specs=()
    paths=()
    for run in "$@";do
      arm=${run%-*}
      if [[ "$epoch" == 1 && ( "$run" == B-19 || "$run" == D0-19 ) && -f "$P1/epoch1/$arm/report.json" ]];then continue;fi
      [[ ! -f $dest/$run/report.json ]] || continue
      count=$((count+1))
      folder=$P1/formal/$run
      ck=$folder/epoch$epoch.ckpt
      if [[ -s "$ck" ]] && grep -q "\"epoch\": $epoch,.*\"phase\": \"epoch\"" "$folder/progress.jsonl";then
        specs+=("$run:$arm:$ck")
        paths+=("$dest/$run")
      fi
    done
    if ((${#paths[@]}));then
      echo "$(date -u) Generating epoch $epoch" "${specs[@]}"
      bash "$R/code/curve.sh" "$dest" "${specs[@]}" --limit 64
      echo "$(date -u) Scoring epoch $epoch"
      WORKERS=20 python -Bu "$R/code/score_curve.py" "${paths[@]}"
    fi
  done
  ((count>0)) || break
  sleep 35
done
