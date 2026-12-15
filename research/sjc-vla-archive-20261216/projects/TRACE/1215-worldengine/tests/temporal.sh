set -eu
source tests/run_env.sh
dst=$PWD/work/drive-long
stage/bin/we drive --split navtrain --scene "work/conversion/$anchor.pkl" --planner stage/examples/constant_speed.py --steps 12 --out "$dst"
for v in 1 2; do stage/bin/we evaluate "$v" "$dst/score-input-v$v.json" "$PWD/work/long-scores" >"logs/long-score-$v.log" 2>&1 || tail -14 "logs/long-score-$v.log"; done
