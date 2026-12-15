set -eu
source tests/run_env.sh
token=ddc1271ea57154bc
stage/bin/we convert navtest --tokens "$token" --out work/navtest-scene
stage/bin/we drive --split navtest --scene "work/navtest-scene/$token.pkl" --planner stage/examples/constant_speed.py --steps 12 --out work/navtest-long
for v in 1 2;do stage/bin/we evaluate "$v" work/navtest-long/score-input-v$v.json work/navtest-eval;done
python3 -B tests/verify_images.py work/navtest-long
