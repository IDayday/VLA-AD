set -eu
source tests/run_env.sh
for i in 1 2; do
 time stage/bin/we batch tests/batch.txt --out work/check-batch --planner stage/examples/constant_speed.py --devices 0 --split navtrain --mode R --native
done
