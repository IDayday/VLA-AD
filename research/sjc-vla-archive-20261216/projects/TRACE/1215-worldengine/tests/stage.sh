set -eu
export WE_WORK=$PWD/work/stage
for v in 1 2; do stage/bin/we evaluate "$v" tests/raw.json work/eval-only >logs/clean-v$v.log 2>&1 || tail -12 logs/clean-v$v.log; done
