set -eu
source code/env.sh
python3 -B tests/make_sample.py
for v in 1 2; do
 for kind in raw cached; do
  python3 -B -u stage/evaluation/score.py $v tests/$kind.json work/eval-$kind >logs/v$v-$kind.log 2>&1 || tail -13 logs/v$v-$kind.log
 done
done
