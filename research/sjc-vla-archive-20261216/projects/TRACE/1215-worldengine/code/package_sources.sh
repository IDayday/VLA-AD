#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
source code/env.sh
git -C "$WE" archive --format=tar --prefix=source/ HEAD | tar -xf - -C stage
git -C ../../ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2 archive --format=tar 359c7f72304bfa8273e754224a213d3751bd2340 navsim LICENSE | tar -xf - -C stage/runtime/navsim2
for n in 1 2; do
 d=stage/runtime/navsim$n
 if [[ $n == 1 ]]; then
  r=../../ReCogDrive/1015-query_fp32_baseline/runtime
  tar -cf - --exclude=__pycache__ --exclude='*.pyc' -C "$r" navsim |tar -xf - -C "$d"
  cp stage/runtime/navsim2/LICENSE "$d/LICENSE"
  cp original/v1.1-metric_cache.py "$d/navsim/planning/metric_caching/metric_cache.py"
  r=$r/nuplan-devkit
 else r=/mnt/yehr_workspace/DrivoR/nuplan-devkit
 fi
 tar -cf - --exclude=__pycache__ --exclude='*.pyc' --exclude=test --exclude=tests -C "$r" nuplan LICENSE.txt |tar -xf - -C "$d"
done
echo "Finished staging source"
