# 独立重放与联合训练

沿用[固定基线](../mf-fixed/REPRODUCE.md)的 O、BANK、P、MF 和评分服务。还需[已有高斯检查](../../noisemap20-mf-noise/REPRODUCE.md)的环境。以下从本目录运行，不覆盖既有权重。标准库核验为 `python -IB verify.py`，使用同级固定组。调整评分进程数或分片数量时保留训练批顺序、随机流与模型精度。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
here=$PWD
z="$P/noisemap20-mf-online/code"
a="$P/noisemap20-mf-estimator/code"
e="$here/../mf-expectation/code"
x="$here/code:$e:$here/../mf-fixed/code:$a:$z:$P/noisemap19-intent-v2"
export PYTHONPATH="$x:$MF"
python -Bu code/train_joint.py --out "$O/joint" --workers 7
python -Bu code/joint_eval.py "$O/joint" "$O/held-joint"
python -Bu code/joint_eval.py "$O/joint" "$O/held-reset" --reset
mkdir -p "$O/audit/joint" "$OUT/code"
cp code/full_reference.py "$OUT/code/"
cp "$O/joint/math.json" "$OUT/"
r="$O/replicate"
for seed in 19 37 71; do
    python -Bu "$e/export_means.py" "$r" --seed "$seed" --workers 7
done
export PYTHONPATH="$x:$SCORE_PATH" NAVSIM_DEVKIT_ROOT="$SCORE_VLA" CUDA_VISIBLE_DEVICES=''
for seed in 19 37 71; do
    "$SCORE_PYTHON" -Bu code/audit_joint.py "$O/joint" "$O/audit/joint" --seeds "$seed"
    "$SCORE_PYTHON" -Bu "$z/check_scoring.py" failures "$O/audit/joint/redo-$seed.json" "$O"/joint/"$seed"/b*.npz
    "$SCORE_PYTHON" -Bu "$e/score_again.py" "$r" "$seed"-{iid,stratified,mixture,balanced} --workers 32
done
"$SCORE_PYTHON" -Bu code/joint_metrics.py "$O/joint" "$O/held-joint" "$O/held-reset" "$O/held-fixed" "$OUT" "$O/audit/joint"
"$SCORE_PYTHON" -Bu code/full_reference.py "$O/joint" "$O/recheck/joint" --workers 32
for kind in held-joint held-reset; do
    for f in cal eval; do
        "$SCORE_PYTHON" -Bu code/full_reference.py "$O/$kind" "$O/recheck/$kind" --fold "$f" --workers 32
    done
done
"$SCORE_PYTHON" -Bu code/reference_sum.py "$O/recheck/joint" "$O/recheck/held-joint" "$OUT"
"$SCORE_PYTHON" -Bu code/reset_reference.py "$O/recheck/held-reset" "$OUT"
"$SCORE_PYTHON" -Bu code/conditional_end.py "$r" "$OUT"
"$SCORE_PYTHON" -Bu code/concentration.py "$r" "$OUT"
```

运行 conditional_end 前，需要按[多键复核](../mf-expectation/REPRODUCE.md)产生标准高斯的两折参考数据及其原版回放。该调用可在联合训练完成后进行，和其他 12 套条件高斯分别评分。
