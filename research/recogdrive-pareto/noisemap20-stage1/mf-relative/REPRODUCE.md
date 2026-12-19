# 复跑组相对更新

先执行[固定基线的说明](../mf-fixed/REPRODUCE.md)。保留相同解释器、私有环境变量、训练分折、观测和固定基线产物。以下在本目录中另开输出。标准库核对用 `python -IB verify.py`，含同级固定基线的读数。

```bash
set -euo pipefail
umask 077
here=$PWD
z="$P/noisemap20-mf-online/code"
a="$P/noisemap20-mf-estimator/code"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$z:$P/noisemap19-intent-v2:$MF"
python -Bu code/relative.py
python -Bu code/train_relative.py --out "$O/relative" --workers 7
python -Bu "$a/infer_one.py" "$O/relative" "$O/held-relative"
export PYTHONPATH="$here/code:$a:$z:$P/noisemap19-intent-v2:$SCORE_PATH"
export NAVSIM_DEVKIT_ROOT="$SCORE_VLA" CUDA_VISIBLE_DEVICES=''
mkdir -p "$O/audit/relative" "$OUT/code"
for s in 19 37 71; do
    "$SCORE_PYTHON" -Bu code/relative_audit.py "$O/relative" "$O/audit/relative" --seeds "$s" --kind relative
    "$SCORE_PYTHON" -Bu "$z/check_scoring.py" failures "$O/audit/relative/redo-$s.json" "$O"/relative/"$s"/b*.npz
done
"$SCORE_PYTHON" -Bu code/panels.py --run "$O/relative" --held "$O/held-relative" --out "$O/report-relative"
"$SCORE_PYTHON" -Bu code/full_reference.py "$O/relative" "$O/recheck/relative" --workers 32
for fold in cal eval; do
    "$SCORE_PYTHON" -Bu code/full_reference.py "$O/held-relative" "$O/recheck/held-relative" --fold "$fold" --workers 32
done
cp code/full_reference.py "$OUT/code/"
cp "$O/relative/math.json" "$OUT/"
"$SCORE_PYTHON" -Bu code/compile_run.py "$O/relative" "$O/audit/relative" "$O/report-relative" "$OUT"
"$SCORE_PYTHON" -Bu code/reference_sum.py "$O/recheck/relative" "$O/recheck/held-relative" "$OUT"
"$SCORE_PYTHON" -Bu code/compare_live.py "$O/held-fixed" "$O/held-relative" "$OUT"
```

初始观测特征、概率、请求和随机数要求逐值一致。模型两次推理末位有浮点差，故检查所有相同请求的坐标差小于 1e-5，评分差小于 1e-6，并严格要求所有离散项和 80、90 分门槛相等。
