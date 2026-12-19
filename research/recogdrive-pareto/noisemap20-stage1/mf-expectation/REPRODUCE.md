# 按类估计单抽期望

先按[固定](../mf-fixed/REPRODUCE.md)和[组相对](../mf-relative/REPRODUCE.md)完成三种子训练。保持相同私有数据、模型、V1 解释器与 O、BANK 等环境变量。标准库检验 `python -IB verify.py`。以下从本目录执行，x 为训练解释器的导入目录，y 为分析解释器的额外路径。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
here=$PWD
x="$here/code:$here/../mf-joint/code:$here/../mf-fixed/code:$P/noisemap20-mf-estimator/code:$P/noisemap20-mf-online/code:$P/noisemap19-intent-v2"
y="$x:$SCORE_PATH"
r="$O/replicate"
mkdir -p "$r" "$OUT"
PYTHONPATH="$x:$MF" python -Bu code/export_means.py "$r" --workers 7
export PYTHONPATH="$y" NAVSIM_DEVKIT_ROOT="$SCORE_VLA" CUDA_VISIBLE_DEVICES=''
"$SCORE_PYTHON" -Bu code/score_again.py "$r" standard --workers 32
"$SCORE_PYTHON" -Bu code/stats.py "$r" "$OUT" --full
for mode in fixed relative; do
    "$SCORE_PYTHON" -Bu code/temperature.py "$r" "$OUT" "$mode"
done
```

每次导出先核对观测与模型。按机器可用资源修改 workers。联合训练的 12 个模型各自生成的新轨迹由[对应复现脚本](../mf-joint/REPRODUCE.md)另算。
