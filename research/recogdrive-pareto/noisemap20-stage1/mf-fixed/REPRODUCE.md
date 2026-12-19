# 从冻结的官方模型复算

本目录内 `python -IB verify.py` 只需标准库。受控数据复现时先按[真实采样入口](../../noisemap20-mf-online/REPRODUCE.md)产生私有三折上下文、fixed 训练文件和评分服务环境。再按[估计器核查](../../noisemap20-mf-estimator/REPRODUCE.md)准备两个独立解释器。设 P 为研究根目录，O 为私有实验根，BANK 为预先导出的观测清单及对照池。保留 SCORE_PYTHON、SCORE_PATH、SCORE_VLA、MF 等环境。以下命令从本目录执行。

```bash
set -euo pipefail
umask 077
here=$PWD
z="$P/noisemap20-mf-online/code"
a="$P/noisemap20-mf-estimator/code"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$z:$P/noisemap19-intent-v2:$MF"
python -Bu "$a/infer_one.py" "$O/fixed" "$O/held-fixed"
export PYTHONPATH="$here/code:$a:$z:$P/noisemap19-intent-v2:$SCORE_PATH"
export NAVSIM_DEVKIT_ROOT="$SCORE_VLA" CUDA_VISIBLE_DEVICES=''
mkdir -p "$O/audit/fixed" "$OUT/code"
for s in 19 37 71; do
    "$SCORE_PYTHON" -Bu "$a/train_audit.py" "$O/fixed" "$O/audit/fixed" --seeds "$s"
    "$SCORE_PYTHON" -Bu "$z/check_scoring.py" failures "$O/audit/fixed/redo-$s.json" "$O"/fixed/"$s"/b*.npz
done
"$SCORE_PYTHON" -Bu code/panels.py --run "$O/fixed" --held "$O/held-fixed" --out "$O/report-fixed"
"$SCORE_PYTHON" -Bu code/full_reference.py "$O/fixed" "$O/recheck/fixed" --workers 32
for fold in cal eval; do
    "$SCORE_PYTHON" -Bu code/full_reference.py "$O/held-fixed" "$O/recheck/held-fixed" --fold "$fold" --workers 32
done
cp code/full_reference.py "$OUT/code/"
"$SCORE_PYTHON" -Bu code/compile_run.py "$O/fixed" "$O/audit/fixed" "$O/report-fixed" "$OUT"
"$SCORE_PYTHON" -Bu code/reference_sum.py "$O/recheck/fixed" "$O/recheck/held-fixed" "$OUT"
```

训练复算中若跨 Python 或 PyTorch 版本，保持原始输入哈希、旧策略与实际动作，核查数值差异再解释。原版复核使用 V1 受控 CPU 环境。按可用 CPU 调整并行度不会改变轨迹集合。导出的 JSON 不含轨迹、帧标识或原始权重。
