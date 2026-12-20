# 第 100 轮的复核

从本目录运行 `python -IB verify.py`。完整复算沿用[正式 SFT](../../noisemap19-sft-results/REPRODUCE.md)、[分组口径](../../noisemap20-sft-controls/REPRODUCE.md)和[上一阶段](../../noisemap20-stage1/full-50/REPRODUCE.md)。保留原始第 50 和第 100 轮回放，含高分 D0、负对照和 IL。以下私有步骤按独立目录、同版本标签和同一组随机数执行。为 OUT 指定空目录。设备分配按实际占用调整。

```bash
set -euo pipefail
umask 077
here=$PWD
export P1 P G QROOT NAV8
E="$P/noisemap20-sft-early/code"
export PYTHONPATH="$E:$P/noisemap20-sft-controls/code:$P/noisemap20-sft-e20/code:$P/noisemap20-high-d0/code:$P/noisemap20-sft-eval/code:$P/noisemap19-sft-results/code:$G:${PYTHONPATH:-}"
mkdir -p "$OUT"
python -Bu "$E/ordered.py" B-19-100 D0-19-100
python -Bu "$E/sensitivity.py" "$P1"/curves/100/{A-19,B-19,C-19,D0-19,D10-19,neg-19,B-37}
for rank in {0..7}; do
  python -Bu "$E/guidance.py" 100 "$P1/guide100" --start "$rank" --stride 8
  python -Bu "$here/code/guide_width.py" 100 "$P1/guide100-width" --start "$rank" --stride 8
done
for d in "$P1/guide100" "$P1/guide100-width"; do
  WORKERS=12 python -Bu "$E/guide_score.py" "$d" "$P1/curves/100/D10-19"
done
python -Bu "$here/code/longitudinal.py" "$OUT" --epoch 100 --prev 50
python -Bu "$here/code/rotation.py" "$OUT" 50 100 B D0 D10 neg High
python -Bu "$here/code/width_aggregate.py" "$OUT" 100
CUDA_VISIBLE_DEVICES="" python -Bu "$P/noisemap20-sft-eval/code/snapshot.py" "$OUT/retained.json"
```

`width_aggregate.py` 把首次复算保留为 original 文件，并在按原部署批宽复算后一并写主表。必须检查系数 1 的执行类别、可行性、坐标和实际分数。训练进展和最优点快照随复核时间变化。报告中的固定第 100 轮从既定训练读取。
