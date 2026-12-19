# 第 50 轮复算

标准库离线核查用 `python -IB verify.py`。正式训练沿用[实验配置](../../noisemap19-sft-results/REPRODUCE.md)。使用服务器的同一私有目录，保留原始曲线、IL、初始和第 5 轮环境配对、第 20 轮曲线及第 50 轮结果。按[第 20 轮对照](../../noisemap20-sft-controls/REPRODUCE.md)准备变量与运行环境。依次进行以下操作，已完成的分片直接读取。附加任务按本机设备逐个排队。

```bash
set -euo pipefail
umask 077
here=$PWD
export P1 P G QROOT NAV8
E="$P/noisemap20-sft-early/code"
export PYTHONPATH="$P/noisemap20-sft-controls/code:$P/noisemap20-sft-e20/code:$P/noisemap20-high-d0/code:$P/noisemap20-sft-eval/code:$P/noisemap19-sft-results/code:$G:${PYTHONPATH:-}"
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=3 python -Bu "$E/ordered.py" B-19-50 D0-19-50
python -Bu "$E/sensitivity.py" "$P1"/curves/50/{A-19,B-19,C-19,D0-19,D10-19,neg-19,B-37}
for rank in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$((rank*2)) python -Bu "$E/guidance.py" 50 "$P1/guide50" --start "$rank" --stride 8
done
WORKERS=12 python -Bu "$E/guide_score.py" "$P1/guide50" "$P1/curves/50/D10-19"
python -Bu "$here/code/longitudinal.py" "$OUT" --epoch 50 --prev 20
python -Bu "$here/code/rotation.py" "$OUT" 20 50 B D0 D10 neg High
CUDA_VISIBLE_DEVICES='' python -Bu "$P/noisemap20-sft-eval/code/snapshot.py" "$OUT/retained.json"
```

High 读取相同验证折的高分 D0，需先生成其第 20、50 轮曲线。时间表、留存的最新轮次和验证最优点以运行当时为准，不要求后来的快照与之前字节相同。表中点估计独立四舍五入，差值从完整精度的逐日志差计算。
