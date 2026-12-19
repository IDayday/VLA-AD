# 第 20 轮主对照复查

在本目录运行 `python -IB verify.py` 仅依赖 Python 标准库，检查文件完整性、训练表、损失恒等式、变化值、共同通过分母、类别去重的单调性、控制结果和原表。

私有复跑沿用[正式训练配置](../noisemap19-sft-results/REPRODUCE.md)和[第 5 轮复跑](../noisemap20-sft-early/REPRODUCE.md)。前提为正式的 B-19、D0-19 已完成固定第 1、5、20 轮的同协议生成及 V1 跟踪。第 1 轮两组取 epoch1 下的 B 和 D0。P1 指原全量实验，QROOT 为已有高分组根目录。这里只从相邻的 comparison 模块调用 V1 损失分解，未取高分组的模型、轨迹或评测值。

```bash
set -euo pipefail
umask 077
: "${P1:?}" "${QROOT:?}" "${G:?}" "${OUT:?}"
P="$G/research/recogdrive-pareto"
export P P1 QROOT
export PYTHONPATH="$P/noisemap20-high-d0/code:$P/noisemap19-sft-results/code:$G:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B "$P/noisemap20-sft-early/code/sensitivity.py" "$P1"/curves/20/{B-19,D0-19}
python -B code/primary.py "$OUT"
```

B、D0 文件沿用原评测格式。前缀 2-0 是自然复测，2-1 是转弯富集。0-64 表示按正常策略的 64 槽，1-64 表示另列的固定轮转。报告中控制用固定噪声键 91 和 137，自主另用 solo 91，覆盖另用 coverage 18。类对和键先在帧内平均，再按来源日志等权。区间重抽来源日志 10,000 次，种子 1957。natural 和 turn 的 change 是相对前一列出轮次的配对变化。辅助的 control_routed 与 control_uniform 来自两把控制键，按观测首类和八请求均值分别计算。未读取分数选择动作。训练表暴露按未填充分布式批次前的唯一索引计数。浮点指标取 0 至 1，正文换算成分或百分点。
