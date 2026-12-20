# 复核方法

从当前路径执行 `python -IB verify.py`。检查 12 个模型、两把独立键、同一份原始模型的频率修正、同模型同请求的原始轨迹检查、回放计数和配对分差。保留三种常规单轨对照 A、B、IL。频率规则不使用任何生成结果。各模型用相同初噪、每一步创新和帧顺序，所有部署分数按单次生成计算。在原版完整多边形评分后，用快速路径回放所有结果，逐点核验五项检查和执行类别。

私有重跑需要[条件价值实验](../p1-value/REPRODUCE.md)已经导出的第 100 轮权重、当前完整训练数据、完整验证特征、IL 原权重和同一 V1 评分环境。WORK_ROOT 是该实验的原路径，在 P1 下名为 value-study。使用独立输出目录。脚本可逐模型串行跑，也可以多设备分开跑，不共享模型状态。checkpoints 的哈希对照从相同阶段的 one.json 读取。

```bash
set -euo pipefail
umask 077
: "${P1:?}" "${QROOT:?}" "${G:?}" "${OUT:?}"
P="$G/research/recogdrive-pareto"
export P P1 QROOT
export PYTHONPATH="$PWD/../p1-value/code:$P/noisemap20-intent-value:$P/noisemap19-sft-results/code:$G:${PYTHONPATH:-}"
for epoch in 100; do
  mkdir -p "$OUT/$epoch"
  for name in D0 D0hr D0freq D10 D10hr D10freq High VR V B A IL; do
    python -Bu code/test_panel.py "$OUT/$epoch" "$name" "$epoch"
  done
  CUDA_VISIBLE_DEVICES='' python -Bu code/panel_score.py "$OUT/$epoch" "$epoch" --workers 24
done
```

最初的 12 组汇总为 panel.json 和 by-key.json。前者含每组均值、原始对照与配对变化。比较 D10hr 对 D10 用 vs_D10，比较 D0hr 对 D0 用 vs_first，比较频率修正对照或 IL 用 extra 下列出的同名参照。所有统计量先对同一场景的两次单轨结果求均值，再在同一来源日志的 32 帧内求均值，最后对 31 条日志等权平均。by-key.json 保留逐键汇总。沿用原脚本的 10,000 次日志配对重抽和种子 1957。

## 两个追加复核

[频率规则换到四键](code/four.md)和[较大读出换到 31 条日志](code/large.md)均在第一轮读数之后追加。需先生成同轮的四键主表、两个训练折读出和本目录的 12 模型面板。新输出只增加匹配的两类汇总，不更改原始权重或任何已有选类。

```bash
export PYTHONPATH="$PWD/../value/code:$PYTHONPATH"
for epoch in 100; do
  dir="$OUT/$epoch"
  for name in D0 D10; do
    python -Bu code/four.py "$dir/four" "$epoch" "$name"
  done
  CUDA_VISIBLE_DEVICES='' python -Bu code/four.py "$dir/four" "$epoch" score --workers 24
  for name in FullR FullFP HighR HighFP; do
    python -Bu code/larger.py "$dir" "$epoch" "$name"
  done
  CUDA_VISIBLE_DEVICES='' python -Bu code/larger.py "$dir" "$epoch" score --workers 24
done
```

每轮将 four/four-keys.json 和 large/results.json 分别导出为 four-keys.json 和 larger.json。后者的 comparisons 按参照模型分表，重复呈现同一组实际执行结果，不重复计入生成次数。
