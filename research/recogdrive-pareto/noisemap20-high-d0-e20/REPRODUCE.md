# 高分库与原全量 D0 的复核

在本目录用 `python -IB verify.py` 校验公开文件、训练配置、两侧步数与归档标识、同一批请求、配对差、质量门槛、路径分解和两台机器的负载记录。只需要 Python 标准库。私有场景和权重的重放需在原实验环境中进行。

## 使用两套既有回放

复用[正式全量设置](../noisemap19-sft-results/REPRODUCE.md)、[高分表生成](../noisemap20-high-d0/REPRODUCE.md)、[两个 D0 配对](../noisemap20-high-d0-e5/REPRODUCE.md)与[检查点保留](../noisemap20-sft-eval/README.md)。导出 P1 为全量根目录，QROOT 为高分根目录，HIGH 为高分掩码目录，NAV8 为完整库的八类标签目录。HIGH 的上一级同时包含逐候选 V1 评分文件 v1.npy。以下命令从本目录启动，要求两组都已有既定轮次的回放和索引。OUT 指定一个新私有目录。已有汇总进程运行时，等到对应轮次的 verified.json 落盘即可，避免再次获取同一把锁。

```bash
set -euo pipefail
: "${P1:?}" "${QROOT:?}" "${HIGH:?}" "${NAV8:?}" "${OUT:?}"
here="$PWD"
source ../noisemap19-sft-results/dlc.sh
export PYTHONPATH="$P/noisemap20-sft-e20/code:$P/noisemap20-high-d0-e5/code:$P/noisemap20-high-d0/code:$P/noisemap20-sft-eval/code:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=''
mkdir -p "$OUT"
for e in 1 5 20; do
    full="$P1/curves/$e/D0-19"
    if [ "$e" = 1 ]; then full="$P1/epoch1/D0"; fi
    python -B "$P/noisemap20-high-d0-e5/code/matched.py" --epoch "$e"
    python -B "$P/noisemap20-sft-early/code/sensitivity.py" "$full" "$QROOT/curves/$e/D0-19"
    python -B "$here/code/cross.py" "$e" "$QROOT/diagnosis/$e"
done
python -B "$here/code/exposure.py" 20 "$QROOT/diagnosis/20"
python -B "$here/code/export.py" "$OUT" 1 5 20
python -B "$here/code/forest.py" "$OUT"
python -B "$here/code/classes.py" "$OUT"
P1="$QROOT" python -B "$P/noisemap20-sft-eval/code/snapshot.py" "$OUT/checkpoints.json"
```

检查点快照随评测进度变化。第一轮全量在 epoch1 的 D0，后续由 curves 提供。配对时逐一核验 562 个模型张量。所有统计均在原模型和原跟踪结果上读取，见[事先写下的判断口径](code/decisions.md)。

## 文件和统计量

- [exposure.json](exposure.json) 读到指定轮次为止的监督表。前后两侧每轮各有 85,109 个槽，不含训练分布式补齐。共同场景的同类与同轨迹统计不含补位。各组训练标签中的目标质量和复测输出的质量分别计算。
- [summary.json](summary.json) 中独立单轨转移矩阵按未通过 F、通过但低于 80、通过且至少 80 排列。行是全量组，列是高分组。conditional.solo.both_pass 使用两组共同过 F 的帧作条件。这个子集由结果决定。
- [retention.json](retention.json) 按固定的全量见证请求，沿用[矩阵次序和请求编号](../noisemap20-high-d0-e5/REPRODUCE.md)。kept 与 lost 使用验证数据高分筛选后是否保留该请求区分，两组模型均接收相同的请求。
- [cross-e20.json](cross-e20.json) 的 shared_noise 在原两把控制噪声键内构造四个组合。每个组合选用某个模型的首选意图和某个模型在该请求下的输出。先换请求和先换输出两条路径各取一半，分解之和等于控制键下的总差。独立单轨另有自己的噪声，不参与分解。组内、帧内先聚合，再按来源日志等权，区间用日志配对重抽 10,000 次。
- [sensitivity.json](sensitivity.json) 由原阈值敏感性脚本生成。0 代表路由抽样，1 代表均匀轮转。位置距离去重与执行类别去重是两项不同的统计。

## 两台 DLC 的训练进展

分别在两台机器原有的四个训练进程组运行时调用[采样脚本](../noisemap20-high-d0/code/observe_cards.py)，参数为私有输出路径、25 和 5。取到的进度日志以 100 步为主，读数为阶梯状。将两份原始记录路径传给 `python -B code/resources.py "$A_RAW" "$B_RAW" "$OUT/resources.json"` 即可去掉进程标识并生成公开记录。采样含命令调用时间，两端的间隔不完全相同。脚本检查每卡两个进程、每组八卡和四组实际推进的条件，其他布局须按实情修改检查。公开汇总可重新计算利用率和步数变化。它无法测出内核在硬件上的重叠时长。
