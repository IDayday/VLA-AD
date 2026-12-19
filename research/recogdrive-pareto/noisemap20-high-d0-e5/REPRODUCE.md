# 复核

在此目录运行 `python -IB verify.py`。仅用标准库校验摘要、首轮和第五轮的记录对应、评分分解、类请求计数、去重序列、配对差、检查点元数据与吞吐计算。汇总独立于私有文件。模型张量和实际回放在私有环境检查。

## 同一批模型

沿用[高分 D0 复跑说明](../noisemap20-high-d0/REPRODUCE.md)的环境、私有输入及完整仓库。P1 指向原全量实验，QROOT 指向高分组，不更改历史基线。两侧保留器都已建立索引，约定轮次需有报告和权重。使用以下命令汇总已完成的节点，out 设置为新的私有目录。

```bash
here="$PWD"
source ../noisemap19-sft-results/dlc.sh
export PYTHONPATH="$here/../noisemap20-high-d0/code:$R/code:$G:$PYTHONPATH"
mkdir -p "$out"
python -B "$here/code/matched.py"
python -B "$here/../noisemap20-sft-early/code/sensitivity.py" "$P1/epoch1/D0" "$QROOT/curves/1/D0-19" "$P1/curves/5/D0-19" "$QROOT/curves/5/D0-19"
python -B "$here/code/export.py" "$out"
python -B "$here/code/rates.py" "$out/rates.json"
P1="$QROOT" python -B "$here/../noisemap20-sft-eval/code/snapshot.py" "$out/checkpoints.json"
```

- matched.py 可指定单轮 `--epoch 5`。使用 `--seconds 110000` 时在给定时长内每 45 秒尝试汇总同时成熟的两侧结果。重试共享文件系统上的短暂读错，目录锁保证只有一个汇总器。每个轮次先验两组配置、表索引、历史步数和相同复测样本，再核对归档大小、SHA-256、全局步数和全部模型张量。用 verified.json 标记完成。后续的私有汇总器只读模型与回放，未启用自动推送。快照反映当时的最佳项，续跑后的选择会变化。
- [retention.json](retention.json) 的 all 使用固定全量见证，kept 和 lost 仅按验证帧在两套库中是否仍有该执行类分层。分层与模型输入和打分独立，各层分母独立。后缀 0 至 7 顺序为停车低速、巡航、加速、减速、左变道、左转、右变道、右转。每个矩阵行是原全量组，列是高分组。四个位置依次为没过 F、过 F 但类别不符、正确且过 F 但低于 80、正确且过 F 并至少 80。原始计数等于帧和类别组合数的两倍，两个噪声键共享同一帧。比例按帧内键和请求平均，再日志内按帧平均，最后日志等权。配对区间按来源日志重抽 10,000 次，没有将键、请求或候选当作独立场景。
- [sensitivity.json](sensitivity.json) 复用早期全量组脚本，按 0.9、1、1.1 同时缩放执行类别阈值，见证集合保持固定。distinct 为同一执行类中八个时间点的最大位置距离达到 0.25 或 1 米时算新的可行轨迹，顺序遍历，不等于决策类别数。前缀 0 为路由抽样，1 为固定轮转。
- [rates.json](rates.json) 取 A 节点原始进度计时，不启动吞吐专项训练。单任务取每个主任务的 100→800 步，两个主任务在后半段双任务窗口取 4900→8400 步，叠加任务取 3800→7300 步。每 700 步过一次验证，每轮最后一次每卡少一条，故实际为 700×128−8 条，包含分布式补齐。单任务基线的一次验证额外写了首轮权重。双任务各取 5 段，按任务分别以处理行数除累计时长，再加总除 16。不同任务窗口不完全同步。该结果是观测吞吐估计，不提供硬件并行度证明。
