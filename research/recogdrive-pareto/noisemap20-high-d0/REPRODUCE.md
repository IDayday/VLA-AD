# 复核与复跑

运行 `python -IB verify.py` 即可在本目录用标准库核对文件、训练记录、两组模型和评分汇总、条件分母、检查点索引与两台节点的采样窗口。公开汇总不含输入特征、逐帧轨迹、私有标识、模型参数或凭据。完整回放和重算配对区间需要原始私有输入。

## 保持原组不变

沿用[全量实验环境和数据准备](../noisemap19-sft-results/REPRODUCE.md)。P1 为已完成原版 D0-19 对应轮次的私有目录，含 design、formal、epoch1 和后续 curves，各节点的 FEATURE_LOCAL 已校验完成。HIGH 指向按[高分子集流程](../pdmscut20/REPRODUCE.md)建立的 navtrain8_pdms_v1，父目录含逐条全库评分 v1.npy。QROOT 指向另外一个新的私有目录。三个路径均使用绝对路径，另外设置原实验所需的环境变量。表内 source_id 映射到全量 NAV8。只读取原训练设计与验证见证。

```bash
here="$PWD"
source ../noisemap19-sft-results/dlc.sh
export PYTHONPATH="$here/code:$R/code:$G:$PYTHONPATH"
python -B "$here/code/design.py"
python -B "$here/code/targets.py" "$QROOT/targets.json"
P1="$QROOT" bash "$here/../noisemap20-sft-eval/observe.sh" high D0-19 >"$QROOT/observer.log" 2>&1 &
bash "$here/code/launch.sh" 8,9,10,11,12,13,14,15 29874
```

启动前按当前设备和端口占用分配一组八卡。回放器按原实现遍历节点上的 16 卡。监控进程每个新根目录只启动一次。断点续跑保留索引，只重新调用 launch.sh，读取 checkpoints/last.ckpt。代码使用正式 NCCL 接口。comm_test.py 只用于排查 Gloo 通信，不参与模型训练和评测。

## 按轮次配对

双侧均已产生对应检查点及回放报告后，在同一环境另一个终端运行以下命令。此处 P1 仍指向全量对照，QROOT 指向高分组。首轮之后把数字 1 换成目标轮次。回放沿用全量实验的 curve.py、score_curve.py、compare.py，沿用同一分类、评分缓存和固定键。[评测与保留](../noisemap20-sft-eval/README.md)提供 snapshot.py 和 observe.sh。

```bash
here="$PWD"
source ../noisemap19-sft-results/dlc.sh
export PYTHONPATH="$here/code:$R/code:$G:$PYTHONPATH"
python -B "$here/code/comparison.py" 1 "$QROOT/public1"
P1="$QROOT" python -B "$here/../noisemap20-sft-eval/code/snapshot.py" "$QROOT/public1/checkpoints.json"
```

在两台训练节点上分别执行 `python -B code/observe_cards.py "$out" 5 31`，out 为不同输出文件。脚本读取本节点的设备统计、训练入口的可见设备和训练进度，输出去标识的多次快照。不启动新训练。容器内进程号与宿主机设备面板的进程号可能不同，按设备集合核对。时刻及负载随运行变化。

## 数据字典

- [table.json](table.json) 汇总 200 轮抽样索引和哈希，scores 依次为 PDMS、NC、DAC、进度、TTC、舒适和方向。表中 rows 不含分布式采样器尾部补齐。classes 的顺序为停车或低速、巡航、加速、减速、左变道、左转、右变道、右转。执行类别依据控制器跟踪后的几何判定。
- [targets.json](targets.json) 分开记录所有计划槽位、未补位共同帧和第 1 轮的监督质量。[train.json](train.json) 记录训练入口配置、训练进度、每轮固定权重的摘要。[checkpoints.json](checkpoints.json) 记录单独留存的检查点和当时的最佳项。完整训练状态与单独权重文件序列化不同。
- [全量](full-report.json)与[高分](high-report.json)按开发 1、复测 2 和自然 0、转弯富集 1 的组合索引。coverage 的 0 为路由抽样，1 为固定轮转，后缀为样本数。复测用键 91、137，开发用键 43。自主单轨取路由最大类，固定独立的单轨噪声。双命中固定相同初噪和五次创新。开发与复测采用原始全量见证，保留高分库为空的帧。
- [summary.json](summary.json) 的 natural、turn 分开计算。high_minus_full 是高分组减原组。主表为逐帧后按来源日志等权的估计和 10,000 次配对日志重采样的 95% 区间。transitions 为原始帧数，行是全量，列是高分，状态均依次为未过 F、过 F 低于 80、过 F 至少 80。conditional 里的 passing 在每组各自过 F 的记录上计算，both_pass 只保留两组同时通过的记录。solo 是自主单轨，pool 用配对随机索引的 64 条候选，control 只计原库有见证的请求，correct 另要求实现请求类别。按日志内记录平均，再按两侧分母非空的共同日志等权平均。counts 为原始计数。pool 配对的请求类别可能随路由改变，control 和 correct 固定请求。
