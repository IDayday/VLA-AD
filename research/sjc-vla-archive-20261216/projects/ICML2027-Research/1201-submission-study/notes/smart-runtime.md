# Bosch SMART 的真实 nuPlan 推理

使用 Bosch ICRA 2026 实现的 SMART 观测器、模型 YAML、训练检查点与上游两个离散码本。复用本项目已验收的 Motional nuPlan 地图、原始时间戳、LQR 跟踪和运动学控制器。以完整行程隔离开发用例。开发用真图可以绑定，同一个 SMART 分支的交通策略读取 nuPlan 地图、车框、位姿和历史轨迹。原版 SMART 更新起始可见的车辆，阶段内碰撞位按该观测器实际提供的车辆范围统计。

## 运行

```bash
cd /mnt/workspace/ICML2027-Research/1201-submission-study
bash src/smart/run.sh src/smart/official.py --wrapper --output results/smart/strict-wrapper-load.json
bash src/smart/run.sh src/smart/rollout.py --manifest inputs/engine-dev.json \
  --output results/smart/cpu-smoke2 --limit 2 --seconds 2.0 --repeat --one-token-check
```

源实现 commit 为 Bosch `1092c1ad0005e667e12f631b435d49cb8f80c704` 与 SMART `42e658542b03dd14e1c36c63e214994e4b8c7b36`。检查点严格匹配 818 个张量及 7,151,296 参数，训练记录为第 7 epoch、147,088 step。Python 3.12/Torch 2.8 CPU 使用任务内官方 PyG CPU wheel、Bosch 要求的 TorchMetrics 0.7.2 和原始 Waymo protobuf 源生成绑定。载入时隔离 TorchMetrics 可选的 BERT 入口，用 NumPy 等价类型兼容上游旧别名，把离线训练转换文件中的教程通配 import 替换为实际使用的 NumPy import。两套上游源码目录保持原样。 [严格载入回执](../results/smart/strict-wrapper-load.json) · [Bosch 官方实现](https://github.com/boschresearch/interactive-closed-loop) · [SMART 官方实现](https://github.com/rainmaker22/SMART)

## 共随机数、复用和成本对照

每个真实决策点、抽样编号和五拍块生成固定 Torch 种子。动作分支拥有各自的原生观测器和运行状态。前五拍的逐车输出、有效位和车 ID 只有在原始输入 SHA 与抽样号一致时才复用。其余块重复计算。反应式输出实际由官方 tokenizer、原始交通网络和原生 nuPlan 跟踪器执行。每块保留 tokenizer 后的历史连续位置、航向、token ID、类别和 valid mask、地图与交通灯 token、地图图边以及传入网络的三类图边和相对边特征的分别哈希。相同 token ID 仍需核对连续位置、航向及图。

Bosch 默认前向输出 80 拍、16 个运动 token，每五拍重新生成，只消费首个运动 token。增加直接计算首 token 的控制，保持全部原始输入与实际消费段的随机数一致。评估时核对每拍执行后轴、所有原生观测车辆几何与接触位的逐值等价性。若轨迹发生偏离，投入更多真实候选前需要确认产生偏差的最小输入差。随机种子改动属于传播分布变化，单独记录。

同相机场景可用 `--native-predictions results/native/nuplan-smoke/infer --native-camera-manifest inputs/native/nuplan-camera-smoke-inputs.json --actions 0 3` 挂入冻结候选，`--manifest` 同时用 `inputs/native/nuplan-camera-smoke-scenarios.json`。此时每臂保存真实原图、历史位姿以及 Qwen 模型预处理的摘要。

## 已验收的配对开发结果

| 行程与候选 | 时间窗 | 原始 80 帧重推 | 仅复用共同首块 | 每刷新只计算消耗的五帧 |
| --- | ---: | ---: | ---: | ---: |
| Vegas 真相机 Qwen RL／IL，CPU | 2.0 s | 70.560 s | 58.073 s | 35.802 s |
| 独立 Vegas 行程 keep／brake，PPU 确定性推理、CPU 邻接 | 0.7 s | 14.335 s | 12.163 s | 10.885 s |

表为同一第二候选的仿真循环实测墙钟，包含原版特征提取和审计，单 token 与首块复用分别计时。每块只计算一个 token 的控制，在两个行程的各拍执行几何及车辆接触与原方法逐值相同。单卡初次未启用确定性时综合严格复放未过。启用确定性后同种子逐位验收通过。两设备各自用自身基线配对。CPU 图邻接算子与 PPU 权重前向组成 PPU 工程入口。

相同随机数下，真实相机 RL／IL 的交通在第 16 拍第一次分叉，最大位移差 0.750 m。keep／brake 在第 6 拍分叉，最大差 0.258 m。首块后的四个匹配比较中，原始全输入哈希相同 0，连续位姿、地图、边和模型输入均相同 1，只观察量化 token ID 相同有 3。一个 token 改变的配对刷新块在双方各自轨迹上的车辆接触位仍相同。[逐行程聚合](../results/smart/cpu-ppu-aggregate.json) · [真实相机原生输出](../results/smart/native-camera-smoke/ACCEPTED.json) · [单卡确定性回执](../results/smart/accelerator-deterministic/ACCEPTED.json)

四个独立 CPU 行程复核有 12 个首块后的比较。原始输入完全相同 0，实际连续锚点、类别、掩码、地图和图边等有效输入相同 2。量化 token ID 相同 4。token ID 改变的 8 个块车辆接触位均相同。两组实际只计算消费 token 并跳过缓存帧的无效特征计算。按有效输入加真实 Torch RNG 状态跨分支查表，两组各命中首块和第二块，整段执行几何逐值不变，各自从双臂 8 次前向降到 6 次。只缓存首块是每组 7 次。两组同动作同种子重演逐值相同，换独立种子后各于第 1 拍发生分叉，最大位移差为 2.824 m 和 2.358 m。后一结果说明不同随机数应归入不同统计单位内的重复样本，并使用各自的缓存。[四行程聚合](../results/smart/accepted-four-cpu.json) · [不同随机数配对](../results/smart/cpu-smoke2/ACCEPTED.json)

## 完整运动 token 的几何证书

在两段真相机驾驶、每段两条原生 Qwen 候选的开发板，固定已执行的轨迹前缀。每个刷新先取实际 tokenizer 的连续锚点和朝向，以及原生生成消费掩码和每个车辆物理盒。按官方代码本枚举 2,048 个五帧动作，模板角点以和原实现一致的 float32 规则变换到世界坐标。需要进行有效性检查时，掩码关闭的对象继续保留上一预测位姿，未进入预测列表的车辆保持当前盒。逐 token 逐拍做矩形分离轴检验。仅当所有车辆的所有支持轨迹均排除接触，或有一个车辆所有支撑轨迹均有接触，才确定整个块的接触位。未识别的类别、数值边缘和部分交叠的模板均保留未判。末块前的其他块仍要计算实际预测几何，供下一刷新重新 tokenizer。

16 个真实刷新块的官方抽中轨迹与枚举逐值匹配，执行车辆的原生掩码和姿态同样逐拍匹配，最大差为 0。624 个车辆与刷新块组合中，最大位移圆排除 452，其外接矩形排除 592，完整时序 token 能排除 608。每块仍有一个近处车辆的支持中同时包含接触和通过的轨迹，末块的碰撞模板余 1–3 个。因此 4 个末块均需执行预测。完整计算耗时中位 0.137 秒，单 token 原生网络中位 2.823 秒。在这份开发板，证明有附加开销，原生调用数不变。[盲证书与官方抽样验收](../results/smart/token-bounds/ACCEPTED.json) · [结论汇总](../results/smart/token-bounds-summary.json)

## 正式锁定及 16 卡依赖

实际 DLC 首次验收发现 r2 的 PPU 零步长批次矩阵乘法产生几何错误。两条开发记录已在修复后通过单卡回归。现行 16 卡验收、正式执行入口及反例见 [r3 数值修复与验收](smart-r3-recovery.md)。本节后续保留 r2 封存记录。

正式 r2 绑定 12 个独立 nuPlan 完整驾驶记录，低、中、高密度各 4。每场两个独立抽样，分别执行 1 秒和 4 秒。固定真实候选为 nuPlan IDM 首次规划、Simple 和读未来示范的 LogFuture。代价比较包括真实穷举已消费 token、对已观测接触早停、首块哈希、完全有效输入哈希和三档末块几何证书。实验可同时看到同种子动作间真实反应和两个独立抽样间的变化。后者的两次抽样只作描述性对照。每个录制与抽样的所有候选在同一个常驻 rank，24 个单位放进同一个多卡分片。预计穷举对照最多 720 个单 token 前向，七臂累计最多 5,040 个；只报统一 4 秒运行的 1 秒前缀时，独立穷举上限为 576。目标实际分数仍封存。[正式 r2](../env/smart-inputs/formal-density12-protocol-r2.json)

旧开发记录上的三条官方轨迹与全部七个策略已通过 CPU 短窗运行。16 卡入口用两条既有真实记录各重复八份，只用于验证跨 rank 软件、确定性、5 帧消费、80→5 帧等价、换随机数隔离和 PPU 的官方浮点代码本重现。每 rank 都使用实际可见的一张卡。队列验收标志为 `accepted`。以下两项应绑定同一指定节点标签，节点的实际 JobId 由公共设施核对。

```bash
T=/mnt/workspace/ICML2027-Research/1201-submission-study
POOL=/mnt/workspace/compute-pool/bin/pool

"$POOL" submit --id icml27-smart-dlc-accept-r2 --group icml27 \
  --gpus 16 --cpus 64 --mem-gb 112 --priority 10 --label accelerator=ppu -- \
  '{python}' "$T/src/smart/rank_smoke.py" --output "$T/results/smart/dlc-rank-smoke-r2" --ranks 16

"$POOL" submit --id icml27-smart-density12 --group icml27 \
  --gpus 16 --cpus 64 --mem-gb 112 --priority 10 --label accelerator=ppu \
  --after icml27-smart-dlc-accept-r2 \
  --require-status "$T/results/smart/dlc-rank-smoke-r2/ACCEPTED.json=accepted" -- \
  '{python}' "$T/src/smart/formal_pool.py" \
  --protocol "$T/env/smart-inputs/formal-density12-protocol-r2.json" \
  --output "$T/results/smart/formal-density12" --ranks 16

python3 -B "$T/src/smart/formal_summary.py" "$T/results/smart/formal-density12"
```
