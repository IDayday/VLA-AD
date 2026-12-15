# 第一批第一阶段 · PufferDrive 教师闭环基线

使用 Pisco Sour 指定的 PufferDrive 3.0 `k_scaled_0036_1000`，固定上游提交 `af512f01099c834bcbc8e70eb4612809078b9fe9`。验证原始权重与配置，把结构化教师接入团队 AlpaSim 0.197.0，评测已冻结的 875 个 NuRec 26.01 V5 场景。按团队基线固定评测器、控制器、场景和种子，记录教师独有的状态和路线字段、动作频率、短轨迹展开与其他交通参与者预测来源。覆盖、官方评分和失败归因确认后形成阶段输出。

1. 验证共享权重、源提交和文件摘要。完成指定 Running 节点的公共池接入，后台监控另两台排队节点。
2. 优先复用 PufferDrive 上游推理和状态包契约。完成 DSW 小规模真实输入与 AlpaSim 闭环冒烟，记录输入输出时钟和评测口径。
3. 在公共主队列提交目标 16 卡验收与正式分片，按已接入节点数和吞吐调整分片覆盖。保留逐回合结果、官方原始指标与评分汇总，并和同协议基线对齐。

指定节点为 `dlc1eyurd7t0qa1g`，公共等待器监控 `dlc19z22h7q4016k` 与 `dlc1jonuvfsbuhmc`。输出存任务包内 `output/`。本阶段以闭环基线为目标。

正式范围为团队 V5 eval875 和种子 `20261121`、`20261122`、`20261123`，共 2,625 回合。PufferDrive 读取当前真实自车状态、路线、车道几何与拓扑、可核实的逐车道限速与静态通行标志。1.7 秒后接管，使用原版权重和动力学在两秒展开中逐帧回放其他参与者的记录轨迹，超过录制末端时从最后状态外推。团队控制器执行轨迹并由团队评测器计分。请求每回合 200 步，实际步数由录制可用时间决定。逐帧灯色缺省。

正式结果写入 `output/privileged875/`，作为第一阶段成绩。早期的匀速外推结果保留运行溯源，已退出正式入口。

## 第二阶段 · NavSafe-∞ 原生 PDM-Closed

固定上游 NavSafe-∞ 的 PDM-Closed 规则策略，使用团队盘公开基准的 280 个场景和原始事件 recipe。参考 zhangt 的 NavSafe 评测配置，复核背景交通、闭环控制、预热和终止，并用 NavSafe 官方 DS、SR、驾驶效率、舒适及四类能力指标汇总一次完整基准。先核验含编辑与未编辑的实景，再让计算池执行正式清单。记录没有得到合法分数的场景和分母，并跟公开基准参考值区分运行版本和结果来源。输出归 `output/navsafe/`，项目资产入口归 TRACE 根目录的 README。

固定 NavSafe 提交 `d282f972fb9f85f13e945fdbefe340f68507104c`，运行 `pdm_closed`、`--checkpoint none` 和 seed 0。沿用 LQR、0.1 秒仿真间隔、每 5 帧重规划、默认 8 帧日志预热、120 秒上限和碰撞终止。未编辑场景用 `semi_reactive`，上游会为编辑场景切换到 `navsafe` 并应用 recipe 的时序设置。62 个场景实际启用编辑，输入回执保存于 [清单](output/navsafe/ops/inventory.json)。

团队 NuRec 26.10 与 NavSafe 的 NuRec RPC 服务名不同，任务内映射只改服务名，沿用双方消息协议。评测保留官方 RGB 省略检查和 NuRec 场景、参与者操作。DLC 每设备一条渲染服务与评测流水，两个阶段在同一已接入节点并行。任务、评分和复核入口见 [AlpaSim 启动脚本](code/run_team.sh)、[NavSafe 启动脚本](code/navsafe_eval.py) 和 [NavSafe 评分脚本](code/navsafe_score.py)。

## 第三阶段 · 原始 Alpamayo 2 Edge 闭环

使用共享的 NVIDIA 原版权重 `/mnt/LLM_weight/nvidia/Alpamayo2-Edge/`，以原版 SDK 在 NavSafe-∞ 跑第二阶段相同的 280 场景、seed 0、LQR 和官方评分。使用六路虚拟相机、22 张按原版时序采样的 RGB 图像、最近 20 帧闭环自车姿态和由 NavSafe 路线高层指令生成的导航文本。使用一组推理、一个轨迹样本和 10 步扩散。保留基准和事件 recipe 的接管时刻，片段开头用首个已观测画面和姿态补齐缺失的历史输入。相机视角及观察时序见 [视觉适配](code/navsafe_edge_policy.py)。

DSW 两场景和 DLC 16 卡冒烟均已验收。公共任务组 `trace-b1p3-edge-navsafe` 已完成 280 场景运行和评分，28 个事件子类各覆盖 10 个场景。查看 [单卡验收](output/navsafe-edge/dsw-smoke-b/ACCEPTANCE.json)、[16 卡验收](output/navsafe-edge/dlc-gate16/ACCEPTANCE.json) 和 [全量提交回执](output/navsafe-edge/ops/full-submit.json)。

## 验收入口

- [AlpaSim eval875 及三个种子的正式评分](output/privileged875/scored/ACCEPTANCE.json)
- [AlpaSim 逐场景地图特权信息](output/privileged875/scored/map-inventory.json)
- [Val441 重合场景评分与失分归因](output/privileged875/scored/split-diagnostics.json)
- [PDM-Closed 的 NavSafe-∞ 全量评分和事件分类](output/navsafe/dlc-native-full280/ACCEPTANCE.json)
- [原始 Alpamayo 2 Edge 的 NavSafe-∞ 全量评分和事件分类](output/navsafe-edge/dlc-full280/ACCEPTANCE.json)

## PufferDrive 论文协议核验

按 Pisco Sour 表 2 和附录 A.5、B.3 核对教师。两秒展开逐帧使用 NuRec 记录的其他参与者轨迹，日志预热设为 1.7 秒。沿用当前 eval875 的 `AUTO` 场景起点和团队轨迹跟踪器。请求 200 个仿真步，由运行时根据片段可用时长处理上限。

在两个 eval875 与 Val441 重合的实景中，ASL 记录的首次教师调用均发生于首帧相机时间之后 1.7 秒。教师展开的首个两秒窗口与外层仿真的参与者回放共对拍 2,305 个位置，最大平面差低于 0.04 毫米。查看 [协议核验](output/pisco-protocol/AUDIT.json) 和两个冒烟的 [场景一](output/pisco-protocol/scored-6/ACCEPTANCE.json)、[场景二](output/pisco-protocol/scored-8/ACCEPTANCE.json) 回执。
