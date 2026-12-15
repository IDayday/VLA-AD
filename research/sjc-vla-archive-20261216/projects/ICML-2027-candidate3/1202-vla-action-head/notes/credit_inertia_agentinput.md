# NAVSIM 标准 AgentInput 约束下的惯性重排

本次重新生成冻结的 `spatial_vlm-projected-ensemble` 的当前 K64 和上一帧参考。两臂固定用同一次导出的 K64。基线取原模型首选。惯性臂在原分上叠加 `0.005 × log(0.01 + 0.99 × EC)`。沿用原注册权重，无二次选值。[标准版冻结回执](../evidence/agentinput-inertia-v1/FORMAL-FREEZE.json) · [四帧原始传感器窗实验](credit_inertia.md)

## 输入与射影标定

- 载入器用 v2.2 的 `AgentInput.from_scene_dict_list` 构造每个请求。策略使用四个局部后轴 SE(2) 状态、车身速度／加速度、路线指令，以及本请求给出的当前和上一时刻前视帧。载入器清除相机路径。请求、来源和前视相机文件身份只进入载入、核对与产物对齐层。策略无记忆、绝对时钟、绝对姿态、位置或来源 ID。NavHard 四帧都来自该请求自身分支。[官方 dataclasses](https://github.com/autonomousvision/navsim/blob/v2.2/navsim/common/dataclasses.py) · [输入实现](../src/credit_inertia_agentinput.py) · [载入及回执实现](../src/credit_inertia_agentinput_export.py)
- 恒定 0.5 秒历史间隔。将最早两个局部观测的平面增量向前外推一帧，补齐上一帧 VLA 所需的四个姿态，其他动态量沿用最早可见状态。上一帧缺少可标定的前视图像时，整行 EC 恒为 True，保持原选轨。官方追踪仍用 40 个 0.1 秒命令，加当前状态共 41 个执行时刻。两条执行轨迹比较前一条的 `[5:]` 与当前的 `[:-5]`。[物理回放入口](../src/credit_inertia_agentinput_score.py)
- 官方 Camera 提供传感器到 LiDAR 的旋转/平移、内参和畸变。LiDAR 到车体的外参没有放入 AgentInput。此复现按数据集约定固定单位矩阵。初查 TRAIN 八个车辆的 160 帧一致，随后每个面板核查所有参加两次推理的图像。只有纯核对读取原始 `lidar2ego`，出现差异时报告无法复现该面板。回执登记固定值、核对覆盖数及最大误差。

## 可配对的输出

各面板目录为 `cache/agentinput-inertia-v1/<split>/`。`current/menu.npz` 含 `token[N]`、`indices[N]`、原推理次序 `ids[N,64]`、基础分 `base[N,64]` 和 `chosen[N]`。每个 `current/rank-XX/` 还含相同索引的 `features.npy`，形状 `[N_rank,64,588]`，FP16。当前总表回执及每 rank 回执绑定菜单和特征文件。

`strict-ec/menu-ec.npz` 使用同样的候选原序。字段为 `token`、`ids`、`ec[N,64]`、`has_reference[N]`、`previous_token[N]`、`previous_action_id[N]`。缺参考时上一个 ID 为 −1、上一 token 为空、整行都通过。上一 token 是载入器生成的对齐收据。相同动作库以 `vocabulary_path`、`vocabulary_sha256` 在 `PASS.json` 指认。`strict-ec/PROTOCOL.json` 绑定原生对照、0.5 秒间隔及观测回执。 `observation/observed.npz` 里的 `local[N,4,11]` 包含 `(x,y,yaw,vx,vy,ax,ay,cmd[4])`；另存的 `audit.npz` 用于对照原协议的间隔、标定及提示文本。

单卡真实 TRAIN 四行已走完整输入、候选、追踪和二次官方函数验证。256 个 EC 位完全一致，四行的新旧最终动作及上一帧参考动作相同。原始窗与标准版有 254 个共同候选，0 个 EC 位不同。新旧提示文本和可见状态向量在这个样本中相同；动作菜单按新计算产物核对。TRAIN-128 与 TUNE-dev 则记录有序 K64、共享动作、同候选同前轨条件下的纯物理差异、实际重建动作、最终选择，以及因原时钟缺口判定不同而改变的行数。[四行对照](../evidence/agentinput-inertia-v1/TRAIN-fixture-raw-window-comparison.json) · [官方 EC 验收](../cache/agentinput-inertia-v1/TRAIN-fixture/strict-ec/PROTOCOL.json)

同一单卡上并排输入四行官方观测和四行原缓存。RGB、相机标定、状态、语言前缀和视觉格点逐元素精确，候选顺序与基础分完全一致。用 16 行原缓存复现原批次时，16 行 K64 有序精确，分差 0。将同一输入截成四行会改变这四行的候选顺序。另用 NavHard 隐藏集官方的私有数据入口，复核同一条合成分支的两个真实请求，局部状态、两张相机图像及标定完全一致。[缓存与新输入对照](../evidence/agentinput-inertia-v1/raw-cache-source-parity.json) · [原批次对照](../evidence/agentinput-inertia-v1/raw-cache-source-batch.json) · [NavHard 加载器对照](../evidence/agentinput-inertia-v1/navhard-official-private-parity.json)

16 卡 TRAIN-128 的两组提示、当前状态向量以及 256 张参加推理的图像标定一致，0 行被两种历史时间规则不同处理。在 8,192 个 K64 槽位中共有 8,147 个同场景同动作，2 个 EC 位改变。固定旧动作菜单和旧前一命令后，8,192 位全部相同。上一动作重建改变 1 行，β0 和 β=.005 的本帧动作分别改变 3 行和 2 行。标准几何取样中的 1,280 位通过原生函数逐位验证。[TRAIN-128 逐项对照](../evidence/agentinput-inertia-v1/TRAIN-audit-raw-window-comparison.json) · [标准 EC 记录](../cache/agentinput-inertia-v1/TRAIN-audit/strict-ec/PROTOCOL.json)

TUNE-dev 的 1,577 行 K64 顺序、基础分、β0 选轨均精确复现。固定动作及前一命令时，100,864 个 EC 位全部相同。标准无日志时钟门，上一前视参考覆盖增加一行，该行最终选轨不变。共同有参考的 1,576 行中，前一命令改变 10 行。两个补齐槽的平面 yaw 舍入提示改变，当前提示和状态向量无变化。按实际前一命令重算后，100,928 个共同 EC 位有 87 个改变，β=.005 的最终动作改变两行。[TUNE-dev 逐项审计](../evidence/agentinput-inertia-v1/TUNE-dev-raw-window-comparison.json) · [提示舍入细节](../evidence/agentinput-inertia-v1/TUNE-dev-prompt-diff.json) · [标准 K64 EC 回执](../cache/agentinput-inertia-v1/TUNE-dev/strict-ec/PASS.json)

标准 TUNE-dev 的两版原生在 2026-12-02 18:28:51 UTC 验收后打开。β0 与冻结 .005 的 ePDMS 为 89.758／90.528，差 +0.770 [0.433, 1.108] 点。PDMS 为 91.513／91.616，noEC 为 92.198／92.302。原生 EC 由 69.650 至 76.420。[开发原生分项与区间](../evidence/agentinput-inertia-v1/opened-TUNE-dev.json)

## 执行与原生验收

正式任务均由授权节点的队列领取。按 `infer → masks → native` 运行，具体命令见以下回执。TRAIN-128 只验证输入和惯性。TUNE-dev 为 1,577 个既定校准场景，仅比较协议、沿用 β 值。正式 TUNE-confirmation 15,859、NAVTEST 12,146及 NavHard 5,912 请求分别独立生成菜单。前两者运行原生 v1.1 和 v2.2，NavHard 运行原生 v2.2 及两阶段的 225 组权重。原生结果完整验收并封存后才打开。配对区间用源录制或 225 个官方组的同抽样 10,000 次。遇险和已减速亚组沿用原注册规则。[开发队列](../evidence/c3-1202-agentinput-inertia-tune-dev-infer-v1-submission.json) · [确认原生队列](../evidence/c3-1202-agentinput-inertia-tune-confirmation-native-v1-submission.json) · [NAVTEST 原生队列](../evidence/c3-1202-agentinput-inertia-test-native-v1-submission.json) · [NavHard 原生队列](../evidence/c3-1202-agentinput-inertia-navhard-native-v1-submission.json)

三组正式观测均已全量通过校验。TUNE-confirmation、NAVTEST、NavHard 各自的新旧当前 K64 顺序、基础选择与当前提示相同。标准回放均有上一时刻前视，参考覆盖分别增加 39、15 和 2 行。共同可用参考的上一条命令分别改变 98、90 和 11 行。三组参加推理的 67,834 张图像所用固定车体标定误差均为 0。[确认观测回执](../cache/agentinput-inertia-v1/TUNE-confirmation/observation/PASS.json) · [NAVTEST 观测回执](../cache/agentinput-inertia-v1/TEST/observation/PASS.json) · [NavHard 观测回执](../cache/agentinput-inertia-v1/NAVHARD/observation/PASS.json)

独立 TUNE-confirmation 的 15,859 个观测来自 26 个源录制。2026-12-02 19:02:15 UTC 完整验收后打开。β0 与严格惯性的 ePDMS 分别为 92.153／92.697，差 +0.544 [0.463, 0.636] 点。PDMS 分别为 92.728／92.755，noEC 为 93.953／93.922，原生 EC 为 77.810／83.518。标准与原始窗的严格动作共 14 行不同。[确认原生全分项](../evidence/agentinput-inertia-v1/opened-TUNE-confirmation.json) · [确认标准 EC](../cache/agentinput-inertia-v1/TUNE-confirmation/strict-ec/PASS.json)

NavHard 采用相同冻结参数和原生入口提交优先验收。5,912 个场景及官方 225 个两阶段组于 2026-12-02 19:33:57 UTC 通过后开封。β0 与严格惯性的两阶段总分为 **40.995／42.275**，差 **+1.280 [0.015, 2.561]** 点。阶段分由 78.882／51.633 至 79.738／52.790，EC 由 34.799 至 42.258。noEC 为 44.239／44.484，差 +0.245 [−1.004, 1.462] 点。原始窗和标准严格动作相差三行。严格标准总分低于预先固定的 45 门槛。[优先原生提交](../evidence/c3-1202-agentinput-inertia-navhard-native-priority-v1-submission.json) · [NavHard 双阶段及配对分项](../evidence/agentinput-inertia-v1/opened-NAVHARD.json) · [NavHard 标准 EC](../cache/agentinput-inertia-v1/NAVHARD/strict-ec/PASS.json)
