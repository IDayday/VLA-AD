# 四帧原始传感器窗与在线记忆的 K64 惯性重排

World4Scorer 发布了 NAVSIM-v2 NAVTEST 的 91.4 与惯性重排后的 93.0 ePDMS。其公开代码接受每帧原策略候选，把上一帧已选轨迹和当前候选分别用 LQR 与运动学自行车模型执行，再给 EC 不满足的候选加上 `β·log(0.01)`。本地对照使用冻结的 `spatial_vlm-projected-ensemble` 的相同 K64、相同基础分与 40×0.1 秒物理动作。作者跑分属于其模型和评测路线。[World4Scorer 发布](https://github.com/World4Scorer/World4Scorer/tree/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9) · [原始重排代码](https://github.com/World4Scorer/World4Scorer/blob/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9/tools/inertial_reranking/rerank.py)

## 四帧原始传感器窗和在线记忆的可用信息

本页的历史分支来自原始传感器窗接口，含原日志时钟、全局位姿、原始四元数与相机车体标定。标准 NAVSIM AgentInput 只含局部 SE(2) 与随请求提供的相机字段。标准接口保留同一冻结模型与权重，独立生成菜单和评分。[标准 AgentInput 实验](credit_inertia_agentinput.md)

| 对照 | 上一计划来源 | 当前帧决策可用信息 |
|---|---|---|
| `online-memory` | 真实上一时刻本策略已选择的命令 | 当前模型 K64 与分数、当前 ego、同日志上一时刻保留的计划和 tracker 状态，每个 β 各自递推 |
| `history-ctra` | 从三帧内可见的前两次历史观测产生 | 当前 K64、当前历史内 ego；上一次观测的速度和加速度及其与更早一帧的航向差，用固定截断做常加速度和常转率外推 |
| `history-previous-vla` | 用当前允许的历史重跑上一时刻同一模型 | 当前 K64、当前 ego、t−0.5 秒的 F0 及其标定、t−1.5/−1/−0.5 秒三个已见 ego；上一 VLA 所需第四个最早槽用已见最早两帧的位姿差固定外推 |

在线模式仅在同源录制、同 log、上一真正观测 tick 的时钟差可落在原生邻接区间时沿用旧选项。遇到开头、断帧或重置均使用本帧原选择。两种历史模式只用当前四帧观察，上一 VLA 缺失的 t−2 秒 ego 用外推补齐。当前决策入口接收已冻结候选及模型分、`EgoObservation` 白名单输入和相应历史参考。原生 metric cache 单独用于 TRAIN 审计与 TUNE 开发评分。

三种方案都只从本帧同一 K64 中选最终动作。在线模式保留前一时刻反事实评估已产生的执行状态。物理历史方案增算一条参考轨迹的执行。历史 VLA 方案额外编码上一张图，并再运行一次冻结 VLA 的 8,192→64 候选与评分，仅取该次模型选择用于参考。

`Tracker` 通过 NAVSIM 原生当前 rear axle SE2、浮点 vxy/axy、微秒时钟和原生零初始转角初始化。0–4 秒共 41 个执行时刻。设上一帧与当前帧间隔为 `k` 个 0.1 秒步，比较上一轨迹的 `[k:]` 与当前轨迹的 `[:-k]`。仍使用官方取特征及 RMS 四门，分别为加速度 0.7 m/s²、jerk 0.5 m/s³、yaw rate 0.1 rad/s 和 yaw acceleration 0.1 rad/s²。条件都通过时，当前候选的原模型分保持原值。[官方 NAVSIM v2.2](https://github.com/autonomousvision/navsim/tree/v2.2)

## 工程验收和选择规则

TRAIN 真样本的 11 条连续边全部 45,056 个 EC 位与独立原生 K64×K64 标签一致。从白名单状态生成的当前起始向量及独立官方单轨重放状态最大误差均为 0。4 条真 TRAIN 观测的上一 VLA 重跑及三种决策路径已在 DSW 完成。[起始状态和 EC 逐位验收](../evidence/credit_inertia/fixture-parity.json) · [上一 VLA 真输入检查](../cache/credit_inertia/history-fixture/PASS.json)

独立 TRAIN 审计覆盖 12 个录制的 128 个观察和 8,192 个 EC 候选位，参考命令来自本模型在真正上一时刻的基础选择。严格历史 VLA 还原了 80.47% 的相同动作，其 EC 精确率与召回率为 97.21% 与 96.76%，β 为 .02/.08 的当前改选一致分别为 97.66% 与 96.88%。仅历史物理参考的 EC 精确率与召回率为 71.01% 与 67.69%，同两个 β 的当前选择一致为 74.22% 与 60.94%。[128 个真观察的参照审计](../evidence/credit_inertia/TRAIN-audit-reference-audit.json)

1,577 TUNE-dev 使用项目固定面板。β 网格为 `0、.001、.0025、.005、.01、.02、.04、.08、.15、1`，含作者 λ=1。各协议按完整原生 v2.2 ePDMS 最高选 β，同分取最小 β。并行报告约束版，其 v1.1 PDMS 和 v2.2 noEC 相对冻结原选择各至多下降 0.1 点。遇险子组按冻结原选择的原生 v2 TTC 或 NC 小于 1 预先定义，另统计当前已见纵向减速度不高于 −1 m/s² 的子组。两组汇报首秒最小纵向加速度、达到 −2 m/s² 制动比例、4 秒执行路程、NC/DAC/TTC 和分数。分组的真实指标用于开发评估。[开发预登记](../evidence/credit_inertia/registration.json)

GPU 作业只导出本帧官方 K64 预测分与历史代理。CPU 生成提案后，另一个 CPU 作业应用项目固定两版原生 scorer 和 β 选择。`TUNE-dev-selection.json` 写入两版原生源签名及选值。截至登记，运行范围为 TRAIN 与 TUNE-dev。[GPU 回执](../evidence/c3-1202-credit-inertia-dev-infer-v1-submission.json) · [CPU 提案回执](../evidence/c3-1202-credit-inertia-dev-proposals-v1-submission.json) · [CPU 原生回执](../evidence/c3-1202-credit-inertia-dev-native-v1-submission.json)

## 正式选择与留出面板

正式规则在打开开发结果前单独冻结。每种协议从 PDMS 与 noEC 各最多下降 0.1 点的 β 中最大化 ePDMS，同分取较小值。β=0 是与原选择完全一致的候选。严格历史两种方案和在线记忆按各自固定 β 评估。最终登记选择为严格历史 VLA .005、CTRA .001、在线记忆 .01。TUNE-dev 上三种协议相对原模型的 ΔePDMS 为 +0.770、+0.296、+1.082 点。[正式规则](../evidence/credit_inertia/formal-rule.json) · [冻结 β](../evidence/credit_inertia/formal-weights.json) · [开发原生报告](../evidence/credit_inertia/TUNE-dev-selection.json)

TUNE 确认、NAVTEST 和 NavHard 分别复用同一冻结 VLA 的 15,859、12,146 和 5,912 个真实 K64 请求。NavHard 原生映射有 225 个第一阶段对和 2,731 个第二阶段分支对。每对真实四帧切片在同一数据源，历史按时钟重叠三个 token。在线模式单独按这些 2,956 个双帧链运行，前一帧必须出现在同一请求的合法观测内。严格历史模式逐请求独立运行，以同一请求的过去相机和姿态为来源。合成分支的原始元数据部分把 log 名写为该 branch 文件名，代码同时核对分支文件、四个 token、四帧原始值和当前相机。单卡跑通一个原始对和一个合成对，原 K64 回放在两个后帧各使用一次合法记忆，两个首帧各重置。[NavHard 观察验收](../cache/credit_inertia/navhard-observation-fixture/PASS.json) · [原 K64 和缺参考回退验收](../evidence/credit_inertia/formal-branch-model-menu-fixture.json)

严格 EC 交换目录为 `cache/credit_inertia/TUNE-dev/strict-ec` 或 `cache/credit_inertia/formal/{TUNE-confirmation,TEST,NAVHARD}/strict-ec`。`menu-ec.npz` 包含 `token[N]`、原顺序 `ids[N,64]`、`ec[N,64]`、`has_reference[N]`、`previous_token[N]`、`previous_action_id[N]`。缺参考的整行 `ec=True`、前一动作 `-1`，所有候选获得相等增量。参考轨迹按库的原始索引用 `PASS.json` 的 `vocabulary_path` 与 SHA 提取。回执也绑定当前 K64 和上一 VLA 输出。正式预测在同一次原生追踪中导出该矩阵，开发补采逐 β 复核与先前每条严格策略一致。[开发 EC 作业](../evidence/c3-1202-credit-inertia-strict-ec-dev-v1-submission.json)

确认和两项正式结果写在 `evidence/native/credit_inertia-formal/{TUNE-confirmation,TEST,NAVHARD}`。确认验收后执行两项正式评分。NAVTEST 运行 v1.1、v2.2，NavHard 单独用官方两阶段与 225 组原生权重。原生分和遇险代价进入目录内的 `SEALED-REPORT.json`，完成状态和哈希在独立 `COMPLETE.json`。配对抽样单位分别是源录制和 NavHard 官方组。[确认原生任务](../evidence/c3-1202-credit-inertia-tune-confirmation-native-v1-submission.json) · [NAVTEST 原生任务](../evidence/c3-1202-credit-inertia-test-native-v1-submission.json) · [NavHard 原生任务](../evidence/c3-1202-credit-inertia-navhard-native-v1-submission.json)

### 独立 TUNE 确认

完成验收后于 2026-12-02 16:38:54 UTC 开封。15,859 个场景来自 26 个源录制，严格历史参考覆盖 15,820。分数按百分点表示，差值区间按源录制配对。[开封记录、分项与区间](../evidence/credit_inertia/opened-TUNE-confirmation.json)

| 政策 | β | ePDMS | ΔePDMS [95%] | PDMS | noEC | EC |
|---|---:|---:|---:|---:|---:|---:|
| 原 K64 选择 | 0 | 92.153 | — | 92.728 | 93.953 | 77.810 |
| 严格历史 CTRA | .001 | 92.229 | +0.076 [0.033, 0.118] | 92.772 | 93.936 | 78.690 |
| 严格历史上一 VLA | .005 | 92.696 | +0.542 [0.461, 0.635] | 92.755 | 93.922 | 83.503 |
| 在线上一计划记忆 | .01 | 93.084 | +0.931 [0.809, 1.076] | 92.703 | 93.872 | 87.926 |

严格历史上一 VLA 的 PDMS 差值为 +0.027 [−0.043, +0.094] 点，noEC 为 −0.031 [−0.092, +0.041] 点。在提前定义的 258 个基线遇险场景中，该臂 NC 从 33.33% 到 37.02%，TTC 从 8.14% 到 11.24%，首秒最小纵向加速度从 −0.399 到 −0.398 m/s²。在 1,761 个已观察到减速的场景中，硬制动比例从 3.58% 到 3.46%，4 秒执行路程从 12.919 m 到 12.901 m。[配对记录](../evidence/credit_inertia/opened-TUNE-confirmation.json)

### NAVTEST 与 NavHard

NAVTEST 的 12,146 个场景来自 44 个源录制。β0 的 ePDMS 为 89.793，原始窗历史 VLA 为 90.455，差 +0.662 [0.536, 0.792] 点。PDMS 从 90.247 至 90.326，noEC 从 91.657 至 91.694。原始窗历史 CTRA ePDMS 为 89.934，独立在线记忆为 90.842。终态验收后于 2026-12-02 16:40:54 UTC 打开。[NAVTEST 完整分项及开封回执](../evidence/credit_inertia/opened-TEST.json)

NavHard 的 5,912 个场景依官方 225 组配对。β0 的总分为 40.995，原始窗历史 VLA 为 42.101，差 +1.106 [−0.127, 2.332] 点。其阶段分由 78.882／51.633 至 79.960／52.445，EC 由 34.799 至 42.035。原始窗历史 CTRA 总分 41.122，独立在线记忆 44.331。终态验收后于 2026-12-02 16:46:32 UTC 打开。[NavHard 官方两阶段分项及开封回执](../evidence/credit_inertia/opened-NAVHARD.json)
