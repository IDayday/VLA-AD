# 路径与时间律研究的内部科学审计

2026 年 12 月 2 日。核查对象是本任务包的正文、附录、方法实现和冻结实验验收，按配对逐例数据抽查或重算。不属于指定的独立盲审。正文在同步修改，下面保留审计时发现的问题和随后的核查状态。

## 需要保留或补进正文的信息

| 项目 | 核查依据与处理建议 |
| --- | --- |
| **把闭环验证对应到最终推荐策略** | 两头 BA 的闭环结果已验证，但 BA 交换了监督头时钟，主推方法是单头 RL 的实测速三次时钟。三种单头闭环控制另有 243 个完整回执，各 81 个与原生 RL 相同重建、首帧输入和初始噪声。实测速三次、自由三次、局部重定时与 RL 的 HD 均值依次为 0.41237、0.41580、0.41376、0.39701，源于逐回执重算。无碰撞分别为 31、30、30、29/81。对应的配对区间及实际运动见下方。正文与主表在审计期间已加入主推方法的已验收结果，并区分两头 BA 和单头 refit 的测量对象。 [闭环时钟回执](../logs/hug/clock81-a1/acceptance.json) · [四格闭环回执](../logs/hug/h81-a1/acceptance.json) |
| **10 Hz 支持计数的层级** | 11,568/12,146 是单个当前观测的双向几何支持。按各 log 内 start time 排序，并将 10,040 行有 EC 的上一相邻帧支持传播到当前帧，v2 两交叉完整支持为 **11,332/12,146**。附录的 10 Hz 几何和时钟归因为含剩余切线续接的全队列估计。附录在审计期间已明确这两层覆盖。2 Hz 主分析相应为 11,373 单帧与 11,118 耦合支持。 [10 Hz v2 数据](../results/dense/dense-v2-test/aa.csv.gz) · [10 Hz v1 验收](../results/dense/dense-v1-test/acceptance.json) · [10 Hz v2 验收](../results/dense/dense-v2-test/acceptance.json) · [附录](../paper/sections/appendix.tex#L40) |
| **固定空间对象及退化航向** | 路径保持指固定弧长插值曲线和目的地 XY。请求控制器执行的采样折线、跟踪路径和实际里程都可变化。重算 12,146 条原生 B 和 anchored 的末节点，最大 XY 元素差为 1.78×10⁻¹⁵ m，5 条末航向差超过 10⁻⁸ rad，最大 4.5538×10⁻⁴ rad。重复弧长节点保留第一条航向。附录对续接航向已改为保留弧长节点的航向，对 8 条小航向差的记载指两种 pace 交换。若为单头时钟也概括固定终点，请写终点位置。 [路径实现](../src/operators.py#L23) · [时钟输入](../results/projection/clock-v2-test/inputs) · [附录](../paper/sections/appendix.tex#L4) |
| **ePDMS 消融区间舍入** | 44 个 recording 的主文件给出 jerk-only removal 后 +1.1122769 [0.6002603, 1.6246731]，常规四舍五入为 +1.11 [0.60, 1.62]。确保正文、图及附录采用同一冻结聚类文件。原生 −3.61 和其他门槛消融符号已经核对。 [消融 CSV](../results/v2/recording-test/score-ablation.csv#L45) · [主实验段](../paper/sections/experiments.tex#L22) |
| **版本差异、单位及记号** | v1 已计算 driving direction 分项，其评分权重为零。v2 将其放入乘法项，也引入信号灯、车道保持及两类舒适性项。NAVTEST 为单阶段回放交通，NAVHARD 两阶段使用 reactive IDM 并依策略重算端点权重。实验节可直接写清。公式中的轨迹采样下标与 donor 下标都写成 $j$，可改为 $G_i(s^{(j)}(t_k))$ 并保留弧长单位 m。位姿投影控制使用观测的车身速度和向后差分角速度，“observed” 比 “true” 精确。附录可将 5,000 次 bootstrap 的例外明确为 v2 主因子与 EC 消融，4,000 次用于多数其余对照。 [主实验段](../paper/sections/experiments.tex#L5) · [因子定义](../paper/sections/factor.tex#L6) · [投影说明](../paper/sections/filter.tex#L25) · [v2 使用的代码根与配置](../results/v2/dlc-qwen-test-20261122/protocol.json) |
| **语言开关的归因** | TUNE 可作为拆分互斥的结果确认。NAVHARD 增加另一评测协议，样本来源与 NAVTEST 有交集。冻结词表为 slow down、decelerate、yield、stop、wait、brake，首个可匹配动作词以外的表述不会命中。建议附录补一句文本开关相对同速箱打乱在 TUNE 为 −0.52 [−0.73, −0.27]、NAVHARD 为 −0.026 [−0.271, 0.253] 分。两个结果均缺乏支持语言特异的正增益。 [冻结记录与语义核查](yield-clock.md) · [TUNE 回执](../results/yield-clock/yield-v2-tune/acceptance.json) · [NAVHARD 回执](../results/yield-clock/yield-v2-navhard/acceptance.json) |

## 方法、样本与数值核查

- 两因素 Shapley 公式的交叉项符号正确，且几何加时间律严格等于 $Y_{BB}-Y_{AA}$。三因素八格按 $|S|!(2-|S|)!/6$ 权重计算；总行程、归一化 pace 和空间形状的归因可以不同于合并时钟的两因素结果。固定单一路径及总目标弧长时，pace 互换的请求必定在原始支撑内。此结论约束弧长请求，2 Hz 采样后的弦长仍可缩短。ReCogDrive 的缩短中位数 0.00644 m，99 分位 0.955 m，路径与其相邻观测共同做 5 cm 筛选后的 v2 仍为负。 [手稿公式](../paper/sections/factor.tex) · [三因素实现](../src/v2/contrast.py) · [ReCogDrive 支持核查](../results/public_recog/native-pace-support-cached.json)
- 部分识别用归一分值 0–1，并对 v2 当前、此前帧中任一超出支撑的交叉将该行整个分值设为可在 0–1 变化。逐行区间即便有跨场景约束也保持有效，乘 100 后为文中分数点。v2 11,118 行支持时钟互换且支持对应的前帧请求，几何 [−1.618, 2.754]、时钟 [−6.368, −1.996]，时钟上界的 recording-bootstrap 97.5% 分位 −1.122。仅使用 4.5 s 支撑的 10,555 行给出上界 −0.473、上端分位 +0.848。仅 4.0 s 时没有双向联合支持，仍可利用单向观测收窄界，时钟上界为 +12.645。已有 v1 区间跨零的说明准确。 [实现](../src/partial_id.py) · [v2 区间](../results/partial-id-v2.json) · [支持曲线](../results/support-curve.json)
- 三次 Bézier 时钟的闭式最小二乘及约束正确。导数为三个相邻控制距离之差的非负二次 Bernstein 组合除以 $T$，初始斜率等于实测速，除非第一个控制距离饱和。独立重放 12,146 条一致，564 条饱和，CPU 中位数 0.191 ms、P90 0.265 ms。位姿残差投影是展开航向坐标下线性、保终点、幂等，200 组独立随机输入最大二次投影差 6.66×10⁻¹⁶。附录把投影冻结放在 TUNE 开发与已知原生排名后、投影评分前，与冻结契约一致。测距模板实现的常数和线性两约束严守零矩，完整保留校正后的环节平均速度与 OLS 线性趋势。保证施加于重采样前速度分量。 [时钟冻结](clock-contract.md) · [时钟重放](../results/standalone-clock-replay.json) · [投影冻结](projection-contract.md) · [残差投影实现](../src/projection/method.py) · [校准实现](../src/calibration/policy.py)
- 语言限幅对解析时钟 $q_j$ 逐点取与原生 $s_{B,j}$ 的最小值。两个单调序列同终值，逐点最小值同样单调和同终值；它已满足单向上界、单调及端点，因而逐分量的平方最优也是全可行域的平方最优。实现逐例验证解析曲线重采样与冻结时钟严格相同。冻结词表用 TUNE 文本及输入来源，提出限幅假设本身发生在观察九个 NAVTEST 碰撞分项切换以后。 [语言限幅实现](../src/yield_clock/policy.py#L23) · [冻结记录](yield-clock.md)
- 样本分母核对到锁定 manifest。NAVTEST 12,146、136 段、44 个录制会话，EC 10,040 对。TUNE 17,475、32 录制会话，与 NAVTEST、NAVHARD 的录制会话、token 和 query 均不重合。NAVHARD 是 225 官方配对组、450 原生观测加 5,462 合成观测。相对 NAVTEST 有 367 同 token 同 query，34 个录制会话全部重合。逐组验证两个原生观测及全部合成分支均属同一录制会话，故任何一个原生 token 都给出整组的聚类 ID。正文已补交集，将其解释成协议迁移。NAVTEST 三主种子在 token 内合并；每次 bootstrap 将整个 recording 的场景一起取样并对原始观测加权。 [正文样本口径](../paper/sections/experiments.tex#L5) · [输入 manifest 入口](../src/inputs_v1.py#L11) · [v2 主验收](../results/v2/dlc-qwen-test-20261122/acceptance.json)
- 重新核对 v2 的 482、5,252/10,040 是 **仅 jerk gate** 失败数，不是所有 jerk gate 失败数。官方 jerk revision RMS 阈值 0.5 m/s³。将 revision 除以阈值再做均方能量分解后的 0.496、2.669、0.421 均无量纲。NAVTEST 实际纵向 jerk 是 10 Hz 跟踪车身坐标 X 加速度的时间有限差分，HUGSIM 是 4 Hz 执行车辆前向速度的二阶时间差分，公共前缀按每对较短长度。已修 HUG 主表标题为 jerk（m/s³）。HUG 舒适性分项是已变换的计划轨迹通过运动阈值的比例，正式评分器调用 `_calculate_is_comfortable(transformed_traj, planned_timestep)`。 [阈值检查](../results/v2/jerk-threshold-sweep.csv) · [分项审计](../results/v2/recording-test/ec-gates.csv) · [NAVTEST 运动实现](../src/motion_quality.py) · [HUG 执行运动](../src/hug/executed.py#L48) · [固定版本 HUG 评分器](../../../ReCogDrive/1104-hugsim_core_workflow_evaluation/vendor/HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e/sim/utils/score_calculator.py#L535)
- 两版 Qwen NAVTEST 的九例 NC 切换逐 token 完全一致，可在跟踪回放逐条定位：原生四例均在 4.0 s、钟后行程少 0.055–0.168 m；新五例在 2.2–3.8 s、钟后行程多 0.005–0.401 m。原有四例受评估端点截断。时间是评分器轨迹第一次碰撞的记录，NC 是经规则判定的分项。四例恢复与五例新增的量级、14 例 DAC 改变、11 升 17 降的零分门切换均与总表一致。11,695 双边非零的 +5.137 是按全队列规范化的贡献，附录表述正确。 [九例](../results/collision-cases/matched.json) · [分项切换](../results/clock-transition-audit.json)
- 4 个 Qwen 闭环交叉有 324 集、81 个重建、20,326 次推理，域分母为 KITTI-360 26、Waymo 22、nuScenes 18、PandaSet 15。首帧输入和噪声一致；更晚的摄像输入由相应策略产生。BA 与 BB 的 HD 0.42357 对 0.39701，碰撞无事件 33 对 29。来源聚类的 52 组中 KITTI-360 的 26 个重建同属一个 drive。投影 LOW 与 BB 的 HD 差 −0.000347，95% 区间 [−0.0370, 0.0326]，相同三位小数不能作为等效依据。论文已同时汇报计划舒适性与实际 jerk 的不同表现。 [四格结果](../logs/hug/h81-a1/factorial-summary.json) · [来源分组](../logs/hug/h81-a1/source-domain-sensitivity.json) · [投影结果](../logs/hug/projection81-a1/projection-summary.json)
- Qwen 16 个录制会话的 32 条公开 checkpoint 原始 RGB 重放逐项精确重现；两次单独请求的配对延迟增量中位数 0.324 s，不能用两组中位数之差 0.250 s 替代。ReCogDrive 24,292 条是从既存当前前向特征重新运行各自公开 projector 和动作头的输出，使用同一 NAVTEST 观测，支持跨模型结论。原始视觉前端和端到端数据的说明应随独立回执增加，避免以缓存运行替代该验证。 [Qwen 回执](../results/replay/public-navtest-16/acceptance.json) · [ReCogDrive 回执](../results/public_recog/dlc-public-test/acceptance.json) · [前端运行交接](handoff-public.md)
- 原先控制表缺的 NAVHARD 七格已补。核对接受值依次为 LOW 30.97、HIGH 28.31、终点 29.88、中点 30.35、监督位姿三次 29.39、RL 实测初速度位姿三次 30.28、RL 自由位姿三次 32.88。v2 混合噪声用已接受的 3 个种子 × 12,146 × 6 格回执，保持各观测边际不变，时钟贡献 −4.801；相对连续观测同种子变化 +0.002 [−0.013, 0.016]。 [控制表](../paper/sections/all-controls-table.tex) · [NAVHARD 控制回执](../results/projection/projection-v2-navhard/acceptance.json) · [混合噪声回执](../results/v2/robustness-backfill/results/v2/mixed-seeds/acceptance.json)

## 单头时钟的闭环验证

2026-12-02 04:45 北京时间单头闭环接受文件完整。独立从 243 条单头与 81 条原生 RL 的 `factor-plans.jsonl` 读取实测 4 Hz 前向速度，逐集复算二阶时间差分的绝对值 P95；为对照取同重建的配对差，按重建重采样 5,000 次。下面为三种单头方案相对 RL 的重复计算，数值与正式分析的重建聚类区间一致。原生 RL 平均执行 jerk 为 2.355 m/s³。 [单头回执](../logs/hug/clock81-a1/acceptance.json) · [原生回执](../logs/hug/h81-a1/acceptance.json) · [项目运动计算口径](../src/hug/executed.py#L72) · [正式重建及来源聚类](../logs/hug/clock81-a1/source-domain-sensitivity.json)

| 单头方法 | HD 均值及配对差 | 执行 jerk P95 均值及配对差（m/s³） | 同时长前缀 jerk 差（m/s³） | 无碰撞 |
| --- | --- | --- | --- | --- |
| 实测速三次 | 0.4124，+0.0154 [−0.0356, 0.0613] | 2.432，+0.077 [−0.051, 0.214] | +0.094 [−0.035, 0.232] | 31/81 |
| 自由三次 | 0.4158，+0.0188 [−0.0333, 0.0675] | 2.312，−0.043 [−0.164, 0.083] | −0.066 [−0.169, 0.039] | 30/81 |
| 局部重定时 | 0.4138，+0.0168 [−0.0198, 0.0514] | 2.354，−0.001 [−0.119, 0.120] | −0.002 [−0.120, 0.119] | 30/81 |
| 原生 RL | 0.3970 | 2.355 | — | 29/81 |

这组实验未确认单头方案降低模拟闭环执行 jerk，也未确认 HD 或无碰撞的净收益。全计划 NAVTEST 跟踪结果与 BA 的闭环优势仍成立，各自应配上明确的策略与评测流程。实测速三次的无碰撞比例差为 +2.47 个百分点 [−4.94, 9.88]，样本分辨率有限。

同一面板的学习模板 `phase_rl` 也已有 81/81 回执。HD 为 0.382，差 −0.015 [−0.056, 0.023]；执行 jerk 为 2.438，差 +0.083 [−0.051, 0.221] m/s³；无碰撞 29/81，与原生 RL 相同。可将这些负结果补入附录，与主表中的 NAVTEST/NAVHARD 校准增益对应。 [校准闭环回执](../logs/hug/calibrated81-a1/acceptance.json) · [来源聚类](../logs/hug/calibrated81-a1/source-domain-sensitivity.json)

## 剩余对照验收

已验收的 TUNE 限幅实验覆盖 17,475 个独立验证观测，文本命中 7,600，ePDMS −2.150 [−2.341, −1.928] 分、EC −21.201 个百分点，17,475 行 NC 均未改变。NAVHARD 5,912 行 225 组，文本命中 1,770，ePDMS −0.582 [−0.923, −0.264] 分，NC 变差 7 行、改善 0 行。结果支持主结论保留未限幅策略。 [TUNE 验收](../results/yield-clock/yield-v2-tune/acceptance.json) · [NAVHARD 验收](../results/yield-clock/yield-v2-navhard/acceptance.json)

北京时间 04:54，v2 TUNE 投影正式验收，覆盖 17,475 个观测、184 个段、32 个录制会话、11 个控制及 192,225 次单候选评分。原生两臂评分分项与归档最大差均为 1.11×10⁻¹⁶。LOW 为 94.04 ePDMS，对原生 RL 88.56 的配对差 +5.485 [5.298, 5.663]，对自由 RL 位姿三次 +0.362 [0.269, 0.468]，对实测初始 twist 的 RL 位姿三次 +0.205 [0.085, 0.347]，对局部 retime +1.026 [0.898, 1.160]。只保留终点更改的控制为 94.0444，LOW 为 94.0426。开发面板和 NAVTEST 的主要改善均存在，如何分配给更复杂的残差分解仍依赖所比较的强对照。 [v2 TUNE 投影验收](../results/projection/projection-v2-tune/acceptance.json)

北京时间 04:56，探索性 v1 NAVTEST 限幅验收覆盖 12,146、七项政策及 48,535 个不同轨迹的单候选评分，原生与 anchored 最大复算差 1.11×10⁻¹⁶。文本命中 5,267，实测速开关 6,543，同速箱打乱 5,267，全限幅的节点最大行程差 1.598 m，终点差为零。文本开关相对未限幅 anchored 的 PDMS 为 −0.012 [−0.054, 0.033] 分，NC 降 5 行、升 0，TTC −0.115 [−0.178, −0.061] 个百分点，EP +0.076 [0.016, 0.136] 个百分点。命中情形单独看，TTC −0.266 [−0.401, −0.140]，EP +0.175 [0.038, 0.306] 个百分点。文本与运动学开关都未挽回五个新出现的 NC 失败，未保留四行原有恢复。全限幅挽回其中一行，未保留四行中的任何一行。匹配随机挽回零行并保留一行。 [v1 探索性验收](../results/yield-clock/yield-v1-test/acceptance.json) · [动机九例](../results/collision-cases/matched.json)

北京时间 05:15，探索性 v2 NAVTEST 限幅验收覆盖相同 12,146 个观测，七项政策各有完整 token，合计 48,535 次单候选评分。原生与 anchored 最大复算差 1.11×10⁻¹⁶，文字命中 5,267，由 2,761 slow down、1,422 decelerate、909 stop、175 yield 构成。相对未限幅 anchored 89.97，文本限幅 87.66，差 −2.311 [−2.633, −2.030] 分。其他三种控制的差分别为全限幅 −3.767 [−3.953, −3.562]、运动学开关 −2.522 [−2.820, −2.252]、同速箱打乱 −1.697 [−1.801, −1.586]。文本相对同速箱打乱 −0.614 [−0.934, −0.338] 分。文本限幅使 TTC −0.091 [−0.163, −0.037]、EP +0.107 [0.089, 0.130]、EC −23.128 [−26.307, −20.138] 个百分点，EC 分母 10,040。在 5,267 个命中观测中，ePDMS −5.234 [−5.578, −4.897]；其中 4,523 个可配对的 EC 观测下降 −50.343 [−53.072, −47.716] 个百分点。NC 切换数及九例结果逐 token 同 v1。全量限幅唯一挽回的是 `dfa220d6e64f5d84`，原失败在 3.8 s，锚定计划当时多实际行驶约 5 mm。文本与运动学开关均无挽回。设计出自已暴露的 NAVTEST 碰撞病例，以上两版属于探索性诊断。TUNE 和 NAVHARD 的结果足以保留未限幅主策略。 [v2 探索验收](../results/yield-clock/yield-v2-test/acceptance.json) · [动机九例](../results/collision-cases/matched.json)

2026-12-02 05:15:38 北京时间，`projection-v2-tune`、`yield-v1-test`、`yield-v2-test` 均由原 DLC 任务完成，退出码均为零，并逐项核对项目验收。正文在审计期间已处理闭环单头结果、NAVHARD 重合范围、控制表遗漏、闭环 jerk 量纲和 10 Hz 支持口径。 [实验队列记录](handoff-factor.md) · [持续监控](../logs/yield-projection-watch.jsonl)
