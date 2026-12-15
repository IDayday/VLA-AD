# G2 同生成器读出的 NavSafe-∞ 与 AlpaSim 零样本闭环

主臂使用交付目录内的 `native-soft-mix-271011`。主对照是同一个 G2 轨迹生成器的 `winner-271011`。两个补充对照是把原生监督施加在教师轨迹上的同容量 `teacher-native-soft-mix-271011`，以及使用同一个冻结 G2 骨干单次采样的原生专家。所有策略使用同一个 G2 e004 权重和同一个因果输入入口。原生专家取 0.5–4.0 秒的八个位姿，其余读出选择一个冻结提案的八个位姿。四条策略均不在外域训练或选模。[冻结主模型](../delivery/edge-g2-actual-action/manifest.json) · [同生成器冻结证明](../runtime/edge-hugsim/proposals-v1/freeze.json)

## NavSafe-∞

复用团队 PPU 的 280 场与场景事件定义，其中 62 场有对象编辑。使用团队实验性 PPU gsplat、LQR、10 Hz 动力学、每 5 帧规划、8 帧原始自车回放和 S0。实验渲染器的现有入口只接受前视。新入口使用同一 PPU 渲染实现，从 USDZ 的真实 F0、L0、R0、L2、R2 标定和当前模拟状态分别渲染。前长焦槽取 F0 的标定 30 度裁剪。渲染图像分辨率为 1920×1080。原始事件评分、物体控制和终止规则沿用团队代码。旧前视实验与本次新相机配置的数值仅作背景对照。当前方案属于团队 PPU 协议，适用范围与 NRE 设置有别。[原团队协议](navsafe-team-ppu.md) · [280 场相机清单](../runtime/edge-external/navsafe/freeze.json)

启动阶段用首帧填补尚未获得的图像历史，按冻结 G2 HUGSIM 入口做常速度初始姿态填充。实际下发前逐场比较第 0、5、8 帧的相机像素、采集时间、模型 token 和运动状态散列。保存后续每次动作及原生 `plan_records.json`，再按源录制成簇汇总同场 Driving Score 差。对事件评分器明确拒绝计分的场景保留各臂的分母和原因。限步 DSW 冒烟独立保存。16 卡门采用正式时窗，其冻结场景属于正式分母。

## AlpaSim

使用 NuRec 26.01 本地 `eval875` 场景和 seed 20261122。复用原生 Edge 摄像头配置、录制导航、逐场 hood 遮罩、非线性 MPC 与 Evaluator。每次决策接收前广角、前长焦、左右前侧和左右后侧的六条真实图像流，按 Edge 10 Hz 缓冲选出 22 幅因果图像。冻结 G2 侧仅接收这些图像、已观测的自车姿态、当前动态状态和导航。正式配置执行最多 199 步，前 2.2 秒为既定回放准备。各臂对齐首个真实闭环请求后才合并对应 ASL、原生 evaluator 轨迹和分数。主要指标为 Scene Score 与 At-fault Incident Distance。[场景与口径](alpasim.md) · [本地 875 场成绩可披露范围](alpasim-publication.md)

## 同输入的额外冻结模型

新源域头可通过独立 SHA 绑定接入。清单指定同一个 G2 骨干哈希及每个策略的插件、权重和依赖。插件遵循 `load_policy(checkpoint, device)`，输入为原样的实时 BF16 空间 token、查询 token 和 24 维 FP32 自车向量，输出一条 `[N,8,3]` 轨迹。正式比较另开执行目录，主头/winner 配对的现有登记继续按原执行清单处理。[可复用 actor 接口](../src/edge_external/actor_extension.py)

## 单卡验收与正式队列

AlpaSim 的实景单卡门在 seed 20261122 的同一个 clip 上执行 35 步。两臂各有 13 次闭环规划，首次六路相机的 22 幅输入、预处理 token、自车历史、同步动力学和导航全部相等。原生 ASL 中两臂均回传八点，变回各自自车坐标后的每轴最大误差为 2.86×10⁻⁶。主头和 winner 的首个提案分别是 50 与 29。首次技术尝试遇到 SDK 历史多出的 batch 轴。已补齐轴处理并留存原有失败记录。[双臂单卡验收](../runtime/edge-external/alpasim/dsw-v2/accepted.json) · [原生 RPC 验收](../runtime/edge-external/alpasim/dsw-v2/native-rpc-proof.json)

NavSafe-∞ 的实景单卡门复用未编辑场景 0027991369e05ab2，实际各执行 30 步，发出 7 个计划。两臂在第 0、5、8 帧的相机、时间、token、自车历史和动态状态逐项相等。第一臂冷态约 309 秒，第二臂在同设备已编译缓存下约 201 秒。后者从首幅渲染到生成执行文件约 108 秒。团队旧前视 280 场原配的实际步数均值为 213.3，中位数为 136.5，P90 为 490。基于这个步数分布，当前双臂方案若能持续并用 32 张卡，粗估约 4–6 小时，等待和长尾另计。真实 16 卡满长门将用于更新范围。[双臂单卡验收](../runtime/edge-external/navsafe/dsw-v1/accepted.json)

两套正式任务先做 16 张物理卡工程门。AlpaSim 余下 859 个场景按固定 ID 轮转为 16 份，两个节点各八份。NavSafe 余下 264 个场景按历史步数均衡为四份，每个节点各两份。任务以 −14 和 −13 的优先级交错，让两外域都能用上两个节点 `dlc1y655hnd6ohva` 与 `dlch36bkb1sl1c3u`。所有新任务显式绑定，旧未领取任务原字节和签名归档。AlpaSim 的冻结硬件门和每份正式分片另有 CPU 回执，逐回合解码原生八点 RPC，最终对齐 1,750 次原生输出与官方评分。各硬件门、分片和正式汇总都登记在公共队列。新源域的六分项 guard 与 DrivoR 三头均值已各通过 3 个真实 NAVSIM 特征的 CPU 读出检查，更低优先级的独立 DLC 队列依赖于对应旧双臂正式汇总。[两域正式分片与签名](../records/edge-cluster/edge-external-interleave-v3-archive/receipt.json) · [B 版冻结身份](../runtime/edge-external/source-b-guard.json) · [B 版数值检查](../runtime/edge-external/source-b-feature-readout.json)

## 团队 AlpaSim 原生专家参照

同一个 G2 e004 骨干的原生 10 Hz 单候选专家已有 875 场。从对应 seed 20261122 的官方验收重读，Scene Score 为 0.71456，At-fault Incident Distance 为 1.64464 km，85 个回合存在责任事件。16 卡的场均墙钟为 313.1 秒，P90 为 331.0 秒，最慢 rank 的回合总耗时为 4.83 小时。复核了一个共同场景的首个控制请求，22 幅相机图像逐像素相同且规划时钟、种子、录制导航相同。原生专家发送 64 个 10 Hz 路点；本项目发送 8 个 2 Hz 路点。两次执行的自车位姿及动态 RPC 含浮点差。将团队结果作为独立原生专家参照，主方法效果使用本项目自身同生成器双臂比较。[官方专家结果与逐场审计入口](../runtime/edge-external/alpasim/accepted-team-g2-reference.json)

AlpaSim 的同卡双流先在一个实景 35 步范围内通过数值检查。两臂的相机字节、策略轨迹、控制器和物理命令及官方评估逐项相等。每臂 754 行评分输入中，只有两条运行身份列不同。两流同时执行的 GPU 峰值为 28,665 MiB，含启动和收尾的墙钟为 196.8 秒。[同卡回放证据](../runtime/edge-external/alpasim/two-lane-dsw-v1/official-evaluator-comparison.json)

## 动态分片和异场并发复核

首个 16 场 NavSafe 硬件门保留。余下 264 场已按历史回合步数分配到四个待领分片，两台节点各两个分片。每个物理卡领取当前分片下一条待处理场景，场景两臂仍依次执行。核对 280 场物理条件、事件、权重和输入身份；均衡清单只决定工作分配。原八个待领分片和汇总任务字节已经留存，记录含同 ID 恢复路径。按旧日志长度外推，约 1.08 小时的单独 16 卡门后，四个动态分片约 4.15 小时，排队时间和真实新策略的长尾另计。[均衡清单](../runtime/edge-external/navsafe/balanced-schedule.json) · [替换签名与恢复](../records/edge-cluster/edge-external-navsafe-balance-archive/receipt.json)

AlpaSim 的异场 DSW 双流包含旧并发曾分叉的 `5d794411` 和 `01d503d4`，两场拥有不同的重建资产。35 步的串行与双流逐帧相机、实际动作、控制器、物理及原生评分数值相等。独立单流回合分别 99.2、120.0 秒，双流回合分别 104.7、123.2 秒，整段启动至收尾 212.9 秒，显存峰值 29,394 MiB。回合段的 1.78 倍用总单流回合秒数除以双流最慢回合得到，适用范围为上述短程场景。[异场短程证据](../runtime/edge-external/alpasim/two-lane-dsw-mixed-v1/official-evaluator-comparison.json)

199 步配置下的异场满长门已经完成。原生 ASL 的两个有效时窗分别是 197、198 步，两臂各作 175、176 次新规划。单流和双流的相机字节、所有实际动作、控制输入输出、物理记录、原生评分表及重算官方数值一致。轮流启动两组服务的总墙钟为 792.66 秒，并行启动至两个服务组退出为 429.68 秒，实测速率比为 1.845，减少 45.8%。并行轮询显存峰值为 30,393 MiB。已在 `dlc1y655hnd6ohva` 登记 16 卡、32 个不同重建的实测门。物理门依赖原单流门及原生 RPC 核验，后续分片只有在领取时已读到物理门原生评分等价和更快的正式回执才启用双流。第一份正式 AlpaSim 分片按原单流运行，确保在另一节点完成并行性能复验期间也能取得正式覆盖。[满长计时](../runtime/edge-external/alpasim/two-lane-dsw-full-v1/comparison.json) · [满长原生评分复核](../runtime/edge-external/alpasim/two-lane-dsw-full-v1/official-evaluator-comparison.json) · [物理门队列回执](../records/edge-cluster/tasks/c4-e4-alpa-two-lane-gate-priority-v2.json)

13:47 UTC，AlpaSim 原单流 16 卡门通过。16 场每臂各有 16 个原生成功回执，首次相机、分词、历史和同步动力学完全配对，主头场均 322.82 秒、winner 场均 267.06 秒。同场初次规划中，3 场的主头与 winner 选择不同提案。NavSafe 16 卡门随后由已绑定节点领取。[AlpaSim 物理单流门](../runtime/edge-external/alpasim/paired-gate-v1/accepted.json)

原生 Evaluator 在 AlpaSim 预先冻结的 16 场中给出主头 0.755984、winner 0.615751 的 Scene Score，同场均值差为 +0.140233。责任事件分别为 1、2 个回合，At-fault Incident Distance 为 1.743661、0.788766 km。该结果描述预先冻结的硬件验收子集，覆盖正式样本的 16/875。阶段回执分列冻结门和正式动态分片，`paired_verified` 只含两臂都完成原生核验且首输入相同的场景，`single_arm_only` 单列各臂已完成数。未齐动态分片的完整回合受分片顺序、回合长度和终止决定影响，其描述性均值适用于当前可核验交集。正式区间在全量聚合时计算。重算入口为 `bash src/edge_external/external_progress.sh --score-dynamic`。[可复算阶段回执](../runtime/edge-external/paired-progress.json) · [原生 RPC 审计](../runtime/edge-external/alpasim/paired-gate-v1/native-rpc-proof.json)

NavSafe 的首轮同卡双流技术试验在 29 分钟总限结束。续测保留前次完整的串行结果，补跑同一 65 步未编辑和 144 步已编辑场的双流。两场每帧五路渲染、每次 G2 读入、规划动作、物理轨迹及各项原生指标与各自串行完全相同。含启动及退出的串行总计 1118.4 秒，同卡双流 684.1 秒，为 1.635 倍，显存峰值 35,769 MiB。16 卡门在新 NavSafe 和原生专家的科学物理门之后执行，冻结 32 个相异场景，覆盖旧、新读出及原生专家。正式分片按当前单流继续，硬件等价且更快后才允许替换未领取分片。[NavSafe 完整 DSW 双流回执](../runtime/edge-external/navsafe/two-lane-dsw-finish-v2/comparison.json) · [32 场冻结输入](../runtime/edge-external/navsafe/two-lane-physical-cases.json) · [实际硬件验证队列](../records/edge-cluster/tasks/c4-e4-navsafe-two-lane-physical-v1.json)

21:00 UTC，NavSafe 16 卡试验完整保存 32 次原生串行见证。40 分钟总限在双流服务启动时触发。双流将只复验原冻结的 32 个回合，复用已有两波串行证据及 1806.06 秒的串行墙钟下界。试验依赖 Nav 专用节点优先完成原配对的下一分片和新配对的第一分片。若双流通过整组逐项等价且总墙钟低于串行下界，才调整尚未领取的分片。已在运行的正式评测继续使用原执行入口。[冻结的 32 份串行原生证据](../runtime/edge-external/navsafe-two-lane-serial-witness.json) · [双流复验任务](../records/edge-cluster/tasks/c4-e4-navsafe-two-lane-physical-reuse-v2.json)

12 月 5 日 05:30 UTC，NavSafe 实际 16 卡双流复验通过。32 个异场的五路相机、全部读出、原生控制、物理轨迹和原生评分逐项一致。双流端到端执行为 1603.74 秒，至少 1.126 倍速度，峰值显存为 37,227 MiB。推广检查时已无符合条件的待领正式分片，现有科学回执记录原单流配置。[16 卡数值等价与耗时回执](../runtime/edge-external/navsafe/two-lane-physical-reuse-v2/accepted.json)

14:52 UTC，NavSafe 预先冻结的 16 场物理门通过，32 个回合均有原生分数，16/16 个场景通过第 0、5、8 帧的首控制输入配对。该子集的 Driving Score 为主头 50.53400、winner 51.87375，同场差 −1.33975，成功场景分别为 4、5 个。主头平均 969.2 秒、208.6 步，winner 平均 860.4 秒、223.7 步。用两臂实测耗时分别拟合固定启动成本与每步成本，按旧协议场长和门中观察的场长增幅给出两个负载情形，余 264 场估计约 8.9–10.5 个 16 卡节点小时。回合因不同策略改变长度，排队和两外域交错产生的等待另计。[NavSafe 物理门](../runtime/edge-external/navsafe/paired-gate-v1/accepted.json) · [同输入原生评分及分母](../runtime/edge-external/paired-progress.json)

15:06 UTC，AlpaSim 首次 16 卡双流试验完成 32 个串行见证回合，进入双流时遇到 PPU 显存查询拒绝逗号分隔的设备选择参数，公共队列报告失败。两边的正式单流分片仍通过原物理门各自执行。修正版用全卡查询返回的设备索引验证 16 张卡并重跑双流回合。它对两波串行测量各取实际最长的模拟回合，合计 658.65 秒，作为串行端到端耗时的严格下界；并行仍从进程启动计至全部结束。当前科学产出的原始回执和串行见证原样留存。通过硬件门的原生同图、同动作、同物理、同分数与保守提速检验后，才会重发尚未领取的分片。[恢复验证规格](../records/edge-cluster/tasks/c4-e4-alpa-two-lane-gate-recovery-v3.json)

两条 AlpaSim 正式单流分片随后各通过 54 个场景，共 108 个动态生产配对。两臂的 Scene Score 为 0.591251、0.545333，同场均值差 +0.045918，At-fault Incident Distance 为 0.758630、0.602205 km。连同预先冻结的 16 场，15:53 UTC 的可审核覆盖达到 124/875。两个节点同时开始各自的 NavSafe 正式均衡分片。双流修正版的全卡显存查询成功完成，24 个并发回合获得原生结果，余下 8 个遇到运行时端口绑定冲突。正式单流队列继续，复验已改用低于 Linux 临时端口的固定端口块，并在启动前验证全部服务端口可绑定。[同场阶段分数与分母](../runtime/edge-external/paired-progress.json) · [双流端口复验规格](../records/edge-cluster/tasks/c4-e4-alpa-two-lane-gate-port-retry-v4.json)

18:24 UTC，端口修正后的 16 卡双流门通过。32 个重建中的相机流、实际策略轨迹、控制器、物理和官方评分完全等价。双流从启动到所有进程退出为 496.15 秒，串行实际仿真两波之和至少 658.65 秒，保守比值为 1.328。峰值显存 34,190 MiB。原始四个已领取分片保留原执行记录，十二个尚未领取分片以相同场景名单、资源绑定和双流入口重发。[16 卡原生等价与吞吐回执](../runtime/edge-external/alpasim/two-lane-gate-port-retry-v3/accepted.json) · [只替换未领取分片的签名记录](../records/edge-cluster/edge-external-alpa-recovery-promotion-v4/receipt.json)

20:40 UTC，四个原 AlpaSim 正式分片共取得 216 个动态配对原生分数，另有预先冻结的 16 场，累计 232/875。动态场景中的官方 Scene Score 为主头 0.587904、winner 0.546536，同场差 +0.041368。At-fault Incident Distance 为 0.696825、0.599837 km，责任事件为 31、32 场。此批动态配对来自先完成的分片，还包括运行时间对入样的影响。[分组分母及原生分数](../runtime/edge-external/paired-progress.json)

12 月 5 日 08:38 UTC，原 AlpaSim 已有 502/875 个原生同场配对，包含预先冻结 16 场和 486 个动态生产场景。动态场景的 Scene Score 为 0.576821、0.546969，配对差 +0.029852。At-fault Incident Distance 为 0.684190、0.697368 km，责任事件为 74、65 场。阶段分数受完成顺序和运行时长影响。[动态及冻结门的实际分母](../runtime/edge-external/paired-progress.json)

12 月 5 日 10:02 UTC，提高 48 项尚未领取的 AlpaSim 原生 RPC 审计及汇总任务的 CPU 优先级。公共队列此前仍为同级待领 GPU 任务保留一份完整 CPU 配额，使已经有原生仿真输出的审计在有空闲 CPU 时继续排队。变更后首项原生审计已与 NavSafe 16 卡正式分片在同节点并行。所有 GPU 队列、审计资源、依赖、场景和评测入口均照原登记执行。[CPU 排程变更及原任务签名](../runtime/edge-external/alpa-native-cpu-priority-v1.json)

按 12 月 5 日用户调整，AlpaSim 的 40 个待领 GPU 定义全部暂停并逐项保留。暂停时两个节点均在跑 NavSafe。原 AlpaSim 组合保留 715/875 场同场真实闭环及 1430 次原生八点 RPC，缺少原分片 10、12、14 共 160 场。已完成动态 699 场的 Scene Score 为 0.582353、0.547703，同场差 +0.034650。At-fault Incident Distance 为 0.765997、0.716375 km，责任事件 96、91 场。局部双臂和无门的正式场景尚未开始，单卡真实回执已经封存。恢复按原任务 ID 和签名使用现有输入，保持本次暂停取得的原生结果。NavSafe 已完成的专家回执独立于暂停的 AlpaSim 余额。[暂停与逐个任务恢复签名](../runtime/edge-external/alpa-user-pause-v1.json) · [原生分数、名册、RPC与恢复入口](../runtime/edge-external/alpa-paused-evidence-v1.json)

## 局部连续轨迹的源冻结补充比较

对照采用源正式分支冻结的 `behavior-pull-e80-r400` 与 `hard-behavior`。两者使用相同 G2 骨干、同一套 64 条提案、两项源分数和三个 DrivoR 直接头的共同锚点。连续读出采用 ε=.008、4 米近邻与既定有界拉动，源选硬读出采用 ε=.0025。该比较度量两种冻结规则的整体外域差异。两组名称、参数、依赖与原始源评价都在外域运行前写入锁定记录，外域评测沿用上述物理、真实相机和原生评分。源域正式 v2 分别为 92.56825、91.70122。[源身份及参数](../runtime/edge-external/local-consensus-actors.json)

新对照的单卡在线链已在两域验收。AlpaSim 的两臂各执行 13 次实际规划，首决策 22 幅相机和打包观测逐项相等，两臂发出的实际首轨迹不同，原生八点回执最大误差为 3.815×10⁻⁶。NavSafe 两臂各执行 7 次规划，第 0、5、8 帧的输入身份完全对齐，真实首轨迹也发生变化。25 个队列工作持续追踪完整 NavSafe 280 与 AlpaSim 875，工程回合独立保留。此补充比较的节点优先级低于已在执行的两外域主配对。[AlpaSim 原生八点验收](../runtime/edge-external/alpasim/local-consensus/dsw-v2/native-rpc-proof.json) · [NavSafe 原生动作核验](../runtime/edge-external/navsafe/local-consensus/dsw-v2/accepted.json) · [完整场景及任务签名](../runtime/edge-external/local-consensus-campaign.json)

AlpaSim 新物理门按现有排序等待原有两套外域主配对的全量汇总及四个 corrected-heading HUGSIM 比较。NavSafe 新物理门优先由 `dlch36bkb1sl1c3u` 领取，优先级为 −18，由已通过的单卡真闭环和封存清单放行。新分片依赖自己的物理门。已有两套 NavSafe 主配对的未领取分片已改签，科学输入、优先保持的节点分工和原生评分继续复用。另一节点先承接关键 HUGSIM 比较，再接对应的 NavSafe 分片。原始任务字节和签名归档。[局部读出原排程](../runtime/edge-external/local-consensus-priority.json) · [当前 NavSafe 放行及任务签名](../runtime/edge-external/navsafe-priority.json)

独立原生 G2 专家使用一个冻结骨干的原始轨迹样本，取相同四秒、每半秒一个位姿的控制输入。单卡真实回合已运行 7 次决策，专家与两个原主臂、两个新局部读出臂在第 0、5、8 帧的首控制输入逐项一致。专家独立占用 16 卡物理门和 264 个余额场景，最终针对同一 280 场比较两个新臂及原生专家。原 teacher 补充比较复用这份专家回执，继续以原优先级执行 teacher 单臂。正式对比报告给出主头是否超过 50，以及相对两项对照的同场均值差是否均达到 3 分。[专家单卡真闭环证明](../runtime/edge-external/navsafe/expert-matched-dsw-proof.json) · [专家独立场景及任务](../runtime/edge-external/navsafe-expert-matched-campaign.json) · [附加 teacher 面板的专家复用](../records/edge-cluster/edge-external-navsafe-expert-reuse-archive/receipt.json)

局部读出的 AlpaSim 任务复用已验证的 16 卡双流服务和监控方式。局部读出先完成自己的单流物理门及逐回合原生 RPC 验收，再复用这些串行记录检验同一读出并发后的原生动作、画面、控制、物理及评分。每个正式分片只在领取时已有这份独立等价与加速回执才启用双流，否则保持原单流。场景、动作和评分冻结均记录在原队列清单。[局部AlpaSim实际分片及双流验证队列](../runtime/edge-external/local-alpasim-lanes.json)

## 已成组回合的原生诊断

23:30 UTC，原 NavSafe-∞ 主比较已完成全部 280 场。两臂各有 280 个有效原生分数和同场初始输入。原主头的 Driving Score 为 60.51816，同生成器 64 选优为 62.93135。同场差为 −2.41320，95% 区间为 [−5.10409, +0.00942]，按 43 个源录制进行成簇自助抽样。原主头和 64 选优分别有 133、138 场原生成功，102、95 场终止于越界，42、44 场终止于责任接触。此结果登记原冻结主头的完成成绩，局部连续读出与原生专家继续独立跑同一 280 场。[原生全量结果与逐场配对签名](../runtime/edge-external/navsafe/paired-aggregate-v1/complete.json) · [280 场同场原生分数](../runtime/edge-external/navsafe/paired-aggregate-v1/paired-scenes.csv)

全量 280 场按原生 Driving Score 的乘积做算术分解，路线完成率项贡献 −2.18545，违规乘数项贡献 −0.22775，其余约 +0.00001 为原生字段四舍五入的残差。59 场主头更高、83 场更低、138 场持平。117 场两臂均正常到达，85 场两臂均驶出可行驶区。10 场主头责任接触且 winner 到达，反向出现 6 场。[场景级分解、原生值和事件转移](../runtime/edge-external/paired-decomposition.json)

全量 280 场中有 105 场在逐帧相同的回放前缀结束时，第 8 帧已出现真实 LQR 指令差异。例 `0027991369e05ab2` 的转向为 −.063 与 −.051，加速指令为 .419 与 .404，原生执行记录中的下一自车位姿也分叉。诊断保留相同输入签名、两条路点、原生控制日志位置和真实执行状态。控制日志保留三位小数。该分叉证据适用于同一回放前缀交棒后的实际控制，终局差异仍为完整场景闭环的效果。[逐场真动作和物理结果](../runtime/edge-external/paired-decomposition.json)

20:42 UTC 的 AlpaSim 诊断覆盖 232 个完整组场景。逐场从 ASL 解码第一次不一致的八点原生回传，最大逐轴误差 3.052×10⁻⁵。69 场在首次闭环请求即发出不同轨迹，余下 163 场在后续请求首次发出不同轨迹。100 场两臂均无越界或接触，63 场两臂发生其他接触，20 场主头无越界或接触而 winner 发生其他接触，反向出现 3 场。两臂各有 3 场责任碰撞，而配对臂无越界或接触。上述事件类别按固定的原生事件字段顺序归纳。[AlpaSim 完整组原生事件和首次不同回传](../runtime/edge-external/paired-decomposition.json)

同一个 NavSafe 工程场景 `0027991369e05ab2` 也核验了新局部读出、硬读出和原生专家的真实共同前缀。三者的前 8 帧自车轨迹一致，第 8 帧的相机、分词与输入状态签名一致，LQR 的首个转向指令分别为 −.060、−.053、−.081，加速指令为 .427、.351、.400。接下来的自车速度分别为 2.6143、2.5914、2.6064 m/s。三条固定策略因此确实在同一真实观测和自车状态下产生不同物理控制。该限步工程回合只核验执行入口和首次控制差异。[三臂共同前缀的真动作回执](../runtime/edge-external/navsafe/local-common-prefix-dsw.json)

新读出与同输入原生专家各完成预先冻结的 16 场硬件门。连续读出、源选硬读出和原生 G2 专家的原生 Driving Score 分别为 50.22500、57.71419、58.49950。连续读出相对硬读出为 −7.48919 分，路线完成项为 −8.00964 分，违规乘数项为 +0.52009 分。源选硬读出相对原 64 选优为 +5.84044，同场相对原生专家为 −0.78531。三个正式 280 场队列独立保留，整组齐全后再汇报正式差值和区间。[16 场同输入与原生分数](../runtime/edge-external/navsafe/source-hard-original64-expert-v1/prespecified-gate/complete.json) · [逐场原生分解](../runtime/edge-external/navsafe/local-native-decomposition.json)

局部读出在 Nav 专用节点的首个正式分片得到 65 个完整配对和 1 个连续读出单臂。剩余场景 `18b5995484435fbe` 的硬读出已真实渲染到第 1067 帧，触发 3600 秒执行时间上限。续跑时一张卡补该场硬读出，墙钟上限为 5400 秒。其他 15 张卡同时执行原有第一组原生专家。已有 131 个原生回执全部逐项保留，场景清单、1200 帧、控制器和分数保持冻结。原始超时仍有独立回执。[首分片原生结果与续跑签名](../runtime/edge-external/navsafe-shard-resume-v1.json)

12 月 5 日 01:34 UTC，首个完整动态分片 `02` 原生验收 66/66 场。两种冻结局部读出对应的 Driving Score 为连续 64.60747、源选硬 62.48952，同场差 +2.11795，22 场更高、10 场更低、34 场持平。算术差分中的路线完成项为 +2.12490，违规乘数项为 −0.00711，57 场第 8 帧的首个闭环动作起出现实际控制差异。该分片的描述性统计按原设分组保留，局部读出的正式结论按锁定的全部 280 场计算。[同场验证和分母](../runtime/edge-external/navsafe/local-native-progress.json) · [配对原生诊断](../runtime/edge-external/navsafe/local-native-decomposition.json)

12 月 5 日 05:04 UTC，局部连续读出与源选硬读出全量验收 280/280，两臂均有 280 个有效原生分数。Driving Score 分别为 60.66749、61.74613，同场差 −1.07864，按 43 个源录制成簇的 95% 区间为 [−3.30847, +1.21157]。原生成功为 129、135 场，责任碰撞为 44、38 场。路线完成项 −0.74323，违规乘数项 −0.33561。68 场连续读出更高，72 场更低，140 场持平。232 场从具有相同初始观测的首个闭环计划起发出不同 LQR 指令。源选硬读出相对原 64 选优为 −1.18522，95% 区间 [−3.74694, +1.38189]，相对原主头为 +1.22797，95% 区间 [−0.23352, +2.80467]。原生专家独立对照此时覆盖 148/280 个匹配场景，正式三臂结论等待完整配对。正式公共队列汇总与独立原生重读逐字节一致。[局部完整原生汇总](../runtime/edge-external/navsafe/local-consensus/paired-aggregate-v1/complete.json) · [原 64 全量配对](../runtime/edge-external/navsafe/source-hard-original64-expert-v1/original64-complete.json) · [全量原生诊断](../runtime/edge-external/navsafe/local-native-decomposition.json)

12 月 5 日 06:59 UTC，原生专家有 279/280 个匹配原生回合。最后的 `9eb1dcda60165ae3` 已实际渲染到第 1002 帧，随后触发墙钟上限。续跑使用下一份尚未领取的原 AlpaSim 分片 `06` 所在的 16 卡节点，同时使用一张卡恢复专家，另 15 张卡每卡两路承接原 AlpaSim 冻结场景。两个评测从各自的真实输入、物理和原生指标独立验收，AlpaSim 继续同场 RPC 验证，NavSafe 专家汇总在原生场景回执齐全时独立放行。[正式队列修复及保留的结果签名](../runtime/edge-external/navsafe-expert-tail-recovery-v1.json)

12 月 5 日 08:36 UTC，原生专家完成 280/280 个同初态、原生有效配对，Driving Score 为 64.73985。相对专家，连续读出为 −4.07235，按 43 个录制聚类的 95% 区间为 [−7.71352, −0.01192]。源选硬读出为 −2.99371，区间为 [−6.06142, +0.56179]。专家原生成功 137 场，责任碰撞 50 场，越界终止 84 场，达到时窗预算 1 场。连续读出超过 50 分，相对两项预定强对照的差值均低于 +3 分。[原生专家与两种局部读出全量配对](../runtime/edge-external/navsafe/local-consensus-native-expert-v1/complete.json) · [源选硬、原 64 及原生专家全部同场比较](../runtime/edge-external/navsafe/source-hard-original64-expert-v1/full/complete.json)

## 第一次真实重规划的单次干预

从预先冻结的 16 场门中，分别选取一条未编辑和一条已编辑回合。候选须在第 8 帧出现实际 LQR 指令差异，再按两臂最长原生回合步数升序选取。DSW 重新运行源选硬读出，两场完整的策略轨迹、动力学和分数逐位复现 DLC。三条处理在第 8 帧之前共享真实相机和物理前缀，在第 8 帧使用相同相机、自车状态、提案和边车分数，仅把当次读出切为源选硬 ε=.0025、同 ε=.008 硬读出或已冻结 ε=.008 门内插值。原 LQR 跟踪该计划半秒。三臂从第 13 帧起均继续执行源选硬读出至原生终止。位置变化按共同观测时窗累计达到 0.1 m 的时长计。[预冻结场景与处理](../runtime/edge-external/navsafe/one-replan-intervention-v1/plan.json) · [三臂实时物理和评分](../runtime/edge-external/navsafe/one-replan-intervention-v1/comparison.json)

未编辑场 `0027991369e05ab2` 的三臂 Driving Score 为 20.819、20.140、20.052，首次越界依次为第 55、54、53 帧。仅改变 ε 使路线完成率下降 0.77 个百分点。相同 ε 下插值的完成率相等，Driving Score 再降 0.088。插值首条控制的归一化转向从 −.051204 变为 −.060015，物理位置变化累计 2.9 秒，速度目标平均绝对误差从 0.959 增至 0.989 m/s。

已编辑场 `67eb77e9004a503f` 的两个硬读出选中完全相同的轨迹，实测控制和回合逐位一致。同 ε 的插值使归一化转向从 −.064237 变为 −.044558，物理位置变化累计 6.8 秒，绝对速度变化达到 0.1 m/s 的累计时间为 4.5 秒。首次越界从第 128 帧延至 130 帧，最大路线偏差从 21.84 降至 20.02 m，平均速度目标绝对误差从 0.890 增至 0.937 m/s。三臂路线完成率相同，原生 Driving Score 均为 100。客观可归因的是以上两个共同状态的单次动作和后续物理变化，280 场的平均效果由全量固定策略比较给出。[配对事件字段、物理变化阈值及原生输出路径](../runtime/edge-external/navsafe/one-replan-intervention-v1/comparison.json)

## HUGSIM 无门读出的固定外域复验

12 月 5 日 07:32 UTC 封存同一隔离部署插件和原场景名册。登记早于该读出的 NavSafe 或 AlpaSim 结果，晚于原 NavSafe 结果、源 TUNE 和航向修正 HUGSIM 的 436 场结果。HUGSIM 原生 HD-Score 为 0.412893。延用同一骨干、冻结四组头部权重、两项 ε=.008 接受条件，并始终向 DrivoR 锚点插值三分之一。NavSafe 只增加该读出的 280 个原生回合，与已运行的门内和硬读出、原主头和原 64 选优、原生 G2 专家按同场同初态配对。AlpaSim 只增加同一读出的一份 875 场，以两组既有同场原生动作作为对照。新外域无训练、阈值调整或场景选择。[冻结的 HUG 部署与源域证据](../runtime/edge-external/ungated-actor.json) · [两域固定全量名册](../runtime/edge-external/ungated-populations.json)

单卡真实输入验证已完成。NavSafe 工程回合执行 7 次规划，其中 5 次在接管后，前 0、5、8 帧完整因果输入与已有正式场景一致。AlpaSim 工程复验首次输入的六相机 22 幅图像、时间、运动与导航完全对齐，实际执行 13 次规划，原生八点回传最大逐轴误差为 3.815×10⁻⁶。NavSafe 以既有 16 场正式门和四个 66 场均衡分片优先进入队列。AlpaSim 已签一份 875 场单臂评测，在两组既有正式比较后执行。新物理分支每个案例只有一个新增读出，基线原生回执直接入表。[NavSafe 真实接管轨迹](../runtime/edge-external/navsafe/ungated/dsw-v1/accepted.json) · [AlpaSim 同输入及原生 RPC](../runtime/edge-external/alpasim/ungated/dsw-v1/matched-input-dsw.json) · [两域分片及正式队列](../runtime/edge-external/ungated-campaign.json)

12 月 5 日 09:27 UTC，无门 NavSafe 的 16 场物理门全部取得有效 Driving Score，首次闭环输入与五个既有读出逐场相同。该冻结子集上无门读出为 50.31781，和门内连续读出的同场差为 +0.09281，和源选硬读出、原 64 选优、原生 G2 专家的同场差分别为 −7.39638、−1.55594、−8.18169。四个 66 场分片继续提供全量估计。[冻结 16 场原生分数与五项对照](../runtime/edge-external/navsafe/ungated/matched-gate/complete.json)

监督暂停时，A 已领取的无门分片 `02` 继续自然结束。A 尚未领取的 11 项 NavSafe GPU 任务改签到 `dlch36bkb1sl1c3u`，包括无门分片 `03` 和既有较低优先级的同口径补充对照。A 的后续卡时用于 HUGSIM 与源域工作。[原任务与新绑定签名](../runtime/edge-external/navsafe-one-node-v1.json) · [无门逐组场景覆盖](../runtime/edge-external/ungated-live-progress.json)

12 月 5 日 12:23 UTC，冻结物理门 16 场与三个 66 场生产分片均已完整原生配对，覆盖 214/280。无门读出在分片 `00`、`01`、`02` 的同场均值分别为 58.37356、56.61177、62.81364，较原生 G2 专家分别低 13.61465、4.20359、3.87270。正式全量以及按来源记录重采样的区间待余下 66 场齐备。[无门逐组可复算回执](../runtime/edge-external/ungated-live-progress.json)

12 月 5 日 13:26 UTC，280 场全部通过原生评分和第 0、5、8 帧同输入校验。无门 Driving Score 为 59.74489，原生成功 126 场。相对原 64 选优低 3.18646，43 个来源录制的配对 95% 区间为 [−5.65764, −0.67833]。相对同 G2 原生专家低 4.99495，区间为 [−8.32106, −1.28092]。相对同组门内读出低 0.92260，区间为 [−2.76047, +0.67717]。[原生分数、同场差和区间](../runtime/edge-external/navsafe/ungated/matched-full/complete.json)

逐场原生 Driving Score 按路线完成与违规因子的乘积对称分解。无门比原 64 选优的路线完成贡献为 −3.45574，违规因子贡献为 +0.26942；比原生专家分别为 −5.55775、+0.56290。舍入残差均小于 0.00015。无门驶出可行驶区终止 106 场，两参照为 95、84，同场差 +3.93 和 +7.86 个百分点。责任碰撞终止 41 场，两参照为 44、50。原生成功 126 场，两参照为 138、137。按 105 个重建片段做配对重采样，Driving Score 两项区间分别为 [−5.60, −0.80] 和 [−8.43, −1.59]。该分解描述完整回合间的差异。上文两个共同前缀的单次动作替换为独立的因果实验。[原生逐场分解、43录制与105重建区间、编辑分层](../runtime/edge-external/navsafe/ungated/matched-full/native-score-decomposition.json)

同一 280 场另保留一项 SimScale 来源教师的条件评测。三个自训参考头使用完全相同的 5,120 个真实 TRAIN 样本和 2,048 个源偏移输入。只有由 GTRS 离线目标训练的 G2 读出通过完整 NAVTEST v2 及实时渲染门后，原样进入正式 NavSafe。[源实验和公开版本](edge-external-gtrs-source.md) · [已签名的条件队列](../runtime/edge-external/gtrs-teacher/matched-students/navsafe-queue.json)

阶段 B `v2-e80-a50` 的同一组 G2 权重、v2 单列打分、ε=.008 与 α=.50，在同一 12,146 预测上为 94.14178/92.74648，在航向修正 HUGSIM 436 场为 0.422106。真实 NavSafe 单卡门和 16 卡门都已通过。15:18 UTC，预先冻结的 16 场都取得原生分数，阶段 B Driving Score 为 49.15950，较同场原 64 低 2.71425，较原生 G2 专家低 9.34000。四个生产分片继续补足全量。GTRS 作为独立合格候选留在 A 节点，阶段 B 使用 B 节点，当前阶段双份闭环各只新增一臂。[阶段 B 身份](../runtime/edge-external/navsafe/registered-transfer/target-v2-e80-a50/B-eligible.json) · [16 场配对门](../runtime/edge-external/navsafe/registered-transfer/target-v2-e80-a50/matched-gate/complete.json) · [GTRS 完整 NAVSIM](edge-external-gtrs-full.md)
