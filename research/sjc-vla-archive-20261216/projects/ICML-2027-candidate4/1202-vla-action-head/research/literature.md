# 同一对动作何时应换一个选择？

2026-12-02 阶段一研究调研。本文记录可复核的先例、技术假设和可证伪的实验设计。下文数字来自标注的作者或团队报告，本次调研没有训练和终评成绩。

## 研究判断

优先检验**场景变化能否教会新动作头改变它对同一对连续轨迹的选择**。选取不同训练行程中、当前自车动力学和导航指令接近的两个时刻，将两条可执行的自车坐标系轨迹分别放进这两个时刻的官方仿真。四个结果回答一个实际问题：哪些场景中选择 A 的好处会消失，甚至改选 B 才更好？仅在训练时看这四个结果。部署时，动作头只接收当前场景的驾驶 VLM 表征和允许的当前/历史自车条件。

这个设计有两道需要实测的门。第一道是匹配之后有没有足够多的**有代价的反转**，以及它们能否由当前观测预测。第二道是用相同四格标签、候选、参数量和训练预算，与每个场景各自正常排序的头相比，实际提交的轨迹是否更好。固定词表驾驶器早已让相同动作在许多场景上接受评分，因此四格本身几乎总能在稠密监督中找到。跨语境的正反排序、跨场景配对诊断以及用局部难例训练驾驶评分器均有直接先例。值得作为新证据的是训练信号带来的**实际决策增益及其边界**。[Hydra-MDP](https://arxiv.org/abs/2406.06978) · [DriveSuprim 计分生成](https://github.com/William-Yao-2000/DriveSuprim/blob/main/docs/score_generation.md) · [BPS §1、3](https://arxiv.org/html/2610.04328v1) · [SADrive §4](https://arxiv.org/html/2611.35809v1)

第二条候选检验**一条轨迹的早段还留下哪些可执行后续**。条件分支、共享前缀和可恢复控制有几十年的先例。能做的小实验，是给同一前缀接上有限种已知、可跟踪的后续，并测试这些监督能否改善新生成头的第一段和完整轨迹。这条线需要更多仿真，四秒日志回放也无法观测真正的其他车辆反应，故保留为备选。[早期可行性规划](https://dspace.mit.edu/entities/publication/ab3244d2-a167-490e-b72c-598e43ae1aa5) · [学习行为模型的树形策略规划](https://arxiv.org/abs/2301.11902)

## 已做到哪里

| 先例 | 作者实际做的工作 | 本项目必须回答的问题 |
|---|---|---|
| [Hydra-MDP](https://arxiv.org/abs/2406.06978)、[GTRS](https://arxiv.org/abs/2506.06664)、[DrivoR](https://arxiv.org/abs/2601.05083) | 固定词表多目标蒸馏、稠密候选训练与小候选集评分、相同多视角场景表征上的轨迹生成与评分。DriveSuprim 的脚本还直接对每个场景的固定词表打规则分。[实现](https://github.com/William-Yao-2000/DriveSuprim/blob/main/docs/score_generation.md) | 逐场普通监督已包含跨场信息。是否能在完全相同的数据上，持续改善最终选择？ |
| [DiffusionDrive](https://github.com/hustvl/DiffusionDrive)、[DiffusionDriveV2](https://arxiv.org/abs/2512.07745)、[FlowR2A](https://arxiv.org/abs/2606.24231) | 分别涵盖锚点截断扩散、同锚点内的 GRPO 优势与跨锚点优化、由密集轨迹–奖励数据学习可控动作分布。 | “同一情境的相对优势”“奖励条件生成”和“新多模态头”都不能独立作为创新。需保留共享生成器和真实选中动作的对照。 |
| [DriveSTA](https://arxiv.org/abs/2611.27515)、[DiffRefiner](https://arxiv.org/abs/2511.17150)、[TOAD](https://arxiv.org/html/2606.07170v1) | DriveSTA 在训练场景对平滑变形的记录轨迹仿真，用高质量替代轨迹训练候选与残差，另训评分器。DiffRefiner 在场景语义条件下粗到细优化。TOAD 从已有提案出发，用学习到的连续轨迹评分器做测试时 CEM 搜索。 | 若新头生成连续改动，至少比较等提案或等打分调用数的局部采样选优，以及在同一训练库上蒸馏最优替代。预算缩小的实现应如实称同架构对照。 |
| [Designing Versatile Samples](https://arxiv.org/abs/2609.01799)、[DA-WAM](https://github.com/LeapWM/da-wam)、[NegWAM](https://arxiv.org/abs/2611.08111) | 前者把轨迹朝路界或前车偏移，增加决策边界附近的样本。DA-WAM 对场景内的近形状、大分差动作做反事实硬对挖掘、安全损失和排序。NegWAM 把近专家但危险的动作作为排斥样本。 | 最接近的驾驶对照是相同难例频率和相同四格真值的**场景内训练**。对照应获得相同碰撞/出界分项，避免把额外安全标注归功于匹配。 |
| [SafeDrive](https://arxiv.org/abs/2602.18887)、[RiSE-Drive](https://arxiv.org/abs/2611.13790)、[World4Scorer](https://github.com/World4Scorer/World4Scorer) | 分别学习按参与者和时间步的碰撞/可行驶区域风险、候选条件未来的尾部及扰动风险、所有候选的行动后果与评分。World4Scorer 还加入惯性重排。 | 单个确定性日志未来只给一个结果。一对自然场景的偏好反转不会自动给出事故概率或 CVaR。如主张尾部，须说明抽样分布、独立场景支持和稀有事件不确定性。 |
| [SADrive §4.2–4.3](https://arxiv.org/html/2611.35809v1)、[CoLT-Drive](https://arxiv.org/abs/2609.00242)、[CausalDriveBench](https://arxiv.org/abs/2609.32157) | SADrive 在匹配路况与跨路况样本上比较真实/预测的纵横向动作反应差，并报告一对两端必须都对的准确率。CoLT-Drive 在固定场景插入稀有物体并判断可接受元动作。CausalDriveBench 对规定的场景修改给出替代轨迹并测规划输出。 | 跨场配对、两端都预测正确和环境改变驾驶行为已有先例。本文假设针对同两条具体轨迹在两个训练缓存中的四个可执行结果，并要求部署策略在独立数据上得分。自然场景之差混合交通、道路与成像的变化。 |
| [MindDrive 官方仓库 CounterFactual-Drive](https://github.com/lilin96/CounterFactual-Drive)、[CF-VLA](https://arxiv.org/abs/2512.24426)、[DriveTDPA](https://www.mdpi.com/2079-9292/15/11/2378) | 第一项将连续轨迹奖励传回离散语言决策，并用动作专家解码。第二项以反事实自省改进语言推理与驾驶规划。第三项在场景内采样并比较轨迹–决策偏好。 | 无须重做语言推理生成。以新动作头的真实轨迹区分环境条件化的效应，设置场景内排序强基线。 |
| [语言模型中的情境偏好](https://proceedings.neurips.cc/paper_files/paper/2024/hash/82acbbc04435f6c1e7f656b1cbe4ad82-Abstract-Conference.html)、[Bidirectional Preference Synthesis](https://arxiv.org/html/2610.04328v1)、[Winoground](https://arxiv.org/abs/2204.03162) | BPS 在原始提示下训练“输出 A 优于 B”，又在合成提示下以普通 DPO 训练同两种输出顺序相反；Winoground 用两图与两描述共同检测跨情境配对。 | 一般机器学习层面的双向偏好与反转构造已有直接先例。BPS 式两条普通偏好损失是必要对照。本文新增的检验只覆盖可执行驾驶动作与连续仿真结果。 |
| [Grounding Driving VLA via Inverse Kinematics](https://arxiv.org/abs/2605.21061)、[场景与 ego 双分支](https://arxiv.org/abs/2511.13079)、[Driving on Memory](https://arxiv.org/abs/2608.31029) | 障碍物插入、分离 ego/视觉决策和同地点历史感知替换均已用于研究 ego 捷径与地图记忆。 | 动力学匹配留有残差。即使视觉有效，也可能主要在读道路几何和地点。通过 ego-only、错配历史表征、固定道路类型的测试区分可支持的结论。 |

### 公开成绩的可比范围

下表只记作者公开结果和其评测口径。各论文使用的输入、数据量、候选数和训练预算不同。新动作头应把同一 VLM 下的同预算对照和外部参考单列。

| 模型 | v1 NAVTEST PDMS | v2 NAVTEST 单阶段 ePDMS | NAVHARD 两阶段 ePDMS | 来源和条件 |
|---|---:|---:|---:|---|
| DiffusionDrive | 88.1 | — | — | 作者发布的 ResNet-34 版本。[项目](https://github.com/hustvl/DiffusionDrive) |
| DrivoR | 93.1 | — | 48.3 | 作者表中训练数据 Train 85k，两套评测对应各自模型；同库还列有更多训练数据的版本。[模型表](https://github.com/valeoai/DrivoR) |
| TOAD | 94.7 | — | 56.3 | 测试时连续轨迹搜索，指标与额外推理代价应一并看。[论文](https://arxiv.org/html/2606.07170v1) |
| DriveFuture | 90.7 | 89.9 | 55.5 | 三项在同一作者摘要按 split 分列，说明两种 v2 得分不能互换。[论文](https://arxiv.org/abs/2605.09701) |
| World4Scorer | 94.0 | 91.4 / 93.0 | — | Navtest 的两数分别是作者报告的原生 scorer 与增加惯性重排，模型生成 64 个候选。[官方实现与结果](https://github.com/World4Scorer/World4Scorer) |

NAVSIM v1 对记录背景运动执行自车跟踪仿真。v2 单阶段包含扩展舒适性等新分项，NAVHARD 计算初始场景及多个后续起点的分数并按官方规则聚合。v2 的 human-filter 曾修正，应封存 devkit 提交、数据清单、邻帧 EC 计算方式、归一化、完整失败项和尺度。目标分别为 **93、90.7、45**，过其中一项即满足用户的分数目标。写论文时，过线与超过强对照是两个需要分别报告的结果。[官方协议](https://github.com/autonomousvision/navsim/blob/main/docs/metrics.md) · [修正历史](https://github.com/autonomousvision/navsim/issues/151) · [官方 NAVHARD 榜](https://agc2025-e2e-driving-navhard.hf.space/) · [v1.1 与榜单入口](https://github.com/autonomousvision/navsim/tree/v1.1)

## 与团队三个项目的边界

| 项目 | 核心对象与已有结论 | 本轮处理 |
|---|---|---|
| ReCogDrive 的 R²-VLA，用户说明已投 CVPR 2027 | 冻结 VLM 与动作头，用失败轨迹和 GT 反向修复中间表征，聚类修复量得到算子库，预览、路由后仍由原头生成。稿件摘要给出 PDMS 90.48→92.76、ePDMS 86.30→91.04。[原摘要](../../../ReCogDrive/1113-overleaf-paper/repo/sec/0_abstract.tex) | 从已有驾驶 VLM 的原始公开路径接出可训练新头。表征修复算子、预览路由、依赖它们的训练标签和测试失败名单均有明确前作归属。若以 ePDMS 90.7 达标，仍如实列出前作 91.04 及协议差异。 |
| ICML2027-Research | 对同一组候选在共享/私有交通隐变量与多种交通干预下的成败，研究何时能跨动作逻辑补标签或证明赢家。节省标注查询的幅度未同幅转成选择器稳定受益。[论文源码](../../../ICML2027-Research/1201-blind-review/paper/study.tex) · [定稿证据](../../../ICML2027-Research/1201-blind-review/paper/sections/abstract-results.tex) | 四格采用真实仿真测值，不做逻辑传播。将预算花在真实执行分是否改善；监督算量作为成本呈现。 |
| ICML-Drive-Composition | 已交换监督/强化两头的路径、4 秒总行程、归一化时序；计划内包含 BB−BA−AB+AA，后续扩至八格。终稿还检验保持行程的单头重定时与 HUGSIM 控制器影响。[原方案](../../../ICML-Drive-Composition/1202-factorial-policy/PLAN.md) · [定稿摘要](../../../ICML-Drive-Composition/1202-factorial-policy/paper/sections/abstract.tex) | 空间–时间混合差分、单头节奏校正和“改善帧间 EC”的机制均属有竞争先例。用简单局部改速、单头重定时、原生 IL 作对照，并给碰撞/出界/进度的独立变化。 |

## 方向一　两场景中同一动作对的效用变化

### 如何构造能解释的训练标签

1. 先按完整录制会话划分可训练、开发与最终评估，保留固定训练内无泄漏诊断集。以导航命令、起步速度、加速度、转率或上一段可用轨迹的曲率对不同训练会话匹配，匹配规则只用当前及过去输入。记录匹配前后差异、阈值、未匹配比例以及各场景/动作重复次数。展示按真分筛选前的自然比例。数据不足时可以保留未配对样本供主绝对损失学习。
2. 选两条相同的 ego-frame 候选 A、B，对两个场景 s、t 分别按官方协议独立算 Y(s,A)、Y(s,B)、Y(t,A)、Y(t,B)。锚点/头/种子 ID 相同不足以证明物理动作相同。保留同一采样时序的全轨迹张量哈希、初速/航向相容性和控制跟踪误差。若实际使用场景专属解码或相对 native 的编辑，只能声称“相同编辑算子在不同场景回报不同”，另外做严格共用轨迹的子实验。轨迹组与锚点类别均留出一部分，检验是否只记住候选 ID。
3. 定义每场优势 Δs=Y(s,A)−Y(s,B) 及四格差 D=Δs−Δt。另定义有实际差距的翻转为 Δs>ε 且 Δt<−ε，或相反。ε、归一化和并列回退在 TRAIN/开发集锁定，报告 ε=0 与预定实用余量的敏感性。乘法安全项归零、轨迹形状和 progress 分母可能制造或抹去效果。各轨迹保持相同官方参考与归一化，区分 NC、DAC 等硬项和软项贡献，不从批内竞争或人为补齐 EC 造出分差。[官方评分入口](https://github.com/autonomousvision/navsim/blob/main/navsim/evaluate/pdm_score.py)
4. 一对等权场景如果要求两场都采取同一个 A/B 选择，与每场挑真值最优的差距下限恰为反转时的 min(|Δs|, |Δt|)/2；同号时为零。这是“同选一条动作”在这两场的精确机会量，近似动力学匹配仍允许 ego-only 策略根据细小状态差作不同选择。公布所有匹配场景的机会分布、覆盖的录制会话和反转承担的总机会，避免只挑翻转后将其发生率或收益外推。

### 新动作头和同预算对照

新头可由少量可学习轨迹查询、与已有驾驶 VLM 输出的交叉注意力以及连续轨迹解码器组成，每次为当前场景生成 K 条带分数的轨迹，提交一条。可在动作空间中构造训练输入及真分标签。使用产生候选的回归/覆盖损失和普通单场优势或分项损失锚定；增加“两个场景的预测优势之差接近 D”的训练项。外部轨迹可走相同动作编码器进行训练，但需在本头自产候选上用训练场景真分复核分布偏移。若实际只实现打分重排、原模型产生全部轨迹，应称之为候选选择器阶段，不能当作生成动作头已经完成。

对平方损失，若 e_s 是场景优势估计误差，该额外项正好是 (e_s−e_t)²。它消掉动作对的共同偏置，仍需原始优势确定基准；所有训练标签未增加任何信息。随机独立配对也会惩罚误差方差。模型只有在正确的配对关系比困难样本的重复曝光更有用时，才能支持“跨场监督”解释。用 Huber 变体时相同的零空间问题仍存在。有差而未反转的样本也应保留，避免把连续效用变化混同为二分类。

| 对照 | 与提案严格共享 | 验证什么 |
|---|---|---|
| 普通分项/总分头和场景内排序 | 完全相同的四格、模型容量、候选与难例权重，四格逐格训练，两场各自作 A/B 排序 | 单纯利用绝对真分及困难候选是否已经足够。[DA-WAM](https://github.com/LeapWM/da-wam) |
| 双向偏好同样本分解 | 同一批有翻转、平局、无翻转样本；每场独立训练一次 A/B 符号或有符号连续差，采样次数相等 | 直接对标 BPS 式双向数据，不因难场景/正反平衡重复曝光削弱基线。[BPS](https://arxiv.org/html/2610.04328v1) |
| 保持场景出现次数的打乱配对 | 场内真分永远不改；同一动作对、动力学分层和困难度层内重配另一场，保持每场权重 | 如果保留约相同翻转率和标签分布后增益不变，配对本身的机制缺乏支持。报告可满足这些约束的样本比例。 |
| 去视觉、错配场景、无匹配 | 维持相同自车状态和协议；在匹配层内置换 VLM 表征，保留真实场景完整计分 | 区分自车捷径、地点/道路信息与相对环境反应。若特征已经混有 ego 或命令，置换会同时改这些量，应优先置换纯视觉输入并标明实际范围。 |
| 连续局部改进与无学习参照 | 同一上游 VLM、相同最初候选、相同最大 scorer 调用、部署端无真值，固定标签与墙钟二者记账 | 与同预算局部 CEM/扰动+评分、最优局部动作蒸馏相比，检验是否仅因多搜了几次；同一个可执行候选集可报告 oracle 差距。[TOAD](https://arxiv.org/html/2606.07170v1) · [DriveSTA](https://arxiv.org/abs/2611.27515) |

主终点先选定一个官方分数，对最终提交的非特权轨迹计分；同一张表给原生 IL、新生成器单独、普通排序与交互监督。备列测试分项、真碰撞/出界回退与救回数、进度变化、评分耗时、所用候选/仿真调用数。机制终点采用留出会话的两端皆排序正确率、实际决定的平均 regret 和与普通排序的配对区间。log 切片可能源自同一次采集，bootstrap 按源 session；同一场景参与多对时统计单位仍为原场景/会话，对跨会话的两端应成块重抽或在预定独立配对组内做推断。多种子使用相同分割，同一场景/种子的重复调用不能增加独立样本数。

若输出“获胜概率”，另在训练内开发留出上按预测概率核对实测胜率、Brier 与可靠性分箱。按动作对、翻转和危险场景分层并给支持量。一次确定性评分只确认当前动作在当前回放的结果。自然发生率很低时，先按会话报告事件数、代价和区间，再讨论面向特定基准的风险改善；模型对稀有事件排序良好与条件概率校准是不同实证问题。[排序概率校准](https://arxiv.org/abs/2605.30447) · [尾险直接竞争方法](https://arxiv.org/abs/2611.13790)

### 预先约定的失败解释

- 有意义反转稀少、集中在很少独立会话、机会量很小，或所谓反转来自不可执行动作，说明这条监督难以主导基准均分。可以交付诊断，不能据此承诺过线。
- 真实反转丰富，视觉与 ego-only 在留出会话的 regret 接近，说明现有表征/匹配关系没有给当前头可辨认的环境差异；尚不能据此认定公共 VLM 永远没有该能力。
- 普通排序与四格差同效，或改为打乱边后仍保有收益，说明强数据或重加权已经解释结果。若仅 EC 项或停驶率改变，另列保持 EC/进度的诊断；实际官方总分照原协议报告。
- 新头提高 oracle、翻转诊断或训练场拟合，但没有改善最终被选中的轨迹，则生成/选轨的瓶颈仍在。来自自然观察的两场不构成干预某一行人、障碍或交通灯的因果实验，不能用反转自动归因于动态交通。

## 方向二　有限前缀的可恢复后续

在同一训练时刻，构造首 1–2 秒可实现的若干前缀。为每一条前缀从相同的后续动作族生成平滑连续的备选，例如继续、渐进制动并保持车道、在约束内缓转。连接处检查位置、朝向、速度、加速度以及官方跟踪后的首段一致性。给每个完整轨迹真实评分，训练两级动作头先产生/选择前缀，再条件生成完整的 4 秒计划，另预测“给定后续动作库中有多少能通过预定硬门且保持进度”。可以在预定几个前缀长度重复测定。有限库里最后一次发现可行后续只能叫**最后观测到可行修正的时刻**；可行集合未证明随时间嵌套，就不能拟合成物理意义的唯一不可逆临界时刻。

树形策略规划、学习条件备选以及保留可行终端约束已有充分先例。与等数量叶子的普通 flat scorer、预测叶子最大值的前缀价值头、只接常规制动的简单回退、随机重组前后缀、直接条件分支规划比较。须留出一类后续动作族，验证“可恢复性”没有退化为记住库中哪一条最好。报告真实执行分和选中前缀的剩余可行选项数量。四秒日志回放下的多个后续不提供部署时的新观测，也不能推出无限时域保证、真正的交互反应或故障概率。常速/停驶容易留下更多保守后续，所以必须同时保留进度与主指标。短时间内如果无法拿到足够独立前缀和有真实分差的叶子，保留为后续研究。[Contingencies from Observations](https://arxiv.org/abs/2104.10558) · [Tree-structured Policy Planning](https://arxiv.org/abs/2301.11902) · [可行性约束先例](https://dspace.mit.edu/entities/publication/ab3244d2-a167-490e-b72c-598e43ae1aa5)

## 21 小时和数据使用边界

### 同一动作词表的两套训练分数

DA-WAM 作者公开了 NAVSIM **v1** 训练锚点成绩。其发布清单声明 103,288 个场景，每场一个 `(8192, 6)` 的 float16 数组，六列依次为 NC、DAC、EP、TTC、comfort、final。词表共 8,192 条、每条 40 个 10 Hz 位姿，作者按 `anchors[:, 4::5]` 取 0.5 至 4.0 秒的八个位姿。发布包 `anchors_scores_v1_full_fp16.tar.gz` 大小为 2,246,120,273 字节，SHA-256 为 `2b9f1bc7977317ccadc1335a818afd99b0ca4ee662ca641643abc4f9d04ce9ef`。截至本次核对，只读取作者的 README、HF 目录元数据、release.json 和 SHA256SUMS，分数包未下载。[作者说明与验证方法](https://github.com/LeapWM/da-wam#prepare-the-navsim-v1-anchor-score-cache) · [HF 发布目录](https://huggingface.co/Ruiguo1/DA-WAM/tree/main/caches/navsim_v1) · [归档下载](https://huggingface.co/Ruiguo1/DA-WAM/resolve/main/caches/navsim_v1/anchors_scores_v1_full_fp16.tar.gz) · [发布清单](https://huggingface.co/Ruiguo1/DA-WAM/raw/main/caches/navsim_v1/release.json) · [作者校验和](https://huggingface.co/Ruiguo1/DA-WAM/raw/main/caches/navsim_v1/SHA256SUMS)

对本地 DriveSuprim 的 `test_8192_kmeans.npy` 直接计算得到 SHA-256 **`cc44a31e75a53406db59f026f0358de97931e726f10254542f98d2a87a38ad35`**，与 DA-WAM 发布清单的 `anchor_sha256` 完全一致。本地 NPY 为 `(8192,40,3)` float32，所以词表文件中的动作顺序和数值可以逐字节对齐。已有 DriveSuprim 分片清单声明 103,288 个训练 token、8,192 个动作和八个 v2 分项，其中 HC 与 v1 comfort 定义有差别，缺少相邻帧 EC。两包行数相同尚不能证明 token 集、仿真器、独立候选 progress 归一化、人类过滤或完整综合分一致。跨版共用动作索引时，应按 token 交集、各自版本的真分及本项目独立评分样本对齐；任何训练或验证都需与本项目 split 白名单取交。本轮仅补充公共 v1 来历与词表同一性，v2 全量验收以项目工程记录为准。[本地词表](/mnt/zhangt_workspace/ddp_drs_assets/drivesuprim/test_8192_kmeans.npy) · [本地分片清单](/mnt/zhangt_workspace/ddp_drs_assets/drivesuprim/static_scores_navtrain_sharded/_SUCCESS.json) · [DriveSuprim 作者生成流程](https://github.com/William-Yao-2000/DriveSuprim/blob/main/docs/score_generation.md) · [DA-WAM 词表清单](https://huggingface.co/Ruiguo1/DA-WAM/raw/main/caches/navsim_v1/release.json)

### 运行与隔离

- 首批优先只读现有资产。第 22 批清单含 `session`、`population`、原始日志与评分缓存位置；第 21 批输入清单提供原图与冻结条件缓存入口。表征必须追溯到公开 VLM、模型版本、观测字段以及实际张量，而不能将经前作修复或含未来信息的表示当原生 VLM。训练用新标签仅匹配官方允许的训练数据，旧包的 TRAIN/TUNE 名称还需交叉核对源 session。确认训练/开发全集与所有封存评估集及同源相邻帧无交叉。[训练数据清单](../../../ReCogDrive/1115-cold_start_posttraining_comparison_batch22/manifests/DATA_V2.json) · [图像与条件来源](../../../ReCogDrive/1113-minimal_repair_workflow_cost_batch21/resources/PHYSICAL_INPUTS_V1.json) · [官方划分](https://github.com/autonomousvision/navsim/blob/main/docs/splits.md)
- 可将最初一段墙钟用于小训练面板的四格证据、候选 oracle 和吞吐；余下时间优先同预算普通排序、正/反偏好和四格训练这三臂。若已有共同动作库可复用，新增 CPU 评分开销仅为缺格；若没有，N 个场景对的两候选需最多 4N 次完整轨迹评分，重复单元按场景/数值轨迹/协议缓存去重。第二方向若有 P 个前缀、L 个后续，每个场景需约 P×L 次，未测吞吐前不给全量完工承诺。保持白名单 TRAIN/开发访问、留出测试冻结和阶段验收；使用本项目记录真实时间与文件。
- 训练与调参禁止读取 NAVTEST、NAVHARD 或零样本目标的样本分数、成功/失败名单、GT、oracle 选轨与泄露上述信息的先前试验产物。研究文献中的公开聚合数只作外部参照。阈值、配对、采样、检查点、推理步数以及 benchmark adapter 的确定性坐标/单位转换在最终开封前封存。v2 一阶段训练代理与最终邻帧 EC 独立记录。官方也明确禁止使用若干实验/挑战评估划分训练。[官方规定与修订](https://github.com/autonomousvision/navsim)
- HUGSIM、NavSafe、AlpaSim 仅使用冻结头作零样本验证。团队索引记录 `/mnt/data/NavSafe/full_test` 含 NuRec USDZ，对应闭环 NavSafe-∞ 的资产类型；另有 Centaur 论文的同名 NAVSIM 安全子集，需按用户指定资产、数据版本和评测器辨别。对三个域分别列模型输入来源、重建数量、覆盖率、真实运行种子、碰撞与路线进度。只跑通消息接口或单帧推理时据实标记覆盖环节。外域结果不用于决定阈值、改动模型、筛除负例或挑选汇报种子。[团队资产索引](../../../团队已有资产索引.md) · [NavSafe-∞](https://navsafe-vail.github.io/) · [Centaur 的 navsafe](https://arxiv.org/abs/2503.11650)

本轮检索覆盖截至 2026-12-02 可访问的公开论文、作者项目页、参考实现与官方协议，另以团队现有论文的摘要、方法和试验设计复核重叠。跨领域先例已经否定对一般反转构造的优先权；尚未见到与这里限定的驾驶动作、四格连续真实回报、数据边界及全套同预算对照完全相同的实验。此结论只说明值得检验，实验仍可能显示普通单场监督已足够。
