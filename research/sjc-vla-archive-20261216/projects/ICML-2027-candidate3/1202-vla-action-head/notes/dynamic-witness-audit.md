# 未来冲突的参与者，能否指导动作头今天多看哪一块图像？

2026-12-02。本文依据原始论文、作者代码和 NAVSIM v1 公开接口评估研究设想。文中的筛选门槛均为待执行的 TRAIN 设计，本次没有查看本项目实验数值或运行实验。

## 判断

**否决“用候选轨迹回溯危险对象”作为独立创新。只保留一个有条件的小问题。** 当共享的全帧视觉语言模型已经处理过所有输入，每条候选只允许额外读取少量高清图块时，给动作头标出“哪个未来冲突参与者今天确实出现在这块图像上”，能否比同监督的显式运动预测更好地分配读取预算，进而改变原生评分下的首选动作？若等预算下常速度跟踪或候选与实例的成对预测已经做到同样好，应终止这条研究线。

最强反例是 SafeDrive。它先筛选候选，再为每条候选建稀疏世界，在候选路径及其他实例的预测未来位置上对 BEV 特征作可变形采样。FRNet 估计每条候选、每个周围实例、每个未来时刻的无自车主责碰撞概率（Pair-wise No at-fault Collision），聚合后决定选哪条轨迹。论文还直接比较了与预测轨迹求交的筛选，作者源码说明训练时将模型自己的候选送入 PDM 模拟器产生安全监督。其 NAVSIM 实验使用相机和激光雷达。公平对手应在本方法的图像输入、候选库和全帧通道上复现成对打分，并让它同样能够读取预测风险最大的实例图块。公开成绩不能充当这组匹配对照。[SafeDrive 原文，Fig. 2、PwNC 与 Table 11](https://arxiv.org/html/2602.18887v1) · [作者源码](https://github.com/SPA-junghokim/SafeDrive)

## 一个能证伪的成像例子

路口右侧一名骑车人将横穿本车左转路线。把未来车身投影到当前照片，某个落点可能是还空着的路面；当前画面里能看到骑车人及其朝向的位置却在侧面。保持相机和输入历史不变，比较同一场景真实候选库中的左转候选与正常直行候选，记录哪条候选与该人构成官方碰撞或 TTC 违规。只要骑车人本来就在大图块内，低分辨率全局特征足以判别，或者由已估速度外推即可选中同一块，就没有给学习器带来独有收益。车身投影与当前参与者掩模有重叠也很常见，不能从示意图推导总体频率。

在非反应式日志中，给定同一带身份轨迹和车辆运动，同步比较未来的相交、再取参与者当前的位置，与从当前位置沿其运动预测到候选路径求交，会指向同一参与者。在有限网格中，若列向量 `p` 表示当前占用，`T` 为共用的向前运动转移，`w` 为某时刻候选的车身掩模，则 `wᵀ(Tp) = (Tᵀw)ᵀp`。换乘法顺序本身没有增加信息。这一等式只说明线性占用重叠；首次、多物体同时发生、责任与 TTC 条件按官方非线性规则处理。传统速度障碍已在恒速假设下刻画哪些相对运动会相撞；基于可达集的工作也早已从危险集合反推早期状态。成像提供的增量假设仅是有限高清读取时，实例此刻的细节拥有额外的区分能力。[Fiorini 与 Shiller，Velocity Obstacles](https://www.ariel.ac.il/sites/shiller/papers/fiorini98motion.pdf) · [Mitchell 等，反向可达集](https://bayen.berkeley.edu/sites/default/files/a_time-dependent_h-j_formulation.pdf) · [Occupancy Flow 第 3 节](https://arxiv.org/pdf/2203.03875)

## 已被覆盖的研究内容

| 近邻 | 已有证据及其对本设想的约束 |
| --- | --- |
| P3、MP3、Occupancy Flow、RiskWorld | P3 和 MP3 用预测的动态占用评估采样路径。Occupancy Flow 已定义在未来网格中指向早期位置的 backward flow，考察身份恢复，也单列目前遮挡或未来入场的 speculative agents。RiskWorld 每个规划时刻只做一次带流的占用预测，所有候选复用，并依据相对当前状态带来的新增风险替换轨迹。比较计算量须允许场景预测跨候选复用。[P3](https://arxiv.org/abs/2008.05930) · [MP3](https://openaccess.thecvf.com/content/CVPR2021/papers/Casas_MP3_A_Unified_Model_To_Map_Perceive_Predict_and_Plan_CVPR_2021_paper.pdf) · [Occupancy Flow](https://waymo.com/research/occupancy-flow-fields-for-motion-forecasting-in-autonomous-driving/) · [RiskWorld 预印本](https://arxiv.org/html/2609.18442v1) |
| UniAD、SparseDrive、DiFSD、FocalAD | 已有从检测、跟踪、预测到规划的查询链，有基于多模态预测的碰撞重打分，也有优先筛选行车路径上或局部与自车交互的少数参与者。可部署对手必须用从同一因果图像取得的检测、速度和轨迹。真值检测可单列诊断上限。[UniAD](https://github.com/OpenDriveLab/UniAD) · [SparseDrive](https://arxiv.org/abs/2405.19620) · [DiFSD](https://arxiv.org/html/2409.09777v1) · [FocalAD](https://arxiv.org/html/2506.11419v1) |
| HiP-AD、LOWP、驾驶中的多分辨率视觉、AtVLA | HiP-AD 已把多高度的未来路点投影到相机并采样。LOWP 已组合带标定的稀疏读取、可学习位置、空槽和全局图像读取。Xia 等已从低分辨率全局图选择高清驾驶图块，预测车速；机器人操作领域的 AtVLA 更直接用动作条件注意力定位、裁图并追加到全局前缀。有限高清读取与动作条件采样均已有先例。[HiP-AD，§3](https://openaccess.thecvf.com/content/ICCV2025/papers/Tang_HiP-AD_Hierarchical_and_Multi-Granularity_Planning_with_Deformable_Attention_for_Autonomous_ICCV_2025_paper.pdf) · [LOWP 预印本](https://arxiv.org/html/2611.10264v1) · [Xia 等，WACV 2020](https://openaccess.thecvf.com/content_WACV_2020/papers/Xia_Periphery-Fovea_Multi-Resolution_Driving_Model_Guided_by_Human_Attention_WACV_2020_paper.pdf) · [AtVLA 预印本](https://arxiv.org/abs/2608.02197) |
| 危险来源、TTC 与 VLA 监督 | 2019 年的 OIE 已用自车计划路线判断当前画面对象的重要性；DROID 从驾驶行为识别风险对象；TSTTC 已提供以对象为单位的单目 TTC 数据。OmniDrive 由模拟候选和专家轨迹找出邻近对象、检查碰撞；VeriDrive §3.2 先选场景关键对象并关联其未来轨迹，再将备选轨迹的违规明确追溯到触发它的对象。RCVLA 已用雷达测得的 TTC 标定候选分数，READ 已将可查询的时空风险场接入 VLA。此处使用官方首事件与图块的对应，不能包装成首次进行有物理依据的风险归因。 [OIE](https://arxiv.org/abs/1905.02848) · [DROID](https://pubmed.ncbi.nlm.nih.gov/37432803/) · [TSTTC](https://arxiv.org/abs/2309.01539) · [OmniDrive，§2](https://arxiv.org/html/2504.04348v1) · [VeriDrive 预印本，§3.2](https://arxiv.org/html/2606.07338v1) · [RCVLA 预印本](https://arxiv.org/abs/2609.32681) · [READ 预印本](https://arxiv.org/abs/2609.12371) |

## 先证明标签可以解释

- **两个时钟、两种事件。** 对每条候选使用官方控制器模拟执行。分别记录首次自车主责碰撞、首次 TTC 违规。后者含判定时刻 `t` 和相交的观测时刻 `t+Δ`，v1.0 实现会在 `t` 的车头方向按当下速度投影车身，检查较晚观测。TTC 的交点甚至可以偏离候选之后真正执行的位置。保存类型、双时钟、`track_token`、全部并列触发者及是否因停止/前后方/车道规则被排除。只在正式触发分支旁路取记录，与原版逐候选核对两类指标及首发时间；碰撞和 TTC 分开监督。训练动作分以同场景官方参考加一条候选实际提交为准。[v1.0 官方打分](https://github.com/autonomousvision/navsim/blob/v1.0/navsim/evaluate/pdm_score.py) · [v1.0 评分器](https://github.com/autonomousvision/navsim/blob/v1.0/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py)
- **用原帧确认身份与可见性。** PDM 观测按 `tracked_object.track_token` 索引，原始注释区分 `instance_tokens` 与跨帧 `track_tokens`。使用原始当前帧的 track 表、当帧外参和内参，做深度裁剪、视野裁剪，再映射到真实输入的缩放或裁剪坐标；另分当前可见、仅历史可见、视野外、遮挡或可见性无法核实、未来首次出现、身份无法关联。3D 框投影进画面只能证明几何上可能可见。应按相机抽查深度遮挡、图像证据和小框，保留确认与不确定两套界限。跨视角同一个对象只计一次。主输入若只有前相机，侧相机看见的目标不能计成当前可读取。阈值与所有定位基线共享。[公开注释接口](https://github.com/autonomousvision/navsim/blob/v1.0/navsim/common/dataclasses.py) · [本地转换函数](/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/navsim/planning/scenario_builder/navsim_scenario_utils.py:44) · [本地观测索引](/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/navsim/planning/simulation/planner/pdm_planner/observation/pdm_observation.py:217)
- **缓存有一个具体陷阱。** v1.0 的 metric-cache 构建从离散真值插值。当某 track 只在一个采样时刻出现，单点分支会在遍历插值时刻时追加其最初记录。仅在评分缓存里找到 `track_token`，不能据此认定此人在决策帧被看到。用原始时间戳与当前图像分别验证；披露来自单点扩展、插值间隙或跨帧身份断裂的事件。部署数据加载器遮住未来帧、未来事件、真值框与速度；能复现的因果车辆模型可从候选和自车当前状态算出执行轨迹。[官方缓存构建](https://github.com/autonomousvision/navsim/blob/v1.0/navsim/planning/metric_caching/metric_cache_processor.py) · [本地同分支](/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/navsim/planning/metric_caching/metric_cache_processor.py:165)

## 第一道淘汰门槛，只使用 TRAIN

1. **冻结会进入决策的候选。** 按行车 log 切分 TRAIN，固定因果基线、候选生成器、部署时筛选的前 M 条、每候选图块数 B 和图块大小。优先取基线真会选的首条、入围候选及预测分打平的候选，同时报告完整候选库作分母。分“基线预测高分”与“原生实际高分”两栏。真实主责动态碰撞可令原生分归零，若按原生高分预筛就会漏掉最重要的高估错误。冻结选择后才打开原生结果。报告事件候选/总候选、含事件场景/全部场景、受影响的独立 log 数，分开记主责碰撞和 TTC、运动的参与者和停止的参与者。多条相似候选不增加独立样本量。
2. **估计新增的可读信息量。** 依次报告全部部署场景中，首选有动态事件、原始帧确实可见、同场景存在无需明显牺牲进度的更优候选、强对照漏掉物体的比例，并保留每一步分子与分母。分别评估整条命令轨迹投影、模拟执行车身扫掠投影、与动作无关的场景级最佳固定 B 块，以及用因果检测和历史速度估计的恒速/恒转率带不确定度基线。恒速基线沿每个参与者的预测占用与带时钟车身求交，按首次冲突和概率挑对象，回读它在当前帧的 B 块；允许多候选共享检测。对照应各自得到同样的轨迹条件和裁块范围。命中要求足够可见的对象像素与实际读取图块相交，按远近、图像面积与遮挡程度分层；同时报命中率、召回、多个事件实例的覆盖以及与对照不同的场景数。若前三步仅剩极少独立 log，应先给区间，停止大训练。
3. **计算与主张相符的可挽回分数。** 令 `b_s` 是冻结基线的首选，`A_s` 是同组候选，`U_s(a)∈[0,1]` 是实际单条提交分数。对只声称“识别原首选漏看的可见动态危险，因而改选”的机制，令 `I_s` 表示原首选有前述真实事件且它满足目标可见/漏看条件。对所有 TRAIN 场景平均的 **乐观上限** 是 `mean_s{I_s × [max_{a∈A_s} U_s(a) − U_s(b_s)]}`，即每个符合条件的场景都由先知改选最好候选；若同时要求替代行为安全且维持进度，附报该受限先知并保留原首选作为退路。按独立 log 重采样估区间，先给所有可见事件的宽上限，再给一项项强定位对照后仅靠“新增覆盖”可达到的窄上限。反之，即使同一图块内更高分辨率还能改判速度，它属于细节判别主张，窄上限不能用于排除该收益。事先写定值得付算力的最小原生均分增益；连乐观上置信界都达不到就停止，区间太宽则保持未决。该量不是用未来可实现的部署策略。
4. **辨别是否真需要按动作分配。** 在同一场景，对真实不同候选检查其首个动态事件对象是否不同，或只有部分候选有事件。让一个享有全部候选事件答案的“场景级先知”先选一套共享 B 块，另一位先知每条候选选自己的 B 块，并同时报告每场景总共唯一读取多少块、实际解码/编码成本及在相同总成本下的分配。统一遮挡标签及多物体命中规则。若场景级的一套块已覆盖几乎全部可挽回事件，逐动作定位缺少空间。先知选中哪一块本身泄露了答案，故先知只给覆盖与上限；不能把先知裁图喂给打分头得到的成绩当成真实读图收益。

## 过门后，什么结果才值得保留

所有对照共享全帧 VLM、输入相机/历史、执行模型、候选、排序损失与原生监督。将读取代价列成每候选新增像素/视觉 token 数、每场景跨候选去重后的图块和编码次数、整条推理延时。预先缓存了高清全帧特征的实验，只能主张节省后续读取和聚合的成本。比较预算相同的全局跨注意力（相同附加 token/乘加预算）及全高清全局注意力（单列实际成本）。完全没有追加读取的原动作头提供绝对参照。

- 建立检测、跟踪、向前多模态预测/占用以及 SafeDrive 式“候选 × 实例 × 时刻”头。让各方法共享同一套允许的训练期标注，包括候选事件/首发时刻、当前对象位置和对象运动；部署仅接受同一因果输入。显式头可以回读最高风险对象的当前高清图，也可直接用共享预测选轨。分别与固定几何投影、强恒速/恒转率读取、只靠原生动作损失的可变形注意力、相同事件辅助损失但不作高清读取竞争。若显式回读已持平，最合适的解释是现有显式预测的一种读取实现。
- 同场景在相同类型、时间窗、视角、目标尺寸等条件下打乱候选与事件对象的对应，并保留候选及其原生动作分。仅当至少有两个可交换的对象/候选时，置乱才能检验身份归因，报告有效交换比例。若交换时刻后仍是同一个对象在同一当前帧的同一块，像素标签实际未变；该交换只检验时序输出，不能证明高清读取依赖时钟。补充条件对照为保留读取坐标与分数头的所有输入、移走或替换新增高清瓦片的内容，检查是否仅凭裁块位置或大小编码风险。此操作仅对额外输入图块做对照。
- 最终以无未来输入实际选出一个动作的原生提交分和主责碰撞、TTC、进度、舒适分验收，按 log 做配对区间。分别报“纠正原危险动作”“把原安全动作改坏”和原本安全畅通场景中无谓停车/明显降速的频次。仅能定位碰撞参与者、仅富集困难样本后见效、或靠减速提高 TTC 均不足以支撑规划收益。若全局视觉和显式预测已经包含所需信息，停止该方向。即便通过，也只可把结论限定在已验证的非反应式评测、输入相机、候选库和增量视觉预算内。
