# 粗导航口令会不会让驾驶 VLA 过早选路？

2026-12-02。独立研究咨询。本文核对公开论文、OpenScene 数据导出器、NAVSIM v1 与 v2.2、nuPlan 以及 NavControl 官方代码。没有运行实验、统计 NAVTRAIN 覆盖率或查看本项目既有结果。

**目前的主张应否决。** NAVTRAIN 可以产生一个可复核的集合，即在同一物理起点收到同一串粗口令时，地图允许车辆去哪些出口。它只记录了当次行程的一条路线。替换路线所得分数可以回答“假如指定另一个出口，这个动作在规定的仿真里表现怎样”，无法回答“这名乘员实际上也想去那里，概率有多大”。已有研究还分别覆盖了替换路线重新评分、按多种未知目标优化一个动作，以及尽量推迟不可逆的目标选择。对于只交一条四秒轨迹且中途收不到新导航信息的标准评测，合成续行分支的成功无法算作实车或榜单的收益。

**值得保留的现象**是口令可能在需要提前选道时仍未区分两个出口。它有明确的原始代码依据，也有明确的反例。能否在真实 NAVTRAIN 找到足够多这样的场景、原生评分器是否对此敏感、这种混淆是否损害原始 VLA，目前均无实测。若要求维持推理输入和标准指标，现有证据不足以将其立为独立的方法论文。

## 口令如何生成

1. nuPlan 用 LiDAR token 找所属 scene，读取一串有序的 `roadblock_ids`。它也能单独读取该 scene 的一个 `goal_ego_pose_token`。OpenScene 导出时取前者和本帧 ego pose，并传入地图 API，生成 `driving_command`。所以可核实的路线事实是这次日志关联的路段序列。数据库没有为同一 scene 给第二个乘员目的地或其概率。NAVSIM 的 `NavSimScenario.get_mission_goal` 本身返回占位值，它在当前锚点读取 `roadblock_ids`。[nuPlan SQL](https://github.com/motional/nuplan-devkit/blob/e9241677997dd86bfc0bcd44817ab04fe631405b/nuplan/database/nuplan_db/nuplan_scenario_queries.py#L274-L325) · [OpenScene 导出](https://github.com/OpenDriveLab/OpenScene/blob/72860746787a67946bef07aa1f78bbbc6b20e445/DriveEngine/process_data/create_openscene_metadata.py#L93-L158) · [NAVSIM 场景](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/scenario_builder/navsim_scenario.py#L140-L154)
2. 生成器先修正路线连通性，取得当前车道，用 Dijkstra 沿指定路段内的车道连接图求中心线。把 ego 投影到中心线，在投影弧长基础上前推 **20 m**。实现用**投影点的中心线朝向**建立局部坐标系。目标点横向位移 y ≥ 2 m 时标左，y ≤ −2 m 时标右，介于二者之间标直行。路线缺失或修正函数返回空时另标 unknown。四维 one-hot 顺序为左、直、右、未知。函数签名与论文的默认距离都是 20 m，函数内一处 docstring 仍写 10。口令编码局部路线几何，并未读取未来人车轨迹、障碍物位置、红绿灯、驾驶员口述或车速。弯路可以得到“左”，路口也可能得到“直”。[生成器](https://github.com/OpenDriveLab/OpenScene/blob/72860746787a67946bef07aa1f78bbbc6b20e445/DriveEngine/process_data/helpers/driving_command.py#L40-L96) · [车道搜索](https://github.com/OpenDriveLab/OpenScene/blob/72860746787a67946bef07aa1f78bbbc6b20e445/DriveEngine/process_data/helpers/driving_command.py#L154-L183) · [NAVSIM 原论文补充材料 §2.1](https://mh0797.github.io/assets/pdf/navsim_supplementary.pdf)
3. **4 s 是输出计划的时域。** 标准输入提供当前时刻及前三个历史时刻，各间隔 0.5 s。官方 `get_agent_input` 保留每一帧自己的口令。若比较模型读取四帧全历史，就须在同一真实历史位姿上为两条路线重算全部四个口令，证明整串相等。只读取末帧的模型要标明其输入协议。若早期路段无法接到观察到的驶入车道，应剔除该路线。[官方 AgentInput](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/common/dataclasses.py#L410-L435) · [NAVSIM 原论文补充材料](https://mh0797.github.io/assets/pdf/navsim_supplementary.pdf)

一个可检验的例子是分叉在前方 30 m，两个出口在前 20 m 共线，自车速度为 10 m/s，按当前速度四秒内可达分叉。若两侧驶入车道必须提前选择，两个目标可能要求现在就采取不同动作。还须检查出口间是否真正不能互达，过去口令是否相同，以及相应横移在现实时间和路况下是否可行。这是构造例，未给出数据集频率。相反，同一路段上两条平行车道最终通往同一出口，或者绕过同一障碍后返回原车道，通常属于实现同一目的的不同动作。从两条中心线推断两个乘员目的地会制造伪样本。[路段的全部内部车道都会进入路线集合](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/simulation/planner/pdm_planner/abstract_pdm_planner.py#L46-L96)

## 路线如何进入仿真和奖励

| 问题 | 官方实现及其对研究的影响 |
| --- | --- |
| 自车会被强制沿中心线走吗？ | v1.1 将模型的轨迹与缓存的 PDM 参考轨迹送入跟踪器。v2.2 同样先跟踪轨迹，再用路线参数计分。批量 LQR 跟踪各自提供的轨迹，运动学自行车模型推进自车。因此车辆可偏离路线。中心线参与 PDM 参照轨迹的生成与评分。[v1.1](https://github.com/autonomousvision/navsim/blob/3e8291bfa89ff247231e0227778840cd0a036896/navsim/evaluate/pdm_score.py#L97-L117) · [v2.2](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/evaluate/pdm_score.py#L138-L169) · [LQR 与动力学](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/simulation/planner/pdm_planner/simulation/pdm_simulator.py#L24-L72) |
| 原生进度能否发现走错出口？ | EP 使用起终点在指定中心线上的投影弧长差。官方单候选调用仍同时计入 PDM 参考轨迹，归一化依赖比较组。两个近似平行的不同出口可取得接近的进度。v2.2 在归一基准至多 5 m 时将进度项置 1。v2.2 的车道保持看持续偏离中心线，在交叉口跳过该项的逐点检查。方向合规等其他项目有时也会区分路线，整条轨迹及所有分项均须实算。多个候选混在一次归一化中可能改变分数。[v1.1 归一化](https://github.com/autonomousvision/navsim/blob/3e8291bfa89ff247231e0227778840cd0a036896/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py#L156-L174) · [v2.2 EP](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py#L476-L490) · [归一化](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py#L223-L246) · [车道保持](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py#L615-L654) |
| 能否换一条中心线就叫“另一个真实 EPDMS”？ | 缓存还包含依赖路线的 PDM-Closed 参照轨迹、车道 ID、用于构建观测的路线及红灯上下文。v2.2 默认开启人类轨迹处罚过滤，原始 scene 中代码会用所给路线重评实际人车未来，将过滤范围内人的零分项覆写为模型满分。把开向 A 的人当成 B 路线的参考驾驶员，可能恰好消掉意图代价。备用 B 缺少同一起点、同一交通下的真人 B 未来。可另行定义“在指定交通模型和替代路线下，以原生分项计算的仿真分”，明确重建哪些输入。正式标准分只对原路线按固定协议求取。[缓存生成](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/metric_caching/metric_cache_processor.py#L313-L365) · [过滤实现](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/evaluate/pdm_score.py#L171-L219) · [默认配置](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml) |
| v2 的第二阶段能否等价为揭示隐藏目的地？ | 它使用预生成的后继观测，按第一阶段终点与后继起点距离加权。两阶段测试可评估从不同状态恢复的能力，但数据没有给同一前缀同时分配两个私人目的，也没有承诺向同一个 rollout 适时发送所需提示。单阶段也需按所选交通策略运行并按相邻帧求 extended comfort。日志回放及 IDM 都无法提供另一条路线上真实交通参与者的反应观测。[v2 论文](https://arxiv.org/abs/2506.04218) · [官方指标说明](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/docs/metrics.md) · [单阶段入口](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/script/run_pdm_score_one_stage.py#L56-L103) |

## 与已有研究的边界

| 公开工作 | 直接重叠与尚待验证的区别 |
| --- | --- |
| NavControl / NaviHydra，2025–2026 | 已经在同一 NAVSIM 场景枚举出口、替换中心线与车道集合、重算候选模拟分、蒸馏动作评分并在原 navtest 验证。报告有 14,918 个路口场景、34,268 个方向样本。其替代口令用出口航向差 ±30°，与 OpenScene 局部中心线的 20 m 规则有别。其代码显式跳过与原口令同方向的备选，而且同一方向仅留先找到的一条。因此“官方四帧口令同值且真实拓扑不同”的集合确有区分空间。NAVI 还明确将原路内所有平行车道视作合规。[论文 §III](https://arxiv.org/html/2512.10660#S3) · [源码筛选](https://github.com/hanfeng-wu/NavControl/blob/6819b2aaf3e79d58f1511d866bc26cb843dc9fe1/navsim/planning/metric_caching/metric_cache_processor.py#L399-L461) |
| PlanContext，2026-11 | 对固定视觉和历史的 NAVSIM 场景干预粗指令，明确允许同意图多种合法行为。六类场景涵盖应立刻转向、应推迟行动、已经越过承诺点、相邻车道等，附录给出分支构造和可靠性过滤。论文报告 5,911 个独立物理场景、9,561 个场景与条件组合、23 个模型，并报告原指令的同场景 mPDMS。用“何时该执行指令”和“标准分掩盖路线错误”作贡献会撞题。其干预时被测模型收到不同指令，我们讨论的别名要求可见指令相同。[论文 §3、附录 A–B](https://arxiv.org/html/2611.03067) |
| LookOut，ICCV 2021 | 已在驾驶中对多个交通未来设计共享短期动作和分支续行，考虑安全与过度保守。其不确定性针对其他道路使用者的未来。“对多个未来保留余地”已是标准 contingency planning。[论文](https://arxiv.org/abs/2101.06547) |
| Shared Autonomy via Hindsight Optimization，RSS 2015 | 直接对用户未知目标建 POMDP，用目标信念加权各目标的后续动作价值，选眼前同一个动作，也有后续用户输入。换成路线 Q 值和 VLA 输出头只构成应用转移。[论文](https://arxiv.org/abs/1503.07619) |
| Deferred-Decision Trajectory Optimization，2025。Active Sensing and DDTO，2026 | DDTO 优化共享轨迹保持多久，使尽可能多的不同候选目标仍然可达。后作还加入目标辨识、信息获取和递推决策。用共享前缀长度、可达出口数或“最晚承诺”作为方法主创新已有直接先例。[DDTO](https://arxiv.org/abs/2502.06623) · [AS-DDTO](https://arxiv.org/abs/2606.22277) |
| Robust Asymmetric Learning in POMDPs，ICML 2021 | 已说明享有隐状态的专家可能教出部分可观测学员无法实施的行为，并据此调整专家训练。直接蒸馏知道真实路线的教师，不能保证同输入学员得到其平均回报。[论文](https://proceedings.mlr.press/v139/warrington21a.html) |

四个内部项目按任务计划排重。本研究若成立，操控的是导航器提供给模型的信息。ReCogDrive 改固定规划器内部表征。ICML2027-Research 研究仿真标签关系与查询成本。Drive-Composition 重参数化同一路径的时间。candidate4 对匹配自车状态的独立日志研究同一动作对的分差变化。只剩“在多个场景上计算动作排序再训练头”时，和 candidate4 的区分会显著减弱。[ReCogDrive 计划](../../../ReCogDrive/1024-representation_distillation_diagnosis_batch5/PLAN.md) · [标签研究计划](../../../ICML2027-Research/1201-submission-study/PLAN.md) · [重定时计划](../../../ICML-Drive-Composition/1202-il-retiming/PLAN.md) · [candidate4 计划](../../../ICML-2027-candidate4/1202-vla-action-head/PLAN.md)

## 可识别的量与无法识别的量

固定可见图像、位姿、速度历史与所有可见口令为 $x$，路线为 $g$，四秒单轨迹为 $a$，在明确指定环境下的效用为 $U_g(a)$。对于**已指定且有依据**的路线分布 $p(g\mid x)$，完美获知路线的价值，相对最优的粗口令策略，为

$$
\Delta(x)=\mathbb E_g[\max_a U_g(a)]-\max_a\mathbb E_g[U_g(a)]\;\geq\;0.
$$

对有限动作、有限正概率路线，差为零当且仅当各路线的最优动作集合至少有一个公共元素。因此看到两个出口只说明存在两个几何目标。要证明给模型多一点路线信息会改善决策，还必须出现**在同一动作空间里付出代价的冲突**。把两个分析者各画的一条漂亮轨迹分别打高分就得出“必需分流”，跳过了可能同时得高分的第三条轨迹。有限动作库只能证明库内的结论。

一个极端反例是两条路交给模型的所有输入完全相同，路口前有不可逆分隔，各自走对得 1 分，走错得 0 分，停车也无法完成任务。设 A 路概率为 $p$。没有新线索时，任何单动作为两种真实意图合计取得的最高期望分为 $\max(p,1-p)$。若永远选 A 是现有强基线，在 $p>1/2$ 时，不存在对该分布保证更好的“平均两意图”方法。若两个出口共享一条无损前缀、在分岔前有可辨提示且系统能实际重规划，则可以先走共同前缀再响应提示。若承诺机会早于提示、所有动作最终仍属于同一观察信息集，知道目标的续行 oracle 就高估了可部署收益。真实图像和车辆状态可以预测路线的人群先验，不能排除上述同输入反例。

地图和独立车辆走过 B 可以验证 B 属于曾被通行的道路，也可用独立行程估计限定路口、时段与驶入状态的人群频率。它们无法验证当次乘员的第二意图，精确连续观测下也通常没有重复样本。在指定先验及交通模型之前，等权最坏情形、均匀分布或路段流量分别回答不同的问题。每条路线的仿真效用可以由构造和运行确定，真实交通对该自车动作的因果反应则需新的观察或环境验证。跨行程重采样只能给可观察量的抽样误差。

## 若要保留一个研究问题

**更窄且能识别的命题是，对既定的真实日志路线，粗口令在有些路口给得太晚。固定行程和标准评分，通过控制导航器提前提供多少路线信息，能否测出 VLA 自主动作的损失来自路线通信，还是来自读不到场景或执行不到位？** 这里真实路线始终是日志的一条。对同一帧、同一策略，分别提供原口令和额外的低带宽分支提示，独立输出一条原始四秒轨迹，全部返回该帧的**原始缓存**逐条评估。两次输入是可由研究者实施的干预，其仿真分差可以在实际记录的路线和交通基准上计算。无需造出该乘员的另一段人生。

提示由**出发前已给导航器的路段序列、当前位姿和地图**生成，例如预告下一个可区分出口的左右次序。禁用日志未来位姿、人车未来轨迹、未来车速以及由这些未来量确定的提示时间。比较相同通信预算下的固定距离前视、固定时钟、一个随机提示、等长无关提示、相同训练量的无提示策略，以及在看全路线时的性能。固定距离选项尤为重要，因为 20 m 口令与按速度决定的承诺时间天然不一致。以相同图像和人车上下文仅改导航信息，估计**这个 VLA 对该种提示的因果响应**。模型的测得增益不能自动称为所有可能策略的不可约代价。更细提示改变推理接口，须作为额外条件列报。只有原口令推理臂可以报告标准输入下的成绩。若用户坚持论文主结果必须是原接口上显著改善的训练方法，此改题没有解决该要求。

**可证伪底线，尚未执行。**

- 原生成器可在真实日志复原四帧口令。路线假设经独立检查仍同码，在决策期限内导向不同不可合流的出口。按采集行程、地理路口分组，报告候选、拒绝原因及双路线被真实车辆走过的数量。应验证连通、允许通行方向、转向或换道约束、当前车道可达、信号和动态占用。路网几何允许不能单独证明此时合法安全。
- 用不同生成器或独立连续优化寻找每条路线和共同前缀的优质动作，检查原生单候选分是否能稳定区分。预注册效应、误差与覆盖阈值，并用独立先导方差定样本量。若替换中心线或停车等待就解释增益，若换原生计分后路由差距消失，若多目标共同优质动作已经存在，分别停止“意图分流价值”“标准指标可测”“需要额外提示”的对应主张。
- 若提出保留选项的改进，必须给出何时会获得区分线索、闭环如何实际读到它、实际执行哪条续行。对照按速度与进度匹配的减速/等待、只看频率的最大后验策略、标准共享前缀或 DDTO、推理成本匹配的单轨迹策略。共同前缀需在相当进度、安全、舒适时保留更多可达出口。仅分支 oracle 得益、仅合成奖励得益、仅自选子集得益均不足以宣称原生部署改善。
- 在原路线独立评估完整单轨迹、按日志聚类置信区间、各分项、原始全体覆盖及路口组效果。若同预算的简单前视无需学习便达相同性能，结论应归于导航通信接口。若原始全体无收益，保留条件性诊断。若同码拓扑分歧几乎只在四秒后出现，或原生分几乎不能区分不同出口，则直接结束原题。
