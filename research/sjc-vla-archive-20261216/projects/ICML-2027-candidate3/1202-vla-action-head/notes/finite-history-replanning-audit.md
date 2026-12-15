# 四帧能否重放有记忆的驾驶选轨器？

**创新判断（2026-12-03）**　保留一个有条件的驾驶研究问题。给定可靠、有实际驾驶收益的记忆策略，哪些重规划请求能从四个因果快照精确复现它的当期物理命令？哪些歧义会改变急停、让行或通行速度？“所有初态最终汇合”及其计算早已有之。本次查阅的驾驶工作使用上一计划，未见上述逐请求精确性与驾驶后果的联合检验。仅核对文献、代码与相邻项目边界，未读取本项目成绩或运行实验。

## 精确性取决于复算对象

设可见帧为 $s=t-3,\ldots,t$。每帧由同一个只读本帧的发射头产生有序轨迹菜单 $A_i$ 与基分 $q_i$。在相邻菜单上，固定车辆跟踪器、EC、惩罚系数及打平顺序，得到确定映射 $F_i:A_{i-1}\to A_i$。取 $S_s=A_s$，依次求 $S_i=\{F_i(a):a\in S_{i-1}\}$。**四帧提供三次有已知输入菜单的转移。** 首帧以前的菜单不可见，不能凭空增加第四次。归纳即知，完整在线策略的当期选轨属于 $S_t$。单元素意味着与任何允许的窗口初态无关；多元素只说明从这一起始上界无法判定。要断言真实历史存在不可辨识性，需证明两种初态都能由与可见窗口相容的更早历史到达。几何相同的重复槽应按实际输出核对。

证明要求跨请求复算**同一台选轨器**：同一原帧即使出现在不同窗口位置，图像预处理、该帧导航、速度/加速度、候选顺序与分数均须一致。NAVSIM 的历史位姿以请求末帧为原点，不能原样送入逐帧发射头。World4Scorer 发布脚本从 metric cache 取初态、时间与 PDM 行，再读取上一帧已选项重排。官方 v2.2 用原帧速度/加速度建初态，轮胎转角固定为零，因此可尝试以局部坐标、公开车辆参数和合法时间差复算。须逐对核实 EC 阈值、有效间隔和最终 argmax，部署不能查询缓存。若上轮计划之外仍有控制器内部状态，须一起传播或证明其无影响。替换发射头或动力学后，严格重放的对象是**新定义的在线策略**。原版 World4Scorer 的成绩和行为不能随之继承。[请求坐标](https://github.com/autonomousvision/navsim/blob/v2.2/navsim/common/dataclasses.py#L188) · [初态](https://github.com/autonomousvision/navsim/blob/v2.2/navsim/planning/scenario_builder/navsim_scenario_utils.py#L39) · [候选模拟](https://github.com/World4Scorer/World4Scorer/blob/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9/tools/inertial_reranking/simulate_candidates.py#L45) · [在线重排](https://github.com/World4Scorer/World4Scorer/blob/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9/tools/inertial_reranking/rerank.py#L66)

## 最接近的先例

| 先例 | 已覆盖的主张 |
| --- | --- |
| 同步自动机、离散事件观测器、集合滤波 | 把所有可能状态通过同一组已观察映射，终态集合缩为一点即可确定当前状态。这里的菜单和输入随帧变化，上述集合像推理仍成立。Travers 与 Crutchfield 还直接研究同步时间与未同步概率，其分布假设不自动适用于驾驶录制。[同步自动机](https://arxiv.org/abs/0709.0099) · [同步时间](https://arxiv.org/abs/1008.4182) · [当前状态观测器](https://pmc.ncbi.nlm.nih.gov/articles/PMC2717802/) · [集合滤波](https://faculty.engineering.asu.edu/bertsekas/wp-content/uploads/sites/129/2020/03/RecursiveStateEstimation.pdf) |
| 从过去耦合、有限窗口规划、重置后预热 | Propp–Wilson 复用相同随机映射，从所有过去状态传播至汇合，另有平稳精确采样结论。本题复用固定录制映射。有限记忆 POMDP 已分析窗口策略的近似性能，R2D2 比较零初始化、存储状态与有限片段预热。[CFTP](https://www.math.cmu.edu/~af1p/Teaching/MCC17/Papers/propp_wilson.pdf) · [有限窗口 POMDP](https://jmlr.org/papers/v23/20-1152.html) · [R2D2](https://willdabney.com/publication/r2d2/) |
| 显式计划记忆与动作块 | Apollo 拼接上一轨迹并可重置，MomAD 匹配历史计划，World4Scorer 用前次选择的 EC 重排。ACT 对多个历史动作块给当前时刻的提案加权。它们支持“历史计划有用”和固定窗口集成对照，但不能仅凭一次预测输出证明与有状态教师相等。[Apollo](https://apollo.baidu.com/docs/apollo/9.0/trajectory__stitcher_8cc_source.html) · [MomAD](https://openaccess.thecvf.com/content/CVPR2025/papers/Song_Dont_Shake_the_Wheel_Momentum-Aware_Planning_in_End-to-End_Autonomous_Driving_CVPR_2025_paper.pdf) · [World4Scorer §3.5](https://arxiv.org/html/2609.36438v1#S3.SS5) · [ACT](https://www.roboticsproceedings.org/rss19/p016.html) |

## 三个最强反证与去留实验

1. **单点在全部单元素窗也一定正确。** 任取 $A_s$ 中一个种子跑同样三步，无需枚举。集合方法相对它的价值仅在于知道何时能保证一致，以及多元素窗的处理。二值 EC 下，若最高基分领先次高超过 $\beta\log100$（$\beta\ge0$），当前一步就必选榜首。放大 $q$、缩小 $\beta$ 或让菜单坍缩，都能无代价抬高汇合率，却可能消除原有记忆收益。相反，若兼容关系只许各模式延续、基分相近，前态差异可一直保留。
2. **固定有价值的在线教师，再谈训练新头。** 用相同发射头与不同初态在同一组连续录制上验证，全历史教师从明定起点逐帧运行，缺帧或分支分别处理，不能把每个窗口的首帧都当教师起点。逐项核对真执行的物理轨迹在 $S_t$ 内，单元素窗必须零错。分别报告一步即可汇合、需要两三步才能汇合、集合仍多值；重点看多帧才汇合且输出不同于单帧榜首的占比与驾驶后果。另行训练促汇合的头时冻结对照教师，控制基分尺度、候选多样性与记忆增益。它和自己的在线版本高度一致，单独不足以说明性能改善。
3. **在多元素窗决定是否值得多算。** 同输入、同选择预算对比单点预热、离线教师蒸馏、固定窗 RNN、动作块集成。可令 $v(a,b)$ 为合法的重排分数，选择使 $\max_{a\in S_{t-1}}[v(a,F_t(a))-v(a,b)]$ 最小的 $b$。须预先说明从 $A_t$ 还是 $S_t$ 选。该保证只涉及重排分数。按录制分别报告与全历史教师的轨迹一致率、执行分、急停反应延迟、碰撞、进度/速度，以及四帧重复 VLM 推理和候选对计算的端到端延迟。若单点已复制有用行为、歧义只涉及等价轨迹，或多算导致错过应急时限，则保留为评测诊断，停止独立动作头主张。

**私有课题边界。** 输出集合刻画给定在线选轨器的内部状态，训练信号来自同录制连续物理命令。本题不需要干预 VLM 表征，不补推未评分的安全标签，不互换路径与时间律，也不学习跨录制固定 A/B 的偏好差分。若论文最终只剩“有限库证书”或“兼容轨迹二选一蒸馏”，与既有候选的区分就不足。把结果限定到给定教师、真实可复算窗口及其失忆后果，边界最清楚。
