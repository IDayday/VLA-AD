# NavHard 两阶段分支权重能否支持一个新的驾驶动作头？

2026-12-02 · 第四类独立创新性先审查。结论依据为公开论文、作者实现、数据划分及四个相邻项目的研究主张。本审查未读取 candidate3 的实验结果或代码，未启动实验。

**建议否决作为本轮约 20 小时的研究主线。** 官方评分确实用提交轨迹的末点给后续场景加权，同时按跟踪器执行后的运动评估安全与舒适。由此可以提出一个具体问题：两条命令若产生同样的驾驶历史和后续观测，它们得到的后续评价是否也接近？源码允许出现差异，但自然驾驶策略上有多常见、是否改变动作选择、能否改善真正闭环驾驶，均没有此项审查可引用的直接证据。官方未列出可训练的原生两阶段分支集；已有研究覆盖了改聚合核、按执行误差修正想象、树形条件规划，以及用训练集生成恢复场景。仅从评分差异出发，无法交付用户要求的驾驶 VLM 新动作头和过线主成绩。

## 两条评分路径

- **分支分配。** 固定 NAVSIM v2.2 的 commit `359c7f72304bfa8273e754224a213d3751bd2340`。直接评测与读取提交文件的两个入口均取 `trajectory.poses[-1]`，由初始后轴位姿变换到全局坐标。聚合器只用其中的 XY 与各分支起始 XY 计算归一化高斯权重，默认方差为 0.1 m²；权重总量经 `np.isclose` 判为零或为 NaN 时回退均权。当前帧与前一帧各自算权，各自把第一阶段分乘以所属第二阶段加权平均分，再在组内和组间平均。若权重回退，名义终点相差较远的两个动作也可能得到完全相同的权重。[直接评测入口](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/script/run_pdm_score.py#L97-L119) · [提交文件入口](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/script/run_pdm_score_from_submission.py#L67-L89) · [权重实现](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/simulation/planner/pdm_planner/scoring/scene_aggregator.py#L18-L47) · [分组合成](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/script/run_pdm_score.py#L252-L289)
- **运动评价。** PDM 对提交轨迹进行跟踪仿真，把得到的状态交给交通参与者模型和评分器。跨帧舒适度 EC 比较相邻规划在重叠时段的执行状态。论文图 1 及引言明确描述按预测计划末点加权，式 2 附近又用“仿真结束时达到的末点”描述同一符号。该表述差异应通过源码澄清；论文没有承诺分支核是实际后继状态的条件概率。公开榜用于固定评分契约。仓库 issue #185 提到预测 XY 接近人类而 NC/DAC 为零，仅为用户报告，未验证本题机制。[跟踪与评分](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/evaluate/pdm_score.py#L140-L168) · [EC](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/navsim/planning/simulation/planner/pdm_planner/scoring/scene_aggregator.py#L49-L77) · [论文图 1、式 2](https://arxiv.org/html/2506.04218v3) · [NavHard 作者榜](https://huggingface.co/spaces/AGC2025/e2e-driving-navhard) · [issue #185](https://github.com/autonomousvision/navsim/issues/185)

## 哪些主张已有直接先例

| 可能主张 | 先例及剩下的问题 |
| --- | --- |
| 改连接权重使离线评价更像闭环 | NAVSIM 作者已对比核方差、均权、近邻、近邻加高斯、分支密度和阶段聚合。补充材料报告均权与官方核对 nuPlan 闭环分的跨规划器拟合分别约为 R² 0.77、0.80。83 个受评规划器使用可接触真值感知和地图的 nuPlan 设置，相关性实验去掉 TLC、LK、EC。它支持聚合设计，尚不能判断一对视觉策略或一对首步动作的优劣。Codevilla 等也早已直接比较离线误差与实际在线驾驶表现。[NAVSIM 论文 §4.1](https://arxiv.org/html/2506.04218v3#S4.SS1) · [作者补充材料第 10–12 页](https://vveicao.github.io/projects/NavsimV2/Cao2025_supp.pdf) · [Codevilla 等，ECCV 2018](https://arxiv.org/abs/1809.04843) |
| 让等效执行得到等效评价；估计实际执行并修正决策 | Baram 等研究不同动作诱发相同后继分布的动作冗余。GAT 通过动作变换校正仿真动力学。ExecutionBridge 已用计划–执行配对适配冻结世界模型，在未见控制器上评价动作决策；直接用执行轨迹替换计划的平均增益只有该文口径的 0.048 PDMS。学习执行位置、改权重或改名都不足以独立成篇。[Baram 等，UAI 2021](https://proceedings.mlr.press/v161/baram21a.html) · [GAT](https://link.springer.com/article/10.1007/s10994-021-05982-z) · [ExecutionBridge，预印本](https://arxiv.org/abs/2610.22041) |
| 少量分支提供反事实保证，在多种连接下优化首步 | OPE 的支持不足与部分识别已系统研究，ICML 2024 的 Khan 等在明确光滑性假设下给出锋利界。NavHard 在专家末点周围采样并筛掉若干违规路径；核权重是设计量，不能直接代入日志行为策略的 propensity。若树外真实转移质量未知，观测到的枝内分数不能识别整段驾驶价值。给若干自选核取最小值属于有不确定转移的动态规划；DTPP 已在驾驶中联合学习首步条件预测与后续成本并比较单阶段和树策略。仍需解释参数集如何由真实转移确定，以及新头如何在留出连接条件下做出更好的首步。[分支生成](https://arxiv.org/html/2506.04218v3#S3.SS2) · [部分识别](https://proceedings.mlr.press/v235/khan24b.html) · [鲁棒动态规划](https://pubsonline.informs.org/doi/10.1287/moor.1040.0129) · [DTPP，ICRA 2024](https://arxiv.org/abs/2310.05885) |

## 可用的训练证据

官方支持表把 navtrain 列为常规训练日志，把 navhard_two_stage、warmup_two_stage、private_test_hard_two_stage 分别列为正式测试、提交流程验证和竞赛私测。竞赛规则禁止用上述测试数据训练；从公开 NavHard 按父日志切出一份用于拟合，也会污染之后同榜的比较。论文相关性实验中的 244 个初始观测和 4,164 个后续观测属该实验子集，不能计入可训练样本数。按官方公开清单，可确认的**原生同构训练 split 为零个**。[作者 split 表与使用规则](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/docs/splits.md) · [竞赛训练数据问题 #92](https://github.com/autonomousvision/navsim/issues/92) · [论文 §4.1](https://arxiv.org/html/2506.04218v3#S4.SS1)

第三方 **SimScale** 确实有非测试资源。作者以 navtrain 为基础生成反应式偏移与恢复示例，发布多轮 6 秒片段、历史和未来传感器资源，提供伪专家和纯回报训练，并报告多款规划器的 NavHard 增益。这是可行的数据来源，也是必须超越的训练对照。公开训练表给出的单位是片段/token；本审查未核实每个父状态是否附多条命令、每条执行后的联合场景状态、兄弟视图和官方双帧配对。独立观测数量不足以推出可用于识别真实连接分布的父组数量。WorldEngine 另提供可交互的 nuPlan 场景仿真基础设施；重新采集成组反事实需要单独的资源和验收。[SimScale 数据和训练发布](https://github.com/OpenDriveLab/SimScale#-data-preparation) · [WorldEngine](https://github.com/OpenDriveLab/WorldEngine)

## 最便宜的实证否决

1. **先固定后续策略，只比较加权造成的回报变化。** 在非测试父场景冻结自然候选和同一组后续动作。用相同初态、交通随机种子和同一个控制器执行，比较两类动作对：第一类执行历史和后继场景相近但名义 XY 不同，第二类名义 XY 相同但后继历史、车身状态或交通响应不同。后者的官方权重按构造相等；若没有真实后续驾驶观测，无法判定哪个权重更准确。单独按均权回退、邻近分支覆盖和分支回报跨度分层。近似等价的容差要在观察回报前用跟踪和渲染重复误差确定；只匹配车身 XY 会遗漏速度、航向、他车响应和相机历史。
2. **一条便宜的上界。** 对固定后续回报向量 `r`，两核 `w` 和 `w′` 的后续分差满足 `|Σ(wᵢ−w′ᵢ)rᵢ| ≤ TV(w,w′) × (max r−min r)`。再乘该臂的第一阶段分数即可约束该项对综合分的影响，两个时刻分别计算。即使权重明显移动，后续策略若在每个分支表现相同，可变的分数仍为零。预先以用户主指标差距确定有意义的最小幅度。若自然候选中物理等效对罕见、上界不足、首步排序基本不变，或仅人为极端命令出现差异，即否决借这条机制改善决策的理由。该界仅约束固定回报下的重加权，不能约束任意重训模型的总增益。
3. **只有首步排序确实变化，才有第二个问题。** 将同一首步直接送入能根据已执行动作更新相机和交通的独立闭环，在同一后续策略下比较成对回报，检查哪个连接更常选对动作。可重新立项的最小方法是从已有驾驶 VLA 的 VLM 出发重做动作头，用非测试分支学习可恢复的首步并在新观测上重规划；部署时只能读当时可见输入。等曝光、等候选和等算力对照要包括普通动作头、SimScale 式恢复训练、简单鲁棒树策略。最终以同一冻结头在独立真实交互闭环验证实际决策，并用未经改动的官方协议检验至少一项用户指定主指标过线。自定义核、开发集或特权后验分只可用于解释。本轮无以上实证。

## 与团队相邻项目的边界

| 相邻工作 | 实质冲突判断 |
| --- | --- |
| 第一 ICML 的稀疏仿真标签证书 | 其问题是少量查询如何确定同场景其他动作的成败。若用有限分支创建安全标签、传播证书、节省仿真，直接重合；测执行后观测能否决定后续动作价值，研究对象不同。[第一项目说明](../../../ICML2027-Research/README.md) |
| 第二 ICML 的路径、行程与时序 | 已在固定场景交换路径与时间律，研究末端支持和请求/跟踪几何，并使用 NavHard 两阶段。专做保持末点的重定时、再比较执行分，重合度高。可区分对象只剩首步如何改变**后续可见场景与决策**。[路径组合计划](../../../ICML-Drive-Composition/1202-factorial-policy/PLAN.md) · [重定时计划](../../../ICML-Drive-Composition/1202-il-retiming/PLAN.md) |
| ReCogDrive 的条件表征干预 | 在冻结原生成头前修改表征、按场景选修复算子属于该项目。直接学习两阶段动作头与其可区分，但“用了同一个驾驶 VLM”本身不构成新增贡献。[稿件方法描述](../../../ReCogDrive/doc/paper/main.md) |
| candidate4 的跨行程状态匹配与视觉动作偏好交叉差分 | 对方在两个不同行程匹配可见状态，用相同 A/B 动作的四个分学习偏好差。此处原设想是在**同一父状态**执行不同命令后测后续信息和回报。若因缺少真实分支改用跨行程近邻拼接四格，主要监督将与 candidate4 重合，且合成配对无从验证原转移。[candidate4 计划](../../../ICML-2027-candidate4/1202-vla-action-head/PLAN.md) |

**处置。** 将端点口径保留为阅读 NavHard 结果时的评测注记。若将来已有独立、合规且具备实际交互回报的成组反事实数据，可优先用上述零训练检验决定是否值得重启。现有资料支持核查这种差异，尚未支持将它列为本轮论文方法。
