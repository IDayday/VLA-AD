# 相关工作与论文定位

[总览](../README.md) · [BibTeX 文献库](references.bib) · [方法与实现](method.md)

以下文献按研究问题组织。带 arXiv 链接的条目按所引版本列出，会议或期刊归属以相应出版页面为准。

## 1　风险、不确定性与通行效率

自动驾驶决策需要处理未来交通行为的不确定性并满足车辆动力学和道路规则。[Schwarting 等的综述](https://www.annualreviews.org/content/journals/10.1146/annurev-control-060117-105157)系统梳理了从决策到运动规划的联系。[Noh 的交叉口决策研究](https://ksp.etri.re.kr/ksp/article/read?id=59516)把过度保守与碰撞防范置于同一决策问题中。[RAP](https://proceedings.mlr.press/v205/nishimura23a.html)进一步指出，有限样本的预测可能低估低频危险事件，并研究如何使预测服务于下游风险敏感规划。

这些研究为本文提供了两个出发点。第一，通行损失有时反映对风险的合理应对，仅依据低进度无法判断保守是否过度。第二，有限样本下观察到可行轨迹也不足以保证实车安全。因此，我们将结论限定在可观察的候选集合及给定仿真协议中，明确报告每次进度收益伴随的约束变化。

## 2　从生成多样性到可比较的行为变化

[Diffusion-Based Planning with Flexible Guidance](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5c0cd43063f087eb32e572d040a19cd2-Abstract-Conference.html)探讨如何用引导机制使生成规划适应多种目标。[ReCogDrive](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ff7bf6014f7826da531aa50f4538ee19-Abstract-Conference.html)连接视觉语言理解和连续扩散规划，并通过 DiffGRPO 改善规划策略。[DiffusionDriveV2](https://arxiv.org/abs/2512.07745)引入尺度自适应噪声及锚点内外的组相对学习。[DIAL](https://arxiv.org/abs/2605.12625)通过意图条件采样与跨意图强化学习保持语义多样性。

这些工作说明，改变候选的生成机制能够改变强化学习看到的经验。本文进一步关心同一行为意图内的变化。若一个候选变更了路径，同时又改变接近冲突区的速度，两条轨迹的奖励差就可能来自多个因素。我们固定部分生成历史，在相同前缀下比较末步扰动的后果。共享前缀能减少变化来源，不能保证语义意图完全相同。

## 3　扩散策略的探索与信用分配

[DeepSeekMath](https://arxiv.org/abs/2402.03300)提出的 GRPO 利用组内相对回报构造更新信号。[DPPO](https://arxiv.org/abs/2409.00588)研究通过策略梯度优化扩散控制策略。[BranchGRPO](https://proceedings.iclr.cc/paper_files/paper/2026/hash/233d16f17f809981763db2f01b7f9603-Abstract-Conference.html)在生成任务中通过树状展开复用前缀，并研究分支间的信用分配。[Antithetic Noise in Diffusion Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/20b6b87ca17792337f414d948af7b0e8-Abstract-Conference.html)分析初始噪声与其相反数形成的依赖结构。

本文借鉴共享前缀和相关采样的思想。反射方向由预测运动方向、物理量归一化和去噪方差共同确定。在相同训练预算下，我们分别计数两条可行轨迹之间的进度差异、合规与失效之间的约束差异。噪声反射、分支复用与 GRPO 本身都有先行工作。拟验证的贡献集中在驾驶约束如何决定有价值的局部比较，以及这些比较如何作用于部署策略。

## 4　人类偏好、规则偏好与行为后果

[Christiano 等](https://proceedings.neurips.cc/paper_files/paper/2017/hash/d5e2c0adad503c91f91df240d0cd4e49-Abstract.html)利用人对行为片段的比较学习奖励。[DPO](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)提供基于参考策略的成对优化方法。在驾驶领域，[DriveDPO](https://proceedings.neurips.cc/paper_files/paper/2025/hash/750337e1301941f81ae31a90e0a1c181-Abstract-Conference.html)将模仿相似度与规则安全评分引入策略学习，并实施轨迹级偏好对齐。[Plan-R1](https://proceedings.iclr.cc/paper_files/paper/2026/hash/28a80012e6f564c0cc8e7661e1db83fe-Abstract-Conference.html)将行为学习与安全、可行性原则的对齐分阶段处理。

本研究区分两类监督来源。C2 预训练采用 AI 代理判断，以小规模盲评拟合近似偏好。联合训练对同前缀候选使用规则比较，并直接优化最后一次条件转移的相对似然。后者没有采集人类标签，也不学习通用的人类偏好模型。论文中将其称为仿真偏好监督。能否贴近人的判断仍需独立的人类评价。

## 5　局部策略适应与评测边界

[Model-Based Policy Adaptation](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b3ea354dbda9579b4e134421bab6449-Abstract-Conference.html)利用几何一致的模拟与反事实轨迹研究闭环适应。[NAVSIM](https://proceedings.neurips.cc/paper_files/paper/2024/hash/32768f7faf1995026ef9821c696f3404-Abstract-Datasets_and_Benchmarks_Track.html)提供了基于真实日志的非反应式仿真评测。本文在训练期评估一组有限的局部动作，再把评价信息压缩到一个推理时不访问仿真器的决策头中。该设置允许对同一输入、同一基础轨迹进行成对开关评测，但无法观察其他参与者对自车改变行为后的反馈。

## 6　最接近的比较维度

| 既有切入点 | 本文重点 | 能推翻当前解释的实验 |
|---|---|---|
| 锚点或意图多样性 | 同一前缀内是否能获得更有用的进度与约束比较 | 固定候选评分数后，普通重采样取得相同或更高收益 |
| 路径级安全偏好 | 偏好对中的进度代价是否合理，能否恢复不合规行为 | 等量随机偏好达到相同收益，或规则使碰撞相关指标恶化 |
| 训练期或部署期的策略适应 | 单头能否从可观测特征预测适当的局部调整 | 相同容量与步数下，新效用设计的增益不能跨种子或主干复现 |
| 非反应式仿真 | 明确不同候选在固定日志中的后果 | 更强交互条件下收益消失，表明日志回放解释的外推有限 |

此表用于约束论文论断。不同骨干、数据以及评测协议下的公开分数不宜直接用于判断本方法是否领先。
