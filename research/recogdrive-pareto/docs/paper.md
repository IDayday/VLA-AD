# 何时需要谨慎？面向端到端驾驶的情境化安全与通行效率权衡

[总览](../README.md) · [相关工作](related-work.md) · [方法](method.md) · [实验证据](experiments.md)

## 摘要

在跟车、汇入和交叉口通行中，适时减速可以避免冲突，过度减速却可能损失通行机会。仅观察一条安全通过的轨迹，很难判断减速在多大程度上是必要的。本文研究端到端驾驶策略如何识别满足驾驶约束后仍可恢复的通行进度。我们在同一交通观测下构造局部替代行为，通过共享扩散去噪前缀控制候选间的变化，依据驾驶约束与通行进度的联合变化学习成对偏好，并将局部行为的仿真后果用于训练轻量决策头。主策略与决策头协同更新，部署时只需一次规划和一次局部决策。在 2,048 个未参与局部头拟合的场景中，C2 主干有 1,956 条原始计划满足预设约束，其中 995 条存在可提高进度的合规替代方案，297 条在进一步推进时又出现约束失效。在 NAVSIM V1 的 12,146 个 navtest 场景中，联合训练候选的 PDMS 达到 91.6484，关闭同一检查点的局部修正后为 90.3588。分项结果同时表明，部分进度收益伴随碰撞时间指标下降。研究提示，学习何时以及在何种范围内改变行为，是理解端到端规划中安全与效率权衡的一个可检验切入点。

## Abstract

A vehicle that yields early may avert a conflict or forgo an opportunity to proceed. Observing a single collision-free trajectory provides little evidence about how much caution was necessary. We study how an end-to-end planner can identify progress that remains attainable under driving constraints. We construct paired alternatives from a shared diffusion prefix, derive preferences from changes in constraint satisfaction and progress, and train a lightweight local policy on simulated consequences of bounded adjustments. The planner and the local policy are optimized together, while inference requires one plan and one local decision. Among 1,956 admissible plans from a fixed backbone on a local-policy holdout, 995 admit a feasible improvement in progress. For 297 of these plans, a larger adjustment violates at least one constraint. On 12,146 NAVSIM v1 navtest scenarios, a selected joint checkpoint scores 91.6484 PDMS, compared with 90.3588 when its local policy is disabled. Gains in progress coexist with a reduction in the time-to-collision score. These findings motivate explicit evaluation of both the opportunities a planner recovers and the constraints it compromises. Navtest was used for model selection.

## 1　研究背景

交叉口前的两次减速可以有几乎相同的速度曲线，却有完全不同的决策价值。在一次通行中，若车辆维持速度，就会与横穿交通参与者同时到达冲突区。另一次通行中，对方已经离开，较小幅度的减速也足以平稳通过。两条已执行轨迹都可以得到较好的碰撞与舒适性评价。真正区分两次决策价值的是当时**还存在哪些选择，以及改变行为将带来怎样的后果**。

风险敏感规划和路口决策研究已指出碰撞风险、感知不确定性与过度保守之间的张力。[Noh, 2019](https://ksp.etri.re.kr/ksp/article/read?id=59516) 和 [RAP](https://proceedings.mlr.press/v205/nishimura23a.html) 分别从决策机制与风险预测讨论了这一问题。生成式端到端规划使我们能够在同一观测下采样并比较多条轨迹。随之而来的困难是，独立采样可能同时改变绕行意图、速度和几何路径；两个总分之间的差异很难归因于某一项行动。要判断一次让行是否必要，学习机制需要同时观察维持约束的进度机会和继续推进的潜在代价。

## 2　一个研究问题

> 在既定交通情境中，规划器如何识别为满足驾驶约束而必要的谨慎，并减少仍有合规替代方案时的通行损失？

令原计划为 $\tau_0$，可考察的局部替代集合为 $\mathcal A(\tau_0)$，约束检查为 $C$。对通过检查的原计划，定义可观测的局部进度缺口

$$
G(s,\tau_0)=\max_{\tau\in\mathcal A(\tau_0),\ C(s,\tau)=1}
[\mathrm{EP}(s,\tau)-\mathrm{EP}(s,\tau_0)]_+ .
$$

该量用于刻画动机。有限候选集合限制了可发现的改进，未搜索到替代动作无法证明谨慎必不可少。对约束失效的原计划，单独考察恢复合规的可能性。所有替代行为都在日志回放环境中评分，其他参与者的行为不会因自车行为而重新生成。

## 3　动机证据

![同一场景中的通行机会与约束失效](../figures/opportunity.svg)

固定 C2 第 15,000 步主干，在同一组 2,048 个局部头留出场景上，以零位移为参考，沿局部预测航向检查九个正向幅度。在原计划通过约束、调整后仍通过约束、EP 至少提高 0.02 且 PDMS 提高超过 0.003 的条件下，符合要求的计划占 995/1,956。对其中 297 条，存在幅度更大且至少一项检查失效的替代计划。提高 EP 门槛到 0.05 后，上述两项计数仍有 890 和 265。该对照支持研究行为幅度与情境的关系。它也提醒我们，统一奖励更快通行可能在同一个场景中同时鼓励有益和有害的行为。

这一诊断还覆盖另外四个主干，见[分层计数](../results/motivation.csv)。留出仅针对局部头拟合；这些场景可以参与主干强化训练，因此未用其估计主干泛化能力。

## 4　三项拟议贡献

1. **问题刻画。** 将谨慎的必要性转化为同一观测下的局部替代行为比较，分别测量可恢复的通行进度与新增约束失效，使两种后果在同一场景中可以共同出现。
2. **学习机制。** 以共享去噪前缀构造可比候选，用驾驶约束筛选偏好，并把局部调整后的后果反馈给主策略。三部分共同服务于行为改变的后果评估。具体技术边界见[方法](method.md)。
3. **实证辨析。** 通过同检查点开关、固定数据和步数的交叉实验，以及按会话配对的统计，区分采样覆盖、有效偏好数量与最终驾驶表现。新增监督密度并不必然带来更高分数。

## 5　投稿前需要补齐的证据

应在相同初始化、轨迹评分预算与训练步数下完成三模块消融，报告完整组合相对逐项关闭时的分差。现阶段可以报告选定检查点的实测表现和对机制的分析。对全局最优、真实驾驶安全、人类偏好一致性和不同协议下的泛化均应保留判断。论文定稿应额外采用独立选模与外部评测。
