# 原始资料与实现来源

阅读日期：2026-12-29。下面区分来源的既有方法与 R39 提议，来源任务上的结果不代表本项目成绩。

- [DIAL 原论文 v2](https://arxiv.org/html/2605.12625v2)：用户指定的主要算法基线；采用意图条件 CFG SFT 与跨意图 GRPO，原评测是 WOD-E2E/RFS。NAVSIM V1 迁移需明确标签、奖励和实现差异。本轮以自身 K=1 PDMS 优化为目标，不要求训练配置对齐 DIAL。

- [PACE-GRPO 原论文](https://arxiv.org/html/2612.17766v1)：机器人任务中，直接输出扰动、跨动作/决策保持扰动、短窗口探索；最后一次网络调用上的 Gaussian score 是 surrogate，并不是完整生成链密度。本方案借用结构化探索，未照搬输出坐标偏移或成功混合组筛选。
- [PlannerRFT 原论文](https://arxiv.org/html/2601.12901v1)：场景条件探索策略与扩散规划器分别优化，使用 nuMax/nuPlan 闭环；其 lateral/longitudinal guidance、PPO 和 trajectory 优化不能直接当成本项目 NAVSIM 结果。
- [Flow-GRPO 原论文](https://arxiv.org/abs/2505.05470)、[官方实现](https://github.com/yifan123/flow_grpo)：为 flow 策略构造可计概率的随机转移。R39 的控制时间相关协方差是新提议，有限步分布与原生 ODE 的差异需要实际评测。
- [Alpamayo 2 Edge 代码](https://github.com/NVlabs/alpamayo2-edge)、[模型说明](https://huggingface.co/nvidia/Alpamayo2-Edge)：Cosmos 3 Edge 视觉/语言骨干，原生连续动作专家使用 flow matching；本轮优先保留已有动作专家。
- [Edge 联合 SFT 配方](https://github.com/NVlabs/alpamayo-recipes/tree/main/recipes/alpamayo2edge_sft)：本轮 `joint39.py` 的训练结构与因果 KV 裁剪适配自该配方。原始源码版权属于 NVIDIA CORPORATION & AFFILIATES，Apache-2.0；本轮修改为保留动作到 VLM prefix 的梯度，不修改共享源文件。
- [既有标签说明](../noisemap19-intent-labels/README.md)、[R33 语义定义](../noisemap33-replay/SEMANTICS.md)：明确旧几何代理、地图证据与不可观测情况。直接读取已有材料，不执行其中历史校验程序。

本轮不推断“现有权重已适配 NAVSIM”。SJC 的原版权重、相机接入和已存在的训练配方分别是不同资产；必须在 R39 的真实数据路径上完成前反向和正式评分后再报告兼容性及成绩。
