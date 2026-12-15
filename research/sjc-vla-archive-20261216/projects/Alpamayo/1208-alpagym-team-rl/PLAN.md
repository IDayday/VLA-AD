# 团队 AlpaSim 单卡闭环 RL

基于团队 AlpaSim 0.197.0 和 SDK 2.2，先跑 Alpamayo 1.5-10B，再跑 Alpamayo 2 Edge。两轮 GRPO 均要求真实场景、组内不同回合、采样概率复算、梯度、模型权重变化和下一轮加载证明。训练设施共用仿真和奖励；策略适配器处理模型的输入和采样。先在任务包开发，再发布并在隔离环境复核。权重和场景是独立输入。删除验收回放、临时权重、缓存与开发草稿，保留设施和精简验收记录。

## 完成记录

团队发布目录为 [alpagym](/mnt/data/alpasim/0.197.0-ppu22/alpagym/README.md)。两个模型均完成独立单卡两轮训练，普通 Edge 评测入口另行复测通过。[正式报告](../doc/work-output/1208-alpagym-team-rl/report.html) · [验收数据](../1209-alpagym-async-grpo/evidence/team-publication/VERIFICATION.json)
