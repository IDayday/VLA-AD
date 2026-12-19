# ReCogDrive 实验记录

[原研究综述](README.md) · [初始模型与复现环境](docs/reproduction.md)

| 日期 | 实验和开发代码 | 数据与范围 | 结论 |
|---|---|---|---|
| 2026-12-19 | [初噪、反演、局部扰动与控制训练](code/noisemap19/README.md) · [核验程序](code/noisemap19/validate_public.py) | NAVSIM 多可行解、DriveSTA，3,192 个不同 NavTrain 场景，E1–E4 和补测 | C2 在确定性 DDIM 下反演找回 4,087 个先前漏检目标。切回常规推理后，16 次中至少命中一次的仅 3 个。显式指令改善贴合度，但五项通过率下降。 |

每轮记录实验设计、代码、匿名结果、分析与复核方法。数据和基础权重需要单独准备。

## 652817a 后续研究与服务器任务

[三篇论文的研究依据、材料和实验设计](noisemap19-followup/README.md) · [服务器 Codex 执行入口](noisemap19-followup/SERVER_CODEX.md) · [历史数据二次复算](noisemap19-followup/audit.py)

优先拆分反演迁移中的均值路径与随机增量，另行验证备选决策覆盖和给定意图下的约束保持。新任务与历史实测分开记录。当前仅提供设计、核验和小试代码，未新增服务器实验成绩。
