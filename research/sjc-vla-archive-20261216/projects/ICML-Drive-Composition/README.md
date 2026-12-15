# 自动驾驶视觉语言动作模型的行驶时序优化

研究强化学习后如何保留模型的选路和四秒行程，同时改善它提交给控制器的加减速决策。工作比较 Qwen-Drive 和公开 ReCogDrive 两套监督、强化学习规划头，在 NAVSIM 单阶段、双阶段以及 HUGSIM 反复闭环驾驶中检验时序干预。

[中文研究报告](doc/work-output/1202-factorial-policy/index.html) · [当前匿名论文与附录](1202-factorial-policy/delivery/manuscript.pdf) · [实验设计](1202-factorial-policy/PLAN.md) · [运行与盲审交接](HANDOFF.md) · [研究导航](doc/研究导航.md)

任务包为 `1202-factorial-policy/`，其中 `src/` 为本次新增方法与评估代码，`results/` 与 `logs/` 保存正式回执，`delivery/` 提供可复现实验包，`review/` 保存冻结稿与内部审读记录。原始数据和他人项目依照各自来源引用。
