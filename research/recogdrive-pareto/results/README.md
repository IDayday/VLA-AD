# 实验数据字典

[实验解释](../docs/experiments.md) · [重算脚本](../tools/analyze.py)

| 文件 | 记录与单位 |
|---|---|
| [joint.csv](joint.csv) | 38 个联合训练评测点。joint 为联合步数，cumulative 为 IL 之后累计 RL 步数。base 是关闭局部头的 PDMS，correction 为开启减关闭 |
| [pretraining.csv](pretraining.csv) | C0 至 C3 共 92 条历史评分。各组训练时长不同 |
| [scores.csv](scores.csv) | 145 组评测条件的完整均值。同一模型在不同实验中作为对照时可重复出现 |
| [sessions.csv](sessions.csv) | 145 × 44 行匿名聚合量。每行是同一会话的场景数和七个分数的**和**，分数单位为百分制。无场景标识和预测 |
| [effects.csv](effects.csv) | 154 项配对对照。mean_a、mean_b 是被比较的量，PDMS 等列是 A 减 B，lo 和 hi 为 95% 区间。交互项的 A、B 已是组内差值 |
| [pairs.csv](pairs.csv) | 三组先导训练各 64 次更新。active 为有效偏好对计数，possible 为可供比较的 256 对 |
| [probe.json](probe.json) | 512 个训练场景中的 2,048 对候选，按 137 个会话分析。change 与 interaction 数组依次为百分点差及上下界。flip 指仅胜者合规 |
| [motivation.csv](motivation.csv) | 五个主干、三种 EP 门槛。admissible 为合规原计划，progress_opportunity 为存在合规增益的计划，opportunity_then_violation 为其中存在更大失效动作的计划 |

## 键和对照

- `C2/9684/full` 表示含 15,000 步训练历史的 C2 路线在联合第 9,684 步的完整策略。把 full 换为 base 即关闭头。
- `C2_15000/32768/90314/reserve` 分别编码冻结主干、拟合场景数、头部种子和标签配方。此处 joint 仅表示两项单头改动合用。
- `pilot/Relative` 等只含裸主干。A1B1 为单独的 16+4 组。与 N16 的差值放在 unequal_budget 下。
- `budget/8192/1280` 表示固定 8,192 个训练场景并延长到 1,280 步，种子 90312。相同步数的另一个场景规模使用原十轮训练记录。
- `mean_of_3` 先在相同场景平均三次拟合的分差，再统计会话波动。交互定义为两项合用减安全余量减关键对加原头。没有合并权重或模型输出。

重采样种子为 20261213，以有放回方式抽 44 个会话，分子为抽到的会话总分差之和，分母为抽到的场景数之和。重复 10,000 次，取 2.5% 与 97.5% 分位数。不能直接对会话均值作简单平均。样本回放中仅统计训练信号的一组使用独立随机种子 1414233。navtest 已用于开发与选点，不具备独立盲测性质。
