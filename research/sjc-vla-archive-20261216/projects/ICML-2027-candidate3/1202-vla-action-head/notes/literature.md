# 选题、最近邻工作与证据边界

## 题目如何确定

在有跟踪控制器的驾驶系统中，提交的轨迹与车辆实际驶过的路径是两种量。部署时速度和加速度可观测，同一个命令在不同初态下会有不同的实际路径。我们的具体假设是，在固定精评次数下，执行路径的相似性可用于选择互补候选，或把几个候选的视觉评分修正传播给未精评的命令。真实反馈来自独立 TRAIN 或标准测试打分器，输出仍是原命令。此前关于整组奖励分母的猜想未获发布数据支持，保留于版本审计。[原生版本核对](native/README.md) · [实验设计](execution-transport.md)

| 直接相关的原始研究 | 该研究已做到的事 | 本课题需要单独验证的区别 |
| --- | --- | --- |
| Hydra-MDP、DriveSuprim 与 GTRS | 从模拟分项学习候选价值，粗筛后精排；GTRS 研究词表子采样与打分泛化。 | 在同一粗排、同一 VLM、同一查询数上比较控制器执行前后的动作几何，以及能否在查询集合外正确选动作。[Hydra-MDP](https://arxiv.org/abs/2406.06978) · [DriveSuprim](https://ojs.aaai.org/index.php/AAAI/article/download/38178/42140) · [GTRS](https://arxiv.org/abs/2506.06664) |
| 原版 NAVSIM、状态格与物理运动基元 | NAVSIM 已用 LQR 和自行车模型执行提交。状态格与运动基元规划早已研究执行可达性与路径覆盖。 | 不把使用车辆动力学或运动基元列为首创。要求证明学习式 VLA 动作头的有限视觉计算因此获益。[NAVSIM](https://www.cvlibs.net/publications/Dauner2024NEURIPS.pdf) · [状态格规划](https://www.ri.cmu.edu/pub_files/2009/7/pivtoraiko_atequal09.pdf) · [动作基元 Q 学习](https://mosi.uni-saarland.de/assets/papers/schneider-ieee24.pdf) |
| 动作表征学习、便宜与昂贵模型的误差校正 | 已有工作按动作效果定义表示，并融合不同保真度的计算。 | 关键对照是：同样的锚点、相同 VLM 精评与同一回归器下，使用真实自车状态编译的动作距离是否改善校正和最终选择。[动作表征](https://proceedings.mlr.press/v97/chandak19a.html) · [多保真计算](https://www2.stat.duke.edu/courses/Spring14/sta961.01/ref/KennOHag2000.pdf) |
| ReCogDrive、DriveIK、DriveWorld-VLA | 已分别用驾驶 VLM 与扩散策略、以未来视觉状态约束动作生成，以及潜变量世界模型进行规划。 | 本研究固定公开驾驶 VLM，单独设计可部署动作头。需要状态单独输入与视觉消融，验证前视信息的价值。[ReCogDrive](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ff7bf6014f7826da531aa50f4538ee19-Abstract-Conference.html) · [DriveIK](https://engineerjpark.github.io/NeurIPS-2026-DriveIK/) · [DriveWorld-VLA](https://proceedings.mlr.press/v306/jia26f.html) |
| RiSE-Drive、邻域扰动评分、可变候选训练 | 风险敏感打分、扰动下收益和多样化训练样本已有公开方法。 | 先用固定场景、固定候选 ID、相同预算分离真实动效、通用平滑与错误状态，再做原生政策评价。[RiSE-Drive](https://arxiv.org/abs/2611.13790) · [样本设计](https://arxiv.org/abs/2609.01799) |

DriveSuprim 公开了该有限词表在 NAVTRAIN 上的整套预计算分项。不同修订版本、采样时钟、人的罚则过滤和两帧舒适度不能互换。所有文献的数字仅作为外部参考，发布日期、传感器和主会口径可追溯至本项目的基线调查。[作者数据生成说明](https://github.com/William-Yao-2000/DriveSuprim/blob/main/docs/score_generation.md) · [本地基线调查](../../doc/work-output/1202-vla-benchmark-survey.html)

ICML 2027 的投稿要求包括匿名正文、作者对研究负责、实质性 AI 使用披露。模拟审稿不能替代实际会议评审。[征稿说明](https://icml.cc/Conferences/2027/CallForPapers) · [排版示例](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf)
