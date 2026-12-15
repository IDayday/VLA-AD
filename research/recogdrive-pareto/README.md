# 何时需要谨慎？面向端到端驾驶的情境化安全与通行效率权衡

*When Is Caution Warranted? Learning Context-Dependent Safety–Progress Trade-offs in End-to-End Driving*

**研究问题**　在既定交通情境中，规划器如何识别为满足驾驶约束而必要的谨慎，并减少仍有合规替代方案时的通行损失？

本目录记录基于 ReCogDrive 的 Pareto GRPO 研究。以 2026 年 12 月 15 日北京时区 13 时 27 分为进度截点，联合训练纳入截至第 11,298 步的全部已完成评测。单一主干、单个决策头，NAVSIM V1 navtest S0 共 12,146 个场景。允许使用 navtest 开发和选点。**结果不能作为独立盲测或真实道路安全证明。**

| 研究材料 | 可以核对的内容 |
|---|---|
| [论文主线与中英文摘要](docs/paper.md) | 应用背景、一个科学问题、三项贡献与证据边界 |
| [相关工作与定位](docs/related-work.md) · [BibTeX](docs/references.bib) | 风险与决策、生成式规划、扩散强化学习、偏好对齐 |
| [正式方法与先导变体](docs/method.md) | 三个模块的关系、数学定义、联合训练和推理 |
| [实验进展与研究判断](docs/experiments.md) | 长训轨迹、独立贡献、组合效应、反例及下一步 |
| [代码、输入与复现](docs/reproduction.md) | 数据格式、训练入口、评测协议、统计重算与限制 |
| [原始汇总表与字段说明](results/README.md) | 38 个正式检查点、145 组评测条件、154 个配对比较 |

## 当前结果

| 实验 | PDMS | 比较口径 |
|---|---:|---|
| C2 冻结主干 + 安全余量单头 | **91.7449** | 32,768 个拟合场景，种子 90314。该配方三个种子平均 91.6994，对照为 91.6270 |
| C2 完整方案联合训练 | **91.6484** | 联合第 9,684 步，累计 RL 第 24,684 步，同步主干关闭修正为 90.3588 |
| E170 完整方案联合训练 | **90.9326** | 从自训 IL 直接开始，联合第 7,263 步 |

冻结主干试验中的最高分距 93 仍差 1.2551 分。与联合训练最高分的场景配对差为 +0.0966，95% 区间为 [−0.2315, +0.4572]。两组训练条件不同。当前最清晰的增益来自同检查点启用单头修正。新增探索和偏好规则对总分的独立贡献仍需等预算验证。

![两条联合训练路线](figures/joint.svg)

## 从材料到代码

在本目录下，使用 Python 3.10 及 NumPy 执行下列命令即可重算配对结果、生成图表并核对归档。完整训练另需仓库环境、模型与 NAVSIM 缓存。

```bash
python tools/analyze.py
python tools/figures.py
python -m unittest discover -s tests -v
```

[主方法](code/whole15/model.py) · [偏好规则](code/seek93/proposals.py) · [噪声反射](code/unity14/reflect.py) · [修正头](code/heads.py) · [异步联合优化](code/wait15/pending15.py) · [正式训练入口](code/train.py)

研究基线为本仓库提交 [870d716](https://github.com/IDayday/VLA-AD/tree/870d7167b17889dbdc89d1517f428cd8d8ee083d)。所有新增文件位于本目录。保留必要的算法与统计代码，排除训练集、逐场景标识、缓存、权重、作业凭据及集群控制脚本。
