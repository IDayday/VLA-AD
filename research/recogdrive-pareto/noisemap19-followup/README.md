# 从初噪反演到可执行的驾驶决策

**执行入口**　服务器 Codex 先读 [SERVER_CODEX.md](SERVER_CODEX.md)。研究人员先读 [RESEARCH.md](RESEARCH.md)。基准是 [652817a](https://github.com/IDayday/VLA-AD/commit/652817abea84c2acbe66808f79f47b742a52c5d0)，分支 `research/recogdrive-experiments`。本目录是实验设计、历史复算和新实验启动代码。没有新增模型成绩。

## 先运行可移植核验

在仓库根目录执行。第一条只需 Python 3.10+，第二条还需 NumPy。

```bash
KIT=research/recogdrive-pareto/noisemap19-followup
bash "$KIT/run.sh" audit
bash "$KIT/run.sh" test
```

| 优先级 | 研究问题 | 服务器第一轮 | 实现状态 |
|---|---|---|---|
| 首先 | [P2 确定性可达为什么难以稳定调用](protocols/P2_inversion.md) | 冻结 C2，分离反向均值与外加噪声，复核新找回目标的几何与语义保留 | 已提供四格采样函数和 2 / 32 帧单设备小试。需私有资产与真机验证 |
| 并行 | [P1 备选决策能否预测自主切换](protocols/P1_alternatives.md) | 复算主次覆盖，按车隙、道路分支、交互顺序验证标签 | 汇总已可复算，逐场重算、编辑和训练待服务器实现 |
| 并行 | [P3 给定目标时如何保持执行约束](protocols/P3_execution.md) | 核查训练标签，匹配有效监督量与控制响应 | 历史分组与失败列联表可复算，新增适配器对照待服务器实现 |

## 阅读材料

1. [原始研究设想与监督、分层探索方案](reports/01_intent.html) 讨论意图、噪声起点、条件扩散和强化学习记账。属于先导实验之前的假设。
2. [十篇论文深读与技能发现](reports/02_literature.html) 涵盖 MOSS、DSRL、MeanFuser、ManeuverFlow、DIAL、UniSteer、FRS、AnchorQ、Dynamism 与 Verify, Act, Distill，附论文链接及公式分析。
3. [三篇论文的动机、数据图和否证实验](reports/03_motivations.html) 以本次提交的数据重新分解收益，包含可用于引言的草稿。
4. [归档实验说明](../code/noisemap19/README.md) · [原始交互报告](../code/noisemap19/index.html) · [研究索引](../EXPERIMENTS.md) · [旧环境和版本](../docs/reproduction.md)。

HTML 文件可下载后本地打开。三份报告反映不同时间点的研究判断，发现表述不一致时，历史数据以锁定提交的代码、清单和汇总为准，新实验以本目录规约为准。仅看 GitHub 文件预览时，先读 Markdown 即可执行。

## 可直接交给服务器 Codex 的任务

> 读取 research/recogdrive-pareto/noisemap19-followup/SERVER_CODEX.md 和同目录 RESEARCH.md，按三份 protocols 先做归档核验、P2.1 两帧与 32 帧机制小试，并行推进 P1.1 和 P3.1。复用已配置资产，按实测结果决定后续分支。遇到缺件只标记受影响项目，继续独立任务。完成代码、测试、匿名结果、报告和可复现命令，明确区分实测、待验证和未运行，不得覆盖历史归档。
