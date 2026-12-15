# IL 原路重定时补充实验

[内部备忘 · 奖励差异质疑与 IL 补算](analysis/internal-reward-question.md)

[实验计划](PLAN.md)记录两套预测输入、四个评测臂与验收口径。沿用历史任务包的 NAVSIM v2.2 配置、冻结时钟和预测归档。12,146 个场景于北京时间 2026-12-02 15:04 完成验收，每臂有 10,040 对用于邻帧舒适评分的相邻锚点。

- [逐场评分](results/formal/scene-scores.csv.gz)按模型、评测臂和锚点索引，含同臂邻帧锚点、贡献分项及四秒跟踪运动。
- [正式验收与配对区间](results/formal/acceptance.json)包括逐项原生对照复核、全部评测臂的场景均值和按采集会话聚类的 95% 区间。评分和评分项以百分制报告。速度、距离与纵向 jerk 分别以 m/s、m 和 m/s³ 报告。
- [完整评分回执](results/formal/score-complete.json)绑定各完整日志片段并记录末端验证。[输入一致性核验](results/input-validation.json)逐场复核归档速度和冻结方法。
- [DSW 冒烟](results/smoke-pinned/acceptance.json)使用 8 个锚点和 7 个邻帧对，对比官方逐对聚合与复用的批量实现。[DLC 提交](results/submission.json)绑定原授权节点的 CPU 验收任务。[计算池完成回执](results/pool-result.json)和 [Qwen 原生跟踪运动复核](results/formal/native-motion-parity.json)可独立核对。

运行入口位于 `src/run.sh`。评分结束后运行 `python3 -B src/summarize_il.py --output results/formal` 生成完整表和验收文件。`src/verify_input.py` 可独立复核输入归档和原研究保存的冻结方法输出。复核均读取固定的上游基准归档。

关于 v1 奖励的追问见[正式报告的训练奖励一节](../doc/work-output/1202-il-retiming/index.html#reward)。[逐场归档的配对复算](analysis/reward-audit/navtest-score-audit.json)汇总两套 RL 在 v1 的得失以及 v2 固定相邻帧舒适分后的增量。运行 `OPENBLAS_NUM_THREADS=1 python3 -B analysis/reward_mismatch.py` 可复核。ReCogDrive 的重训结果取自[作者公开的原始对照表](https://github.com/xiaomi-research/recogdrive/issues/23#issuecomment-3442037969)，五组匹配行为克隆权重的数字另存于[转录表](analysis/reward-audit/recogdrive-author-comparison.csv)。
