# 最终六提案器 B 的团队 NavSafe-∞ 验证

最终 B 使用一次 G2 视觉前向、同三 BC 参考和六个各自冻结的 64 候选提案器。每个提案器用自己的分数列按 ε=.008 在近优候选内选择，同一参考作 α=1/3 修正，再取六条完整 SE(2) 命令的均值。NAVSIM 完整 v2 92.9612128677 和 HUGSIM 航向修正版原生 436 场 0.4519895496 使用相同权重、插件及逐帧实际 CPU 路径。

团队 NavSafe 复用已验证的 PPU 重建、原生相机视图、同步观察、控制和评分。按原有冻结种子与场景启动，摄像头和车状态在各对照首帧逐场复核。真实 DSW 观测上的首个计划由 HUG 插件以单 CPU 线程逐位复现。正式节点使用提前固定的 16 场门，随后两组各 132 场的单卡单场长场优先共池。四个 66 场子组和总共 280 场的名单与单提案器 B 相同。登记这一全量确认时已知 HUG 和 NAVSIM 成绩，部署规则保持相同。

正式比较列原64、原生 G2 专家和同三 BC 的单提案器控制。单提案器的队列独立完成后才生成完整六提案减单提案的同场区间，严禁用工程短片或预定门代替全量。固定16没有根据即时分数重选 B 或控制器。

## 固定 16 场的原生回执

最终 B 的 DS 为 55.4868。与同三 BC 单提案、原 64 和原生 G2 专家在全部 16 个完全同场首帧配对的差值分别是 +8.7929、+3.6131、−3.0127。最终 B 的 16 场均有原生评分，其中 5 场达到原生成功判定，终止原因为 11 场驶出、2 场责任碰撞、3 场到达终点。成功判定使用原生字段，和终止原因分别统计。两组 132 场按照固定队列继续，16 场结果只描述这一门的样本。

[原生16场匹配](../runtime/edge-external/navsafe/ensemble-final-b/matched-gate/complete.json) · [16场逐条原生分数](../runtime/edge-external/navsafe/ensemble-final-b/matched-gate/paired-scenes.csv)

## 同场完整 280 场

最终 B 的团队原生 DS 为 **58.064764**，280 场全有有效原生评分。相对同三 BC 的单提案器只高 0.112 分，区间跨零。相对同生成器原 64 硬赢家和原生 G2 专家均下降。区间按原始 43 个录制配对重抽样。

| 对照 | 同场 DS | 六提案 B 减对照 | 95% 配对区间 |
| --- | ---: | ---: | ---: |
| 同三 BC 单提案 | 57.953057 | +0.111707 | [−2.180196, 2.300273] |
| 原 64 赢家 | 62.931354 | −4.866589 | [−8.057921, −1.490092] |
| 原生 G2 专家 | 64.739846 | −6.675082 | [−9.752876, −2.995743] |
| 同源原软混 | 60.518157 | −2.453393 | [−5.316464, 0.720915] |

最终 B 有 124 场原生成功，终止原因为 100 场驶出、51 场责任碰撞、9 场非责任接触、120 场到达终点。固定 16 工程组的正差没有延续至整个总体。本模型的 HUGSIM 航向修正版 0.451990 与 NavSafe DS 58.064764 来自各自的完整原生闭环。

[280 场同帧及原生配对回执](../runtime/edge-external/navsafe/ensemble-final-b/matched-full-with-single/complete.json) · [逐场原生分数](../runtime/edge-external/navsafe/ensemble-final-b/matched-full-with-single/paired-scenes.csv)

### 路线进展与违规因子的同场分解

每场 DS 的原生字段包含路线完成百分比和违规乘数。取两个进展值的均值乘以违规因子差，两个违规因子的均值乘以进展差，再计入记录分数的舍入残差。五臂各 280 场均含三项字段。原生 DS 与乘积的最大单场绝对差为 0.005161 分，三个主要配对的平均残差绝对值均小于 0.00015 分。

| 六提案 B 对照 | 路线进展项，DS 分 | 违规因子项，DS 分 | 驶出／责任碰撞／原生成功，B 减对照场次 |
| --- | ---: | ---: | ---: |
| 同三 BC 单提案 | +0.791 [−1.009, 2.522] | −0.679 [−1.619, 0.305] | −4／+6／+1 |
| 原 64 赢家 | −3.943 [−6.701, −1.064] | −0.924 [−2.044, 0.081] | +5／+7／−14 |
| 原生 G2 专家 | −6.258 [−8.963, −2.933] | −0.417 [−1.582, 0.756] | +16／+1／−13 |

相对专家，21 场是专家到达终点而 B 驶出。原 64 赢家到达终点时，有 15 场 B 以责任碰撞终止，9 场以驶出终止。区间按 43 个源录制配对重抽样。105 个重建为分组的区间与逐场事件交叉表另见回执。上表分摊各策略独立闭环得到的分数差。

[官方分项与配对区间](../runtime/edge-external/navsafe/ensemble-final-b/matched-full-with-single/native-score-decomposition.json) · [各场进展、乘数、事件和哈希](../runtime/edge-external/navsafe/ensemble-final-b/matched-full-with-single/native-score-decomposition-scenes.csv)

[双基准身份](../runtime/edge-external/navsafe/ensemble-final-b/B-eligible.json) · [真实 DSW 输入和 LQR](../runtime/edge-external/navsafe/ensemble-final-b/exact-dsw-handoff-reuse.json) · [原固定场景和派发顺序](../runtime/edge-external/navsafe/ensemble-final-b/shared-schedule.json) · [生产队列及完整回执路径](../runtime/edge-external/navsafe/ensemble-final-b/queue.json) · [真实 NAVSIM 单帧 CPU 完整资格](../runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/service-exact-complete.json)
