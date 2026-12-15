# 换成 G2 教师参考提高轨迹一致性，但源域非劣性未通过

四个拟合条件各四次训练均有原验收。两种直接参考同为 5,120 个源 A 输入、初值、种子和12轮训练。数据同模型组只改教师动作。比较时同一六分项生成器与评分器前向一次，两种读出各换同容量参考或原三头参考。旧三头真实逐场命令用于原样对照；所有分数由实际新预测重放。[登记](edge-matched-teacher-reference.md) · [权重与输入签名](../runtime/edge-matched-teacher-reference/source-freeze.json)

| G2 参考相对同容量 DrivoR | 全 B 6,843 场 | 独立 C 6,895 场 |
| --- | ---: | ---: |
| 硬近邻的记录 ADE 改善，米 | 0.071 [0.050, 0.100] | 0.066 [0.042, 0.102] |
| 插值的记录 ADE 改善，米 | 0.245 [0.191, 0.306] | 0.265 [0.218, 0.324] |
| 硬近邻的 PDMS / 完整 ePDMS | −0.045 / +0.096 | −0.049 / +0.028 |
| 插值的 PDMS / 完整 ePDMS | −0.883 / −0.343 | −0.914 / −0.257 |

硬近邻的 B PDMS 相对同容量参考的配对区间为 [−0.116, 0.017]，相对原三头参考为 [−0.107, 0.036]。C 相对原三头硬近邻为 [−0.118, −0.015]。源判据要求原生双协议相对两个对照的下界不低于 −0.10。因此 B 保留空提名，C 记录相同结论，未登记额外目标验证。v2 有效跨帧舒适为 B 5,675、C 5,750。配对单位为 B 22 或 C 23 个完整录制。[B 锁定与逐项原生分](../runtime/edge-matched-teacher-reference/frozen-B.json) · [独立 C 原生验收](../runtime/edge-matched-teacher-reference/source-accepted.json)

A 原生专家的 5,120 个训练覆盖诊断和另一个 2,048 同时偏移状态对独立列出。偏移状态中插值发令相对同容量 DrivoR 的 G2 教师 ADE 由 1.924m 降到 1.652m，记录动作 ADE 从 2.108m 降到 2.032m。这说明两种参考确实改变了命令与行为样本的接近度。偏移 B/C 原始状态抽取还在既定队列，既有偏移缓存没有可用的原生反应式指标，以上 ADE 不提供闭环驾驶结论。[A 训练覆盖诊断](../runtime/edge-matched-teacher-reference/A-fit-agreement.json) · [A 同时偏移的逐臂结果](../runtime/edge-matched-teacher-reference/source-offset-fit.json)
