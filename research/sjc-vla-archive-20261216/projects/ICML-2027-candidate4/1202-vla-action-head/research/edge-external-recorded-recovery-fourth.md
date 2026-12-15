# 固定记录恢复头能增加多少可选动作

在原先已封存的 128 个 FIT 和 64 个 DESIGN 真偏移源场上，保留原三条实际下发的 4 秒整轨及其原生 IDM 分数，只追加一条公开记录恢复示范拟合的 G2 学生四权重均值整轨。偏移图像、查询、辅助状态、绝对时钟及对应偏移缓存均复用同场已签数据。两场真实偏移先逐项复现了原六 BC 硬均值的原生动作、状态散列与分数。

源指标为同一 IDM/PDM 下关闭人类过滤及不计跨帧舒适的诊断分。比较 4 轨最大值较原 3 轨最大值的差、第四轨独赢和超过 3/10 分的频数、固定恢复轨直接替换的表现。违规分别统计 DAC、责任碰撞、TTC、行驶方向与交通灯。同分保留原轨。按原始录制配对重抽样。FIT 曾用于该恢复头训练，DESIGN 没有用于梯度拟合，曾用于上游源域观察。当前结果只判断动作库空间，目标 NavHard 的双阶段协议、选择器泛化和闭环得分仍需各自验证。

- [固定记录恢复部署](../runtime/edge-source-recovery/policies/recorded-recovery-mean/hug-entry.json)
- [两场原生复现](../runtime/edge-external/offset-native-IDM/recorded-recovery-fourth/design-engineering/complete.json)
- [源域比较回执](../runtime/edge-external/offset-native-IDM/recorded-recovery-fourth/complete.json)
