# 原生 G2 教师扩量与同帧录制监督

同样的原三 BC、六分项 64 候选、ε=.008、α=1/3 在两个臂各完成 1,541 次更新。三个种子各见同一组 49,286 条实际观测。17,475 条原 TUNE 科研记录、5,120 条清帧和 2,048 条真偏移上的监督分别来自实际原生 G2 下发计划与同帧录制未来，另外 24,643 条训练源普通重放在两臂都使用录制未来。TUNE 已计入训练。全量 NAVTEST 和原 NavHard、NavSafe 名册在 token 和原录制两级交集均为零。

| 策略 | 原生 NAVSIM v1（12,146） | 原生 NAVSIM v2（12,146） | 正式 Waymo RFS（479） | Waymo ADE4（米） |
| --- | ---: | ---: | ---: | ---: |
| 原生 G2 教师续训 | 93.385116 | 92.804051 | 6.898911 | 1.9521 |
| 同帧录制续训 | 93.474170 | 92.929885 | 6.855104 | 1.9707 |
| 原三 BC | 93.403630 | 92.850918 | 6.860938 | 1.9712 |

教师减去录制的 NAVSIM v1/v2 差分别为 −.08905 / −.12583，按原录制重采样的 95% 区间是 [−.17471, −.01035] / [−.22020, −.02551]。两臂有 9,850 条下发计划至少一点相差超过 5 厘米。Waymo 同场教师减去录制 +.04381 [+.00604, +.08271]，限制在完整历史 478 条覆盖后 +.04459 [+.00721, +.08506]。教师减去原三 BC 的 Waymo RFS +.03797 [−.00368, +.08169]。这两份策略以 v2 达到 B 准入；共同的 HUGSIM 原生面板还在计划内。

在线交付用实际训练权重、同一个 G2 和固定读出。第一份 PPU 离线输出与生产 CPU 演员有约 .233 毫米的最大数值差，被桥接验收拒绝，随后由生产 CPU 演员完整重出正式 NAVTEST，两版读取同一批实际动作。六个复核样本的离线批处理与线上单条最大绝对位姿差 3.815e-6 米或弧度。

- [来源和真实轨迹签名](../runtime/edge-external/bc-g2-teacher-continuation/source-bound.json) · [教师与录制轨迹差](../runtime/edge-external/bc-g2-teacher-continuation/source-label-contrast.json)
- [DLC 六条真训练回执](../runtime/edge-external/bc-g2-teacher-continuation/trained/complete.json) · [NAVSIM 全量配对和区间](../runtime/edge-external/bc-g2-teacher-continuation/official/TEST/complete.json)
- [Waymo 官方计分和区间](../runtime/edge-external/bc-g2-teacher-continuation/WOD/complete.json) · [原生 CPU 实际动作核对](../runtime/edge-external/bc-g2-teacher-continuation/official/TEST/online-bridge.json)
