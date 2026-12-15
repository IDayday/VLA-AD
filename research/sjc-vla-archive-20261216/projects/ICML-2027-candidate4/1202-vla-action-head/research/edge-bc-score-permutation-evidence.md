# 学习分数与执行候选对应的配对证据

原三 BC 混合头在 NAVTEST v1、v2 的得分为 **93.40363、92.85092**。只置换双列分数以及对应的近优候选位置后，三个固定种子在两版均下降。按 44 个录制聚类得到的六个配对区间均完全为正，表内差值是学习分数原对应减置换。评测覆盖 12,146 场，v2 有 10,040 个有效两帧舒适度单元。三个置换每一个观测都保持与原头相同的合格候选数。

| 固定置换种子 | NAVTEST v1 | 原头与 v1 配对差（95% 区间） | NAVTEST v2 | 原头与 v2 配对差（95% 区间） | Waymo RFS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 271581 | 89.67506 | +3.72857 [3.13238, 4.32272] | 89.37143 | +3.47949 [2.85017, 4.12577] | 6.85459 |
| 271582 | 90.08603 | +3.31760 [2.78877, 3.83391] | 89.90374 | +2.94718 [2.35385, 3.53083] | 7.05648 |
| 271583 | 90.10991 | +3.29372 [2.56230, 4.02784] | 89.82872 | +3.02219 [2.33198, 3.67774] | 6.85102 |

Waymo 原头 6.86094，三个置换的配对差为 +0.00635 [−0.21223, +0.22071]、−0.19554 [−0.37805, −0.02329]、+0.00991 [−0.18722, +0.20226]。Waymo 共有 479 个带评分帧，来自 478 个场景。共同评测延用针对 4 秒头的 5 秒网格适配，Spotlight 无独立分数。这一域里发生了真实动作变化，但原来的分数对应没有带来稳健 RFS 增益。

三种子在 NAVTEST 分别改选 10,903、11,129、10,994 场。分别有 7,983、8,221、8,332 场至少一路点偏移超过 0.5 米。首种子在 8 个真实冻结特征上复现部署入口，最大绝对差 3.82e−6；同 CPU 对 384 条真实输入交错测量 25 次，读出增量约 1.23 微秒每条，骨干、候选和三 BC 前向相同。唯一的航向修正版 HUGSIM 首种子在登记时固定，单卡真实回合已经通过工程门，共同正式 32 场另记科研回执。

[冻结种子与动作规则](../runtime/edge-target-explore/bc-score-permutation/frozen.json) · [逐种子动作和资格统计](../runtime/edge-target-explore/bc-score-permutation/NAVTEST/exports.json) · [v1 执行命令配对](../runtime/edge-target-explore/bc-score-permutation/NAVTEST/v1-accepted.json) · [v2 执行命令配对](../runtime/edge-target-explore/bc-score-permutation/NAVTEST/v2-accepted.json) · [Waymo 原生 RFS 配对](../runtime/edge-target-explore/bc-score-permutation/WOD/accepted.json) · [在线真实输入一致性](../runtime/edge-target-explore/bc-score-permutation/online-parity.json) · [读出计时](../runtime/edge-target-explore/bc-score-permutation/NAVTEST/readout-timing.json)
