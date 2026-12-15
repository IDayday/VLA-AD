# 独立 G2 提案器的整轨集成对照

以原已验收的三 BC 行为参考和同一张因果观测为基础，在每套 64 条候选内用自己的两列评分、联合 ε=.008、无门 α=1/3 输出完整轨迹。固定使用基准 271011 和源研究已验收的 271012、271071、271072、271073、271074。271011 使用六分项细评分，271012 使用与自身提案器绑定的原生及软分再标定，271071–271074 各自使用训练时的软分头。不同提案器的分数不做跨模型排序或标定。

不学习集成器。整轨均值逐点平均位置和圆周航向；整轨 medoid 返回与其他五条整轨总距离最小的一条；同算力硬读出对照在各提案器保留相同 ε 和三 BC 参考，取消最后插值，再对六条硬候选取 medoid。保留原单提案器 BC 读出。新增成本为每次规划另五套候选头，共 384 条候选，三 BC 参考前向仍共享一次。固定均值与 medoid 属于机制对照，MeanFuser 已探索可学习的候选轨迹重建。[MeanFuser 原文](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_MeanFuser_Fast_One-Step_Multi-Modal_Trajectory_Generation_and_Adaptive_Reconstruction_via_CVPR_2026_paper.html)

同一组完整预测分别做 NAVTEST v1/v2，Waymo 使用已有逐位复核的 479 个因果特征和源许可的官方 RFS。先复现单提案器 BC 的旧输出及五个提案器各自已验收的旧 DrivoR 参考输出，再冻结完整集成预测。单卡真实观测用于验证部署一致性；它不代表正式闭环成绩。若读出达到 A/B 门槛，结合与基准的实质动作差异及离线证据判断是否值得向 HUG 实际控制实验推进。

| 读出 | NAVTEST v1 | NAVTEST v2 | Waymo 479 RFS |
|---|---:|---:|---:|
| 原单提案器三 BC 参考 | 93.40363 | 92.85092 | 6.86094 |
| 六套整轨 SE(2) 均值 | **93.41192** | **92.96122** | **6.95192** |
| 六套完整读出 medoid | 93.26939 | 92.78657 | 6.96043 |
| 同算力硬读出 medoid | 93.58738 | 92.52128 | 6.52882 |

均值相对单头的 NAVTEST v2 为 +0.11030，44 录制配对 95% 区间 [−0.10310, +0.31222]。Waymo RFS 同场差为 +0.09098，按类别内场景配对区间为 [−0.02174, +0.20977]。三个组合法均只满足 B 的 v2 门槛。均值在 4,426／12,146 个预测中，相对单头至少一个位置差超过 .5 m。单头当前航向修正 HUG 436 的原生 HD-Score 为 0.43088779。只有联合均值转交真实 HUG 32 门。[完整 NAVSIM 同轨评分](../runtime/edge-external/proposal-ensemble/official/TEST/paired.json) · [Waymo 官方 RFS](../runtime/edge-external/proposal-ensemble/WOD/full-paired.json)

真实 NavSafe 工程 `0027991369e05ab2` 保留实际第 0、5、8 帧的输入散列和原 LQR 接管。将在线首个 G2 特征离线送回同一推理入口，各读出误差不超过 1.91×10⁻⁶。均值的首轨相对单头有 0.92314 m 最大位置差。用该真观测批量为 1，在同一 CPU 六线程交错测量各 40 次，单头中位数 6.879 ms，六头 17.951 ms。单次计时、两版相同预测和六套原评分来源均写入交付凭据，时间不含两策略共用的 G2 编码。[单一候选的实际输入、计算和部署证据](../runtime/edge-external/proposal-ensemble/policies/proposal-ensemble-se2-mean/same-actor-proof.json)

同一均值策略完成航向修正 HUGSIM 单卡工程回合。固定 32 场的原生配对属于下一份独立结果。[真实 HUG 工程回执](../runtime/edge-evening/hugsim/corrected_heading_v1/proposal-ensemble-se2-mean/smoke/complete.json)
