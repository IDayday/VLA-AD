# GTRS 参考教师的同配方 DrivoR 对照

同骨干 G2 和原始 64 个提案下，用已完成的 DrivoR 85k 行为教师版本替换 GTRS 离线教师，其余保持同配方。两臂都用 5,120 个真实 NAVTRAIN 和 2,048 个 SimScale FIT 源场、相同初始化、宽度 192、优化器、训练轮数，以及 20% 记录监督和 80% 各自教师监督。部署同用联合 ε=.008、参考轨迹插值 .20，确认采用同一原生 G2 模型。合格的 GTRS 源读出独立锁定，DrivoR 对照只变更教师标签和由此产生的学生权重。 [控制冻结与原训练证据](../runtime/edge-external/gtrs-teacher/matched-students/matched-drivor-a20/frozen-policy.json)

| 同一 12,146 个因果 NAVTEST 输入 | GTRS 教师学生 | DrivoR 教师学生 | GTRS − DrivoR [95% 录制区间] |
| :-- | --: | --: | :-- |
| 原生 v1 | 93.40250 | 94.12569 | −0.72319 [−0.86072,−0.57705] |
| 原生 v2 | 92.38399 | 92.51843 | −0.13444 [−0.44835,+0.15741] |
| 原生 DAC，两协议 |  |  | +0.11526 [−0.03094,+0.26473] |
| 原生 v2 进展 |  |  | −2.35008 [−2.60674,−2.07856] |

11,855 个完整下发轨迹的任一点最大位置差超过 10 厘米，逐场最大距离的均值为 1.515 米。DrivoR 对照本身同时达到完整 NAVSIM 的 A、B 门。两种教师学生对同个原生 NavSafe 工程场的 f0/f5/f8 相机、历史与状态指纹逐项通过，DrivoR 工程回合有七次真实决策，控制器完成接管，发令不同。闭环正式报告按同场原64、原生专家与此同容量对照分别结算。此对照的正式闭环尚须等候 GTRS 现有主分片达到相应准入。 [全量 NAV 配对](../runtime/edge-external/gtrs-teacher/matched-students/matched-drivor-a20/official/TEST/matched-teachers.json) · [真 PPU 工程短门](../runtime/edge-external/navsafe/drivor-matched-gtrs-a20/dsw-v1/matched-input-dsw.json)
