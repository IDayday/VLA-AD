# GTRS 离线教师及合格读出的正式 NAVSIM 对照

三个同容量参考头在相同 5,120 个真实 NAVTRAIN 观察和 2,048 个 SimScale 源偏移观察上学习，初始化、损失、顺序、头宽和训练轮数一致。仅行为教师不同。导航部署不调用 GTRS，也不读取它的 16,384 词表。第一组读出共用原 G2 两列候选分、ε=.008 和 1/3 插值。[源老师定义、许可和小样本原生证据](edge-external-gtrs-source.md) · [同曝光训练回执](../runtime/edge-external/gtrs-teacher/matched-students/trained/complete.json)

| 离线行为教师 | 完整 NAVTEST v1 | 完整 NAVTEST v2 |
|---|---:|---:|
| GTRS VoV 伪专家 | 93.131234 | 91.912827 |
| DrivoR-85k | 94.286848 | 92.651526 |
| 原生 G2 | 92.968563 | 92.436070 |

两版各执行同样的 12,146 条已冻结命令。复训 G2 的 1/3 读出可作为 B 的可复核备用。[两版同预测正式回执](../runtime/edge-external/gtrs-teacher/matched-students/official/TEST/navtest-v1-v2.json) · [G2 参考的独立 HUG 入口](../runtime/edge-external/gtrs-teacher/matched-students/policies/source-reference-g2-ungated/hug-entry.json)

等规则的 1/3 比较里，GTRS 参考的 v2 较 DrivoR 和原生 G2 参考低 0.73870 和 0.52324 分。44 个录制的配对 95% 区间为 [−1.07456, −0.43901] 和 [−0.82878, −0.26832]。这组才固定了读出参数以比较教师行为的训练效果。[原生配对和分项](../runtime/edge-external/gtrs-teacher/matched-students/native-matched-student-comparisons.json)

首次完整 v2 距离 92 还差 0.08717 分，因此在同一训练权重上追加三种固定测试读出。全部使用 ε=.008。联合读出的 α=.20、α=.50，以及 v2 单列的 α=1/3，v1/v2 分别为 93.402497/92.383989、92.734532/91.235705、92.685259/91.597213。四个完整读出只有联合 α=.20 达到 B 条件，均未达到 A 的 v1≥94。其模型选择基于完整 NAVTEST；NavSafe 成绩未参与选择。[四次完整名次和签名](../runtime/edge-external/gtrs-teacher/matched-students/gtrs-eligible-for-navsafe.json) · [α=.20 的 HUG 入口](../runtime/edge-external/gtrs-teacher/matched-students/v2-readout-selection/policies/gtrs-joint-a20/hug-transfer/hug-entry.json)

同一 α=.20 策略已在 DSW 使用真实 NavSafe 相机完成接管后的原 LQR 控制，首次第 0、5、8 帧输入与原 64 选优完全一致。正式评测按原 16 场门和四个 66 场分片提交 A 节点，等更高优先级的 HUG 主臂和公平控制先使用资源。阶段 B `v2-e80-a50` 以独立任务在 B 节点使用同一 280 场名册。旧闭环、教师及路界机制对照均不用于选择这两份新闭环配置。[GTRS 单卡接管](../runtime/edge-external/navsafe/gtrs-final-eligible/dsw-v1/matched-input-dsw.json) · [正式任务绑定](../runtime/edge-external/navsafe/gtrs-final-eligible/queue.json) · [原生覆盖](../runtime/edge-external/phase-b-and-gtrs-navsafe-progress.json)
