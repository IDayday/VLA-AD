# 局部一致性冻结策略的外域复核

正式策略由完整源 B 录制锁定。6,843 个场景中有 5,675 条有效跨帧舒适度，v1 和 v2 接收了同一批预测。总体提名为 `behavior-pull-e80-r400`，转移提名为 `behavior-local-pull-e80-r400`。硬行为按同一原始菜单取一条完整轨迹，DrivoR 以固定的三种子整轨均值作为对照。冻结头、样本与原生评分回执在转移前校验。最终分数不参与修改提名。[源 B 冻结](../runtime/edge-local-consensus/frozen-policy.json) · [完整 B v1](../runtime/edge-local-consensus/evaluations/design/v1-verified.json) · [完整 B v2](../runtime/edge-local-consensus/evaluations/design/v2-verified.json)

| 正式别名 | 源 B 冻结策略 | Waymo 479 帧 | HUGSIM 航向修正版 436 场 |
| --- | --- | --- | --- |
| `local-nominee` | `behavior-pull-e80-r400` | 已登记 | 已登记 |
| `local-transfer` | `behavior-local-pull-e80-r400` | 已登记 | 由总体提名承担闭环主配对 |
| `local-hard-behavior` | `hard-behavior` | 已登记 | 已登记 |
| `local-drivor-mean` | `drivor-mean` | 已登记 | 复用已登记的同控制器 DrivoR 整轨均值作业 |

Waymo 延用 16 卡两次逐位核验的 G2 因果特征和共同四秒命令，每条命令送原生 RFS 前按已冻结规则补至五秒。DSW CPU 已用三条真实特征验证四个头各输出八个有限位姿。局部实验的均值对照与既有 DrivoR 结果在这三条上轨迹字节一致。全量评分通过两台授权 DLC 之一执行。[真实特征逐位核验](../runtime/edge-waymo/extensions/dlc/independent-parity.json) · [四头真实输入探针](../runtime/edge-local-consensus/transfer-local/wod-probe.json) · [Waymo 任务](../records/edge-cluster/tasks/c4-e4-wod-local-four-paired.json)

总体提名、同菜单硬行为、原 64 候选和同教师单轨的 HUGSIM 比较均使用 `corrected_heading_v1`、同一固定 436 场清单、相同首帧及回合种子。四项正式作业优先级 −12，位于两项外域主配对之后、可选全量 HUGSIM 臂之前。四份旧定义保留归档，换单保持科学配置和代码签名。[四臂优先级与归档](../records/edge-cluster/hugsim-main-comparison-priority.json) · [总体提名作业](../records/edge-cluster/tasks/c4-e4-hug-local-nominee-corrected_heading_v1-maincmp-p12.json) · [硬行为作业](../records/edge-cluster/tasks/c4-e4-hug-local-hard-behavior-corrected_heading_v1-maincmp-p12.json) · [原64候选作业](../records/edge-cluster/tasks/c4-e4-heading-winner-full-maincmp-p12.json) · [同教师单轨作业](../records/edge-cluster/tasks/c4-e4-matchedpoint-corrected_heading_v1-maincmp-p12.json)

同控制器已验收的 B 直选单轨、前版校准提议头和原生专家的 HD-Score 为 0.39587、0.38745 和 0.48016。直选单轨相对前版校准头为 +0.00842 [−0.01547, 0.03333]，按 81 个重建进行逐回合配对。当前两个已完成的研究头均低于 0.4。[436 场的控制器内配对](../results/evening-scorecard/hugsim/paired.json)

## Waymo 全量结果

发布节点的原生评分覆盖 479 个人评帧、478 个带评分序列。总体、转移、硬行为与 DrivoR 整轨均值的 RFS 依次为 6.52185、6.50598、6.44054、6.70204。两提名较旧硬行为分别为 +0.08131 [0.02076, 0.14684] 和 +0.06544 [0.01002, 0.12187]，较同集合 DrivoR 均值分别为 −0.18019 [−0.39539, 0.03026] 和 −0.19606 [−0.41547, 0.01892]。此次 479 条完整 DrivoR 均值命令与既有正式对照逐位相同。旧硬行为的近邻阈值为 0.0025，两个新提名使用 0.008。追加同阈值与几何门的机制比较单独登记。[官方评分与区间](../results/evening-scorecard/waymo.json) · [总体提名验收](../runtime/edge-waymo/extensions/heads/local-nominee/dlc/accepted.json) · [转移提名验收](../runtime/edge-waymo/extensions/heads/local-transfer/dlc/accepted.json) · [追加机制对照](edge-local-controls.md)

## 完整 C 与正式 NAVTEST

独立 C 覆盖 6,895 个请求、23 个原始录制，5,750 个 v2 请求能够计算跨帧舒适度。总体相对旧硬行为的 PDMS 为 +0.293 [0.070, 0.556]，ePDMS 为 +0.937 [0.603, 1.291]。转移提名分别为 +0.437 [0.192, 0.701] 与 +1.009 [0.679, 1.339]。[C 原生配对](../runtime/edge-local-consensus/confirm-paired.json)

正式 NAVTEST 两个原生协议使用同一份 12,146 场命令。总体提名取得 PDMS 94.08800 和 ePDMS 92.56825，转移提名取得 94.06217 和 92.54903。总体较旧硬行为 +0.293 [0.145, 0.451] 和 +0.867 [0.679, 1.070]，较 DrivoR 均值 +0.575 [0.223, 0.913] 和 +0.873 [0.515, 1.226]，较固定六分项 +0.266 [0.124, 0.415] 和 +1.075 [0.888, 1.282]。公式本身以原冻结代码为据，表现差异还需结合追加的同阈值对照。[双协议共同轨迹签名](../runtime/edge-local-consensus/official/TEST/exports.json) · [正式 NAVTEST 汇总](../results/evening-scorecard/navsim.json)
