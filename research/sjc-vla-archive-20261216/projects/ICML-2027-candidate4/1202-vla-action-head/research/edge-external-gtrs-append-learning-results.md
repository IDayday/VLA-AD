# 源域连续分项如何影响并列实际动作

固定的 2048 个拟合场来自 64 个原始 NAVTRAIN 录制，384 个留出场来自另一组 21 个录制。独立 10 Hz 车体净空标签给出 2,222 个原生 v1、v2、DAC 精确同分的动作对，其中 480 对的实测净空差至少 15 厘米，覆盖全部 21 个留出录制。GTRS 在同 16,384 条词表上下文评价全部 2,432 个实场的真实学生动作。16 张物理卡和此前六个单卡见证逐项核对通过。 [锁定名册](../runtime/edge-external/gtrs-appended-learning/source-accepted.json) · [物理净空](../runtime/edge-external/gtrs-appended-learning/held-clearance.json) · [16 卡标签](../runtime/edge-external/gtrs-appended-learning/labels-accepted.json)

| 监督目标 | 128 个源场 | 512 个源场 | 2,048 个源场 |
| :-- | --: | --: | --: |
| GTRS 连续 DAC 相对分 | 72.15% | 75.62% | 82.50% |
| W4S 联合相对分 | 70.07% | 66.25% | 74.03% |
| 原生二元 DAC 相对分 | 53.75% | 54.72% | 64.10% |
| W4S 连续 DAC 相对分 | — | — | 82.29% |

表格为三个匹配学生种子的平均留出动作净空判序正确率。所有学生都使用相同的 224→32→1 容量和每臂 640 次更新。512 场时，原逐动作概率回归的 GTRS DAC 与 W4S 联合监督分别达到 68.75% 与 69.24%。相对损失 2,048 场时，GTRS DAC 对 W4S 联合的配对差是 +8.47 个百分点，95% 原录制区间 [2.99,12.97]，三个种子均正。 [正式三种子曲线](../runtime/edge-external/gtrs-appended-learning/learning-curve.json)

W4S 原生六分项来自同实拍状态和原 64 学生候选菜单。两列原归档软分由这些 logits 逐位复算。W4S DAC 学生对其联合软分自己的配对差为 +8.26 个百分点 [3.17,12.79]。GTRS DAC 与 W4S DAC 学生的配对差为 +0.21 个百分点 [−3.46,+3.51]，一个种子为正。原始 GTRS DAC 与 W4S DAC 判序分别 85.00% 和 89.58%，配对差 −4.58 个百分点 [−8.87,−0.38]。源域证据支持同场相对损失下的连续 DAC 监督，教师之间的比较必须对齐同一分项。 [同目标配对](../runtime/edge-external/gtrs-appended-learning/matched-w4s-dac-control.json)

## 全量原生 NAVSIM

用预定曲线的首个种子训练一个保守的 GTRS DAC 学生读出，保持原 64 候选、两列原分、三个 BC 参考及三分之一插值。候选在原联合 .008 支持内，两个原分距原命令的候选各至多 .002，整轨任一点的原提案位置差最多 .5 米、航向差最多 .1 弧度，且学生相对判分提高至少 .10 才换候选。2026-12-05 UTC，在读取 NAVTEST 分数前只冻结这一种新规则。本次正式跑完整两协议同一套 12,146 条命令。 [冻结规则和身份](../runtime/edge-external/gtrs-appended-learning/native-dac-tie/frozen-policy.json) · [实际命令](../runtime/edge-external/gtrs-appended-learning/native-dac-tie/official/TEST/exports.json)

| 原生协议 | 原 64 + 三 BC | 加固定学生 DAC 并列读出 | 配对分差 [95% 录制区间] | DAC 分差 | 进展分差 |
| :-- | --: | --: | :-- | --: | --: |
| v1 | 93.40363 | 93.42085 | +0.01722 [+.00491,+.03373] | 0 | +0.01335 |
| v2 | 92.85092 | 92.85486 | +0.00395 [−.01667,+.02710] | 0 | +0.00474 |

1,354 条命令换了原候选槽。其中 1,336 条完整下发轨迹最大位移超过 5 厘米，1,233 条超过 10 厘米，555 条超过 25 厘米。最大位移 0.3333 米。两个协议在同一场责任碰撞分项改善，DAC 对所有实际命令都相同。这一读出符合 B 的原生 NAVSIM 门，v2 改善区间包含零。闭环已有策略测试继续，当前机制的正结果是对源原生并列动作的净空判序学习。 [逐协议原生结果和物理分项](../runtime/edge-external/gtrs-appended-learning/native-dac-tie/official/TEST/native-comparison.json)

## 完整教师与目标交叉对照

追加同一组学生候选到相同的 GTRS 16,384 词表，在 2,432 个源场重放原生联合分。两次实卡 GTRS 动作的原 DAC logit 在全部 2,432 场逐位相同。W4S 同菜单的出分也已逐位复算。以同拟合场、留出、三个匹配种子和条件相对损失，四臂结果如下。

| 源教师 | 原连续 DAC 学生 | 原联合分学生 | 同教师 DAC − 联合 [95% 原录制区间] |
| :-- | --: | --: | :-- |
| GTRS | 82.50% | 74.58% | +7.92pp [3.46,12.60] |
| W4S | 82.29% | 74.03% | +8.26pp [3.17,12.79] |

同目标的跨教师学生差为 DAC +0.21pp [−3.46,3.51]、联合 +0.56pp [−4.68,5.21]。两个老师均表明专门的连续 DAC 分项更有助于学习原生并列动作之间的实际净空顺序。结果限于此 480 对富集的原生同分与净空分歧样本。 [真实动作原生分逐位重放](../runtime/edge-external/gtrs-appended-learning/joint-replay/joint-accepted.json) · [完整交叉对照](../runtime/edge-external/gtrs-appended-learning/matched-two-by-two-control.json)
