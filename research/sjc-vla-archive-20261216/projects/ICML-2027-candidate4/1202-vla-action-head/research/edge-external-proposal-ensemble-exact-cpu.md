# 六提案器均值的单帧 CPU 原生复核

以正式航向修正版 HUGSIM 使用的插件、权重和同一 PyTorch 环境，在完整 12,146 个 NAVTEST 原因果视觉特征及其状态上逐场单帧、单线程生成实际命令。对同一输入另外重放旧批量 48、CPU 六线程的路径，旧整表逐位相同。

新旧输出有两场的一个提案器硬槽改变，分别来自 271072、271073。最大平面变化分别为 2.15 和 6.60 厘米。第二场的原生 v2 逐场降低 0.06255 分，第一场不变。

| 原生协议 | 实际 CPU 单帧 | 相对旧批量 48 | 44 个录制配对 95% 区间 |
| --- | ---: | ---: | ---: |
| NAVSIM v1 | 93.4119177148 | −0.00000603 | [−0.00002176, +0.0000000160] |
| NAVSIM v2 | 92.9612128677 | −0.00000517 | [−0.00001865, +0.0000000093] |

同一真实 CPU 部署满足 B 的 v2≥92。与相同三 BC 参考的原单提案 B 比，v2 提高 0.110295 分，95% 配对区间 [−0.103105,+0.312217]。插件 SHA 和权重 SHA 仍是已签 HUGSIM 身份。

[全量正式资格回执](../runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/service-exact-complete.json) · [变化场景与双协议得分](../runtime/edge-external/proposal-ensemble-exact-cpu/changed-commands-and-native-scores.csv) · [逐槽重放证据](../runtime/edge-external/proposal-ensemble-exact-cpu/replay.json) · [精确导出代码](../src/edge_external/proposal_ensemble_exact.py)

## Waymo 服务精度和两因素原生对照

原 Waymo 导出也逐帧调用 CPU 头，使用六个线程。以最终 HUG 服务的一个线程重跑全部 479 个真实因果输入和官方评分。与原导出相比零换槽，零场位移超过 1 厘米，最大平面位移 7.81 微米，RFS 差 +0.0000000792。这两次分类加权都使用原数据和官方原生 5 秒接口。

| 候选提案器 | 硬轨均值／硬选 | 同轨向三 BC 均值修正 1/3 |
| --- | ---: | ---: |
| 单提案器 | 6.493333 | 6.860938 |
| 六提案器 | 6.637960 | 6.951917 |

固定提案器数后，1/3 修正在单提案器提高 RFS 0.3676 [0.2482,0.4906]，在六提案器提高 0.3140 [0.1980,0.4310]。固定读出后，六提案器在硬选择提高 0.1446 [0.0122,0.2818]，在 1/3 修正提高 0.0910 [−0.0217,0.2098]。两因素交互为 −0.0536 [−0.1660,0.0550]。区间以官方类别为层、以原始 Waymo 片段为配对单位。478 个完整历史场保留相同的两项修正效应，六提案相对单提案的硬选区间下界降至 −0.0025。

同一最终 B 的 479 RFS 相对纯三 BC 为 −0.3098 [−0.5212,−0.0954]。实际在物理 PPU 上用冻结 G2 原输出轨迹、随机种子 20261122 每帧单次采样的专家，采用双方统一的 4→5 秒末速延伸时得 8.162983，最终 B 相对它为 −1.211066 [−1.489234,−0.932252]。同一份原生专家预测直接取前五秒，得 8.166580，最终 B 相对它为 −1.214663 [−1.487135,−0.939046]。

旧任务别名 `expert-original` 对应四个原生教师轨迹蒸馏学生的均值，RFS 7.759577，B 的同场差 −0.807660 [−1.032897,−0.579673]。`expert-projected` 对应另四个投影教师轨迹蒸馏学生的均值，RFS 6.653250，B 的同场差 +0.298666 [0.100476,0.511418]。两组均使用 271171 至 271174 四个训练种子，遵循相同 4→5 秒评分接口。原完整回执的 `native_G2_expert_original` 字段名称曾误把前一种蒸馏控制标成原生 G2，已在独立身份修订回执纠正。

[服务线程的逐场复算](../runtime/edge-external/proposal-ensemble-exact-cpu/WOD/one-cpu-thread-replay.json) · [479和478官方两因素配对](../runtime/edge-external/proposal-ensemble-exact-cpu/WOD/factorial-479.json) · [纯三BC与B的官方配对](../runtime/edge-external/proposal-ensemble-exact-cpu/WOD/complete.json) · [原生G2与两种蒸馏控制的身份修订](../runtime/edge-external/proposal-ensemble-exact-cpu/WOD/expert-identity-corrected.json) · [479帧实际命令摘要](../runtime/edge-external/proposal-ensemble-exact-cpu/WOD/expert-command-digests.csv)
