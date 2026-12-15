# 第四条固定恢复轨扩大了偏移源上的动作空间

在 DESIGN 的 64 个原生偏移源场、22 个录制上，加入同一冻结记录恢复头让每场四轨中最高原生分比原三轨最高分高 5.451 [1.287, 10.377] 分。第四轨严格胜出 16 场，其中 9 场高 3 分以上、6 场高 10 分以上。另有 18 场第四轨比原三轨最优低 3 分以上。固定用恢复轨较固定六 BC 硬选增加 3.412 [−2.006, 8.868] 分。

DESIGN 的事后四轨选择同分留旧，相比事后三轨选择，使驶出可行驶区从 5 到 4，责任碰撞和低 TTC 各从 1 到 0，交通灯违规从 3 到 2。没有增加这些违规。多个指标可能出现在同一场。

FIT 的 128 场、85 个录制中，四轨最高分增量为 13.939 [9.074, 19.271]，第四轨严格胜出 32 场，29 场增加超过 3 分。固定恢复轨比固定六 BC 硬选增加 9.122 [3.148, 15.428]。FIT 曾用于固定恢复头拟合，DESIGN 未参与梯度拟合，曾用于选定上游源研究。所有区间按原始录制做配对重抽样。当前事后对照用于判断扩大动作菜单是否值得。

[原实验定义](edge-external-recorded-recovery-fourth.md) · [正式同场原生回执](../runtime/edge-external/offset-native-IDM/recorded-recovery-fourth/complete.json) · [拟合源逐场](../runtime/edge-external/offset-native-IDM/recorded-recovery-fourth/fit/complete.json) · [设计源逐场](../runtime/edge-external/offset-native-IDM/recorded-recovery-fourth/design/complete.json)

## 同名册扩样

在三个已封存的源端首批上，为同一恢复头生成清图和真偏移视角各自的 4 秒整轨，并用真正偏移缓存补第四条的原生反应分。前三条实际动作和原生标签逐场对照此前档案。三组均无排除。

| 源切分 | 有效场景 | 四轨最大值减三轨最大值 | 增加超过 3 分 | 增加超过 10 分 |
| --- | ---: | ---: | ---: | ---: |
| FIT | 512 | +8.861 [6.584, 11.285] | 86 | 64 |
| DESIGN | 256 | +7.205 [4.586, 10.029] | 42 | 30 |
| CONFIRM | 256 | +14.109 [10.056, 18.362] | 58 | 45 |

DESIGN 和 CONFIRM 录制互斥，均未用于恢复头的梯度拟合。FIT 的代表性与几何分歧样本各占一半。总表计算使用每场真值选优，实际选择器使用受限的因果输入独立评估。

[早批四轨真偏移总回执](../runtime/edge-external/offset-native-IDM/expanded/early-recovery-fourth-complete.json)
