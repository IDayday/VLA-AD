# 真偏移缓存的原生反应验证

在四个地图各用一个独立录制，从正确偏移原始日志及同刻父录制分别生成 NAVSIM v2.2 原生 MetricCache。对齐绝对微秒时间、后轴位置和朝向、原记录动态状态、路由道路块、场景地图及道路可行驶区域。逐项核对当前感知目标和每 0.5 秒原生目标的位置，沿原生 10Hz 时间栅格核对同路由红灯占用。每个场景的实际命令由最终六提案头从真偏移相机特征给出。每种条件重复两次，LQR 和 IDM 摘要、原生度量值一致。

| 地图 | 正确偏移缓存 | 父场，原局部命令 | 父场，原局部命令，两边均关闭人类规则 | 父场，同全局目标，两边均关闭人类规则 |
| --- | ---: | ---: | ---: | ---: |
| Singapore | 1.000 | 0.000 | 0.000 | 0.000 |
| Boston | 0.918 | 0.921 | 0.921 | 0.919 |
| Las Vegas | 0.857 | 1.000 | 1.000 | 1.000 |
| Pittsburgh | 0.000 | 1.000 | 1.000 | 0.000 |

数值是源场 4 秒的原生 IDM 反应分，使用原生评分分项、去掉双帧扩展舒适度。滤掉人类规则后差异仍存在；Pittsburgh 在父场改为同一世界系路径时又从 1.000 变成 0.000。父初始化与偏移初态对应不同物理状态和局部坐标系，不能用父缓存补偏移训练标签。以上固定门验证缓存和执行通路。

另在四个地图的六个原父场、六个录制，选两个已实发令来源，总计十二条命令。分别用官方现成的原始 MetricCache 和同原始父日志独立重建，严格记录同一物理时间与初态。选择相同人类规则设置时，两者全部原生分项、反应分、LQR状态和IDM轨迹摘要一致。关闭人类规则时十二条中一条的 lane keeping 分从 1 变 0，其他分项没有切换。两套缓存都按原生实现把红灯写进 PDM 占用，未另添加 IDM 的可选灯态缓存字段。

SimScale 恢复日志的原始 20 字符 token 保留于逐场源证据。独立文件索引的 17 字符形式调用原生的合成场景分支，使其使用真实偏移观察、跳过原父录制人类轨迹过滤。原始偏移 RGB 输入、地图、车辆和原始命令不变。真实偏移的 v1 真值不能由四秒原始偏移日志得到，原生 v1 cache 需要第五秒周围参与者。

[四个真实技术门](../runtime/edge-external/offset-native-IDM/gate/complete.json) · [六个官方原父场缓存的重建控制](../runtime/edge-external/offset-native-IDM/parent-native-rebuild-control/complete.json) · [128+64确切源命令的注册](../runtime/edge-external/offset-native-IDM/registered.json) · [两种发布DrivoR的源端对照协议](edge-external-offset-drivor-protocol.md)

## 128+64 源配对的实际动作标签

已验收 FIT 128 对、85 个录制和独立 DESIGN 64 对、22 个录制，零拒绝。三条候选与正式条件选择器完全相同，依次是六 DrivoR 联合 ε=.004 硬选、六 BC 联合 ε=.008 硬选、六 DrivoR v1 ε=.0025 并按 1/6 修正。另留最终六提案 B 和原生 G2 同输入对照。所有模型按同一真实观察输出完整八点命令，逐动作的反应标签来自各自清帧或偏移初态缓存。

| 真偏移源 | 三动作内事后最优减固定六 BC 硬选 | 改善超过 3 点的场景 | 三条分差不超过 0.1 点 |
| --- | ---: | ---: | ---: |
| FIT | +1.142 [0.675,1.655] | 14／128 | 72／128 |
| DESIGN | +1.783 [0.497,4.015] | 5／64 | 32／64 |

若以父缓存评分后在三条完全相同的局部命令中选择，搬到真实偏移环境后的场均后悔为 2.956 [0.817,5.615] 和 1.388 [0.190,3.222] 分。固定单一 DrivoR 硬选或 1/6 修正均未在两组取得一致优势。源域确有少数可改变决策的场景；表的事后最优值依赖当场真实反应标签，还需用独立设计样本检验可部署选择器。

[逐条命令、因果输入与原生分项](../runtime/edge-external/offset-native-IDM/source-offset-actual-action-labels.json) · [实际排序后悔及配对区间](../runtime/edge-external/offset-native-IDM/source-conditional-opportunity.json) · [FIT观察与下发轨迹](../runtime/edge-external/offset-native-IDM/fit/forecasts.json) · [DESIGN观察与下发轨迹](../runtime/edge-external/offset-native-IDM/design/forecasts.json)

## 扩样首批和严格同发令控制

首批三组分别覆盖 512、256、256 个真偏移源场。FIT 各半为固定代表性样本与按无标签几何分歧选出的样本。DESIGN 和 CONFIRM 各自使用固定代表性样本，分组间录制互斥。正确偏移与故意错用父初态的两次回放使用逐位相同的三条发令，人类过滤均关闭。

| 源切分 | 录制数 | 正确初态下三轨上限减固定六 BC 硬选 | 错父排第一在正确初态下的后悔 | 后悔超过 3 分的场景 |
| --- | ---: | ---: | ---: | ---: |
| FIT | 85 | +2.110 [1.658, 2.685] | 2.861 [1.710, 4.136] | 56／512 |
| DESIGN | 22 | +1.445 [0.767, 2.355] | 1.850 [0.793, 3.129] | 21／256 |
| CONFIRM | 23 | +2.853 [0.986, 5.147] | 2.907 [1.219, 5.028] | 16／256 |

FIT 中代表性样本的事后三轨增量为 +1.132 [0.806, 1.502] 分，按几何分歧选出的样本为 +3.088 [2.295, 4.194] 分。按录制给出 95% 区间。错父回放用于隔离训练标签的初态误差，三轨上限用于判断源数据潜力。

[首批精确配对回执](../runtime/edge-external/offset-native-IDM/expanded/early-matched-complete.json) · [配对统计](../runtime/edge-external/offset-native-IDM/expanded/early-matched-opportunity.json) · [全量 2048／512／512 尾窗队列](../runtime/edge-external/offset-native-IDM/expanded/queue-with-full-matched-control.json)
