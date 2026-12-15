# 12 月 6 日阶段收尾

**阅读入口**：[作者修订稿](../delivery/ab-closed-human-reading-final-dec06/manuscript.pdf) · [实际盲审 PDF](../delivery/ab-closed-human-two-eligible-dec06/manuscript.pdf) · [评审原文与三份同稿核验](../delivery/ab-closed-human-two-eligible-dec06/acceptance.json) · [部署模型及逐位复验](../delivery/edge-g2-ab-human-floor/README.md) · [中文正式报告](../../doc/work-output/1202-vla-action-head/index.html)

| 57 页盲审稿的部署 | v1 PDMS | v2 单阶段 ePDMS | NavHard 双阶段 | HUGSIM 首跑 | NavSafe DS | Waymo RFS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A，联合计分、1/3 插值 | 93.4119 | 92.9612 | 43.2981 | 0.45199 | 58.0648 | 6.9519 |
| B，v2 单列、零插值 | 93.4615 | 92.7467 | 46.1837 | 0.40209 | 尚无全量结果 | 6.6226 |

A、B 共用一个冻结 Alpamayo 2 Edge G2 VLM、六个生成/评分器和三个人类轨迹训练的参考头。A 的预登记 HUGSIM 复跑为 0.45870，两轮均值 0.45534。相对同六头零插值两轮均值，净增 0.04481 [0.01917,0.07143]。相对单提案同参考为 +0.02446 [0.00369,0.04647]，原生 G2 专家得 0.48016。B 相对同六个 v2 分数赢家，完整 ePDMS +0.33632 [0.21328,0.47065]，NavHard +0.43636 [−0.99110,1.85771]。联合读出的 NavSafe 低于原 64 槽 62.931 和原生 G2 64.740。WOD 验证为 479 个评分帧、478 个序列，直接真人 BC 为 7.262，原生 G2 同期限为 8.163。AlpaSim 已按要求暂缓，当前部署无 875 场完整读数。

v1 达 94 的其他真实同身份结果为硬 A 94.5873/HD 0.39618，A 四分之一插值 94.1946/0.43675，窄容差 A 94.000513/0.43110。固定终点 A 达 94.570505，Waymo 6.557773，尚无完整 HUG。该 A 的 0.5 名义强度比较高 1.244 PDMS；把每场修正幅度配平后只高 0.0645 [−0.0628,0.1942]。现有结果支持用户原定的多主指标门槛及一项闭环目标；同一对部署同时达到 94/92/45/0.45 仍缺证据。

57 页稿第一阶段及两份全新直接首读均为 Weak Accept，三份意见针对同一 SHA-256。作者修订稿纠正第 27 页的策略指代、把目标集选参信息放回正文表格、加入等幅对照及固定陪伴轨迹的真实教师回放。新的阅读稿没有借用旧版本的盲审分数。[修订对应表](../review/qualified-floor-dec06-response.md)

北京时间 23:07:17 触发 75% 额度线，项目结束本轮主动工作。按最新指示停止换机守护与后续自动排单，旧节点均未收到云端停止请求。关停交界期间自动生成的两张新单均在领取前撤回。此前已经领取或提交的公开任务保留，独立额外重建、其余 NavSafe 输出等未完成结果均未计入本次论文。[额度事件](../records/quota-dec06-window-events.jsonl) · [后台关停](../records/dlc-rotation-dec07/closed-by-user.json) · [撤回记录](../records/dlc-rotation-dec07/stop-order-race/receipt.json)
