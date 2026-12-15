# 八种 2 Edge 配置的新版 NavSafe-∞

**成绩归属**　GD1、GA1、GD2、GA2、GD2-EC、GA2-EC 均为历史 84,225 场训练的预实验。两个 base 模型是历史基线。正式实验见[完整 NAVTRAIN 计划](../1214-ga-full-navtrain/PLAN.md)。

主种子为 `20261122`。八组分别为 GD1 E10、GA1 E10、GD2 E10、GA2 E9、GD2-EC E10、GA2-EC E9、base（nCOC）E7 和 base (Alpamayo 2 Edge) 原权重。名称与历史任务记录的对应关系见[第二批汇报命名](../1214-batch2-edge-navsim-drivor/PLAN.md#汇报命名)。每组正式评测均使用新版官方 280 场，Harmonizer 和让行豁免启用，保留正式 1200 帧配置。旧口径成绩对本次八组的正式比较作废。

统一使用团队盘 `/mnt/data/NavSafe/eval-3ff667e-ppu22-generic/fast/run`，通过外部驱动接口加载项目内已有的 Edge 与 DrivoR 模型适配。新版 nCoC E7 沿用原生驾驶器接口并明确指定第 7 轮权重。惯性状态绑定当前场景连接，使用同一场景上一帧实际发出的计划。动作头组每卡 4 路闭环、4 个独立渲染器、1 份常驻模型。两组原生权重起跑时用 `2/2/1`。原始 2 Edge 的后续日常评测与 G2+v2 统一推荐 `4/4/1`，本次原始权重续跑采用该配置。

每配置一个单节点 16 卡任务，使用上次批准的四台节点。八项列入最高等待优先批次。队列内优先领取耗时较长的两路原生 nCoC E7。已验证的入口可直接领取。新增模型适配通过真实单卡验收后放行，任务间无串行依赖。

[正式队列](records/submission.json) · [实时状态](records/watch.json)

按用户指令暂停原始 2 Edge。保留 128 个已计分场景及其回执，另有 152 场待续跑。其余七组继续执行。 [暂停回执](records/edge-pause.json) · [续跑清单](records/edge-resume-manifest.json)

原始 2 Edge 按更新的并发建议以 `4/4/1` 续跑剩余 152 场。续跑使用新的单节点 16 卡任务身份、原主种子和相同评测协议。验收时合并两段逐场结果，由官方汇总程序对完整 280 场计分。 [续跑提交](records/edge-resume-submission.json)

## 评测验收

八组均通过新版 NavSafe 280/280 场验收。base (Alpamayo 2 Edge) 的两段场景清单互斥且合并后覆盖完整测试集，驾驶分 64.78，成功率 50.71%。GD2 的驾驶分为本批最高，GD2-EC 与 GA2-EC 的驾驶分分别比各自同权重配置低 0.73 和 4.17 分。 [跨基准正式报告](../doc/work-output/1214-navsafe-eight-fast/report.html) · [合并验收](runs/edge-resume-441/accepted.json)
