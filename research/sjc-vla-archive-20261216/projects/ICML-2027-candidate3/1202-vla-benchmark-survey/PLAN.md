# 自动驾驶 VLA 公开成绩核查

- 以 2026-12-02 为截止日，核对会议接收、模型架构及原始分数。范围涵盖 NAVSIM 两类指标、NavHard、HUGSIM、NavSafe-∞、AlpaSim 和 WOD-E2E。
- 优先使用会议录、作者论文的表格和官方榜单。第三方复测须标明来源、场景集及评价协议。每榜每个模型家族保留一个配置，标明外部评分器、额外训练数据或 oracle Best-of-N。
- 交付时检查名次、分数、来源与项目导航入口。正式产出见[调查报告](../doc/work-output/1202-vla-benchmark-survey.html)。
- HUGSIM 补查采用工作区既有 `corrected_heading_v1`、全部 436 个场景等权平均、官方 HD-Score。核对共享数据、冻结控制器和已有成绩，并按控制器、场景集与聚合规则复查公开结果。补充结论合入[原报告 HUGSIM 章节](../doc/work-output/1202-vla-benchmark-survey.html#hugsim)。
- 2026-12-05 完成跨架构门槛核查。报告新增 [HUGSIM HD-Score > 0.40](../doc/work-output/1202-vla-benchmark-survey.html#hugsim-threshold) 与 [NavSafe-∞ DS > 60](../doc/work-output/1202-vla-benchmark-survey.html#navsafe-threshold)，逐项记录首发、会议、评测协议与同一工作的其他指标，并刷新原 NavSafe-∞ VLA 榜。
- 2026-12-07 补查所有架构的同行评审工作，按 NAVSIM v1 PDMS > 94、v2 单阶段修正版 ePDMS > 92 汇报，并核对选轨方式与论文接收记录。[NAVSIM 门槛结果](../doc/work-output/1202-vla-benchmark-survey.html#navsim-threshold)。
- 2026-12-07 扩展至预印本、技术报告、公开评测与官方 v1 榜单。核对同一工作各版成绩，注明跨帧选轨、特权输入和榜单证据。[扩展口径两表](../doc/work-output/1202-vla-benchmark-survey.html#navsim-public)。
