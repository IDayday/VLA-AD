# 连续道路间隙的源域结果

768 个原始 NAVTRAIN 场景覆盖 85 个录制，2,988 条四秒命令均以真实自车足迹和 10 Hz 原生执行轨迹测量。联合地图的角点合规与原生 DAC 在 2,988 条上完全一致。完整脚印进一步检出 24 条负间隙命令。内部共边、局部越界和轮廓包住地图孔洞的解析检查均通过。[冻结几何定义](edge-external-clearance-source.md) · [源域标签与拟合回执](../runtime/edge-external/source-road-clearance/screen-complete.json)

在 21 个独立留出录制的 189 场中，双版原生评分与二元 DAC 完全同分的 958 对里，有 140 对的连续间隙相差至少 15 厘米。新轻头判序为 70.0%，按录制重采样的 95% 区间为 [60.5%, 79.4%]。等容量 DAC 和旧 v2 软分学生为 53.6% 和 62.9%，直接 DAC 和记录轨迹的几何距离为 50.0% 和 60.0%。离线联合软分为 76.4%，现有部署联合概率为 72.9%。给现有联合概率加上固定的小间隙项后，这 140 对的判序保持 72.9%。绝对间隙估计 MAE 为 1.32 m。[安全同分组逐对结果](../runtime/edge-external/source-road-clearance/held-scene-action-pairs.json) · [与现部署分数的配对对照](../runtime/edge-external/source-road-clearance/deployed-score-additivity.json)

随后从相同来源体系抽取与第一批不重复的 3,072 个真实观察，按录制保留原训练和留出划分。2,327 个观察在两列分差上限 .008、原行为距离附近的冻结条件下有可替换候选。源标签使用 .50 混合后真正下发的完整计划。每个观察的首选计划与原 joint-a50 逐值相同。留出 617 个可替换观察中，固定新读出换了 68 条，真实执行的最小间隙均值上升 0.00164 m，21 录制配对区间为 [0.00038, 0.00332] m。按 5 厘米阈值改善 9、变差 1，越界转换双向均为零。该读出保留原 G2 候选和两路打分，推理端仅加一个间隙头，完整 NAVTEST v2 已提交 A 节点 CPU。[实际混合轨迹与旧策略的一致性](../runtime/edge-external/source-road-clearance/composed/commands.json) · [留出执行和正式提交](../runtime/edge-external/source-road-clearance/composed/fit-decision.json)

完整原生 NAVTEST v2 的 12,146 场，间隙读出为 92.765775，原 joint-a50 为 92.758963。同场差 +0.006812 分，44 个录制的 95% 区间为 [−0.01773, +0.03464]。791 条计划的最大位置差超过 1 厘米，原生 DAC 逐场相同，进展平均低 0.00990 分。结果作为道路间隙监督的机制对照收录。[逐场认证的正式 v2 配对](../runtime/edge-external/source-road-clearance/composed/official/TEST/paired-with-joint-a50.json)
