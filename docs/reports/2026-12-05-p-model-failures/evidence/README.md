# 证据摘要说明

这些文件由已完成的真实评测与诊断结果导出，无新增模型训练或推理。

- 完整官方结果：Navtest 12,146 场景；Navhard stage1 450、stage2 5,462 个状态。
- 新增实际候选评分：Navtest 509 × 64 = 32,576；Navhard 80 × 64 = 5,120；合计 37,696 条。
- 独立参考：64 个去重 Navhard 状态，将已有原生 PDM 规划转换为相同输出协议并重新执行。
- 状态提取：完整 5,912 个 Navhard 状态和抽样涉及的 365 个 Navtest 场景。
- `diagnostic_samples.csv` 保留抽样分组成员关系，512 个 Navtest 分组条目包含 3 个组间重复；Navhard 为 80 个条目。重复成员不代表重复评分。

## 数值口径

`diagnostic_samples.csv` 中 selected/oracle/regret/reference_score 使用 0–1；报告表格乘 100。候选汇总 JSON 的 selected/oracle/regret/topK 已是 0–100。完整官方聚合 JSON 中 official_metrics 为 0–1，row_mean 和 additive_loss_points 为百分点。State associations 中 mean/below50_rate 为 0–100；Navtest 代理布尔均值为 0–1。

V1 安全候选指 NC、DAC、TTC 均完全通过；V2 单帧安全候选还要求 DDC、TLC 完全通过。HQ_count 另外要求总分至少 0.9。Oracle 是池内最高真值，不是可部署的预测分。closest_HQ_ADE 是所选轨迹与最近 ≥0.9 候选的时间对齐平均位置差，单位米，不是车体安全裕度。

Navhard 候选评分是原生 reactive V2 单帧口径，不含 EC 和两阶段权重。完整 Navhard 阶段结果使用官方加权聚合；状态分组和损失拆分使用等权行统计，两者不能混用。

当前 P 模型均有全 64 主监督。不存在将旧 E 模型稀疏标签结果冒充本轮 P 模型诊断的情况。所有新增数据建议仍是待验证的研究方向，不是已取得的训练提升。

## 可复核范围

公开的场景级表支持重新计算选择/oracle均分、覆盖和参考对照；分组统计支持检查报告表格。完整官方逐场景 CSV、原始候选坐标/分项、控制执行状态及模型权重没有随文档上传，重新运行 evaluator 需要实验环境中的这些资产。原始归档保留首次失败尝试和最终完成结果。
