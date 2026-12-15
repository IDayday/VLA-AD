# 纯软分及纯原生值重训追补交接

两条追加对照均从既有 G2 `edge-full-support/design/freeze.json` 取训练种子 271011、271012 的完整模型。训练照旧冻结，两个独立数据范围均已通过四模型八个真实场景的导出检查。独立盲审后追补的范围见 [NavHard 登记](../../research/edge-full-support-navhard-followup.md) 和 [NAVTEST 登记](../../research/edge-full-support-navtest-followup.md)。

| 追补 | 公共任务 | 真实范围 | 原生来源与配对输出 |
| --- | --- | --- | --- |
| NavHard | `c4-edge-1204-full-support-navhard-refit-controls-v1` | 5,912 实体与 225 原生组 | `runtime/edge-full-support/navhard-refit-followup-v1/complete.json` |
| NAVTEST | `c4-edge-1204-full-support-navtest-refit-controls-v1` | 12,146 场与两版原生 | `runtime/edge-full-support/navtest-refit-followup-v1/complete.json` |

NavHard 工单定向 G2，priority +2。NAVTEST 工单限于两个已授权节点，priority +3。两者各用 64 CPU，并让优先级更高的全 A 工作先领取。工单输入为已发布的冻结和样本导出状态，无需交互继续。完整结果之后读取逐组配对区间。NavHard 同时保存 225 原生组、34 源录制及 U17 回放索引证明，主比较以 `soft-teacher_minus_native-soft-mix` 保存，可换算方向。NAVTEST 保存 44 源录制和 136 日志片段，直接读取 `native-soft-mix_minus_soft-teacher`。各结果均以官方原生百分点为单位。

2026-12-04 08:02 UTC，两个正式工单均已结束且科学配对回执齐全。混合减纯软分为 NAVTEST v1 +0.364 点（44 录制 95% 区间 +0.253 至 +0.486），NAVTEST v2 +0.0981 点（−0.00023 至 +0.215），NavHard −2.935 点（225 组 −4.441 至 −1.472，34 录制 −4.122 至 −1.488）。逐种子和原始读出比较见两个 `complete.json`。
