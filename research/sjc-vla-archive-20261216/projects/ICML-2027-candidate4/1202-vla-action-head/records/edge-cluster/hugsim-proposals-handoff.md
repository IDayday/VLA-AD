# G2 多候选 HUGSIM 交接

三条策略绑定同一份全 A G2 `winner-271011` 生成器下的三个完整可部署权重。另两条仅替换用 5,120 场重训的 `value.*`，部署复用 `edge_full_support.calibrate.load_policy`。`runtime/edge-hugsim/proposals-v1/freeze.json` 保存三个权重、已冻设计回执、41 个逐位相同的非价值张量名及 16 场技术门清单。研究口径见[登记](../../research/edge-hugsim-proposal-followup.md)。

| 阶段 | 公共任务或证据 |
| --- | --- |
| 新权重单卡真实闭环 | `runtime/edge-hugsim/proposals-v1/engineering/complete.json` |
| 真实 16 卡技术门 | `c4-edge-1204-hugsim-proposals-gate-v1` |
| 全 A 原始多候选 | `c4-edge-1204-hugsim-proposals-winner-g2-v2` |
| 校准到学生自身提案 | `c4-edge-1204-hugsim-proposals-native-soft-mix-g2-v2` |
| 同量校准到教师提案 | `c4-edge-1204-hugsim-proposals-teacher-native-soft-mix-g2-v2` |
| 原始多候选的 436 场成对原生指标 | `c4-edge-1204-hugsim-proposals-pair-winner-v1` |
| 自身提案校准相对原始多候选、专家与BC | `c4-edge-1204-hugsim-proposals-pair-native-soft-v1` |
| 三条多候选与原先参照的正式指标 | `c4-edge-1204-hugsim-proposals-pair-all-v1` |

任务按科学验收状态依次领取，16 卡工单同时分配 96 CPU。物理技术门由发布节点 `dlch36bkb1sl1c3u` 实际领取。三个正式臂定向 G2 节点 `dlc1y655hnd6ohva`，发布节点可接续全量源 A 的正式计算。旧未领定义的 SHA 和新任务对应关系见[路由回执](hugsim-proposals-g2-routing.json)。GPU任务启动后使用相同 `actor.py` 与原生闭环逐场记录执行动作、真实传感器、过去状态和原生计分，完成一个正式臂后发布各自的 `rollouts-ready.json`。校准臂接在原始多候选后，可由公共队列自行继续。汇总复用先行 `runtime/edge-hugsim/formal-v1` 的专家和 BC，仅在全部正式覆盖并逐场核对首请求后发布，输出分别为 `winner-native-paired.json` 和 `all-native-paired.json`。

独立工单失败时从项目输出对应的 `rank-*.log` 和逐场回执定位。确认原工单已终结后，以同一签名和角色新建公共队列重试。启动器归档先前 worker 设备回执，校验已验收的逐场输出并补齐余项。公开工单进程退出只是运行回执，完整成绩以项目配对文件为据。

2026-12-04 07:22 UTC 已核实首轮专家、BC 和 DrivoR 共 1,308 次正式闭环，结果位于 `runtime/edge-hugsim/formal-v1/complete.json`。新三臂各 16 场的技术门已完成，真实执行 1,800 步，证据是 `runtime/edge-hugsim/proposals-v1/gate/rollouts-ready.json` 和同目录 `bf16-first-feature-parity.json`。全量原始多候选已于 07:21:46 UTC 在 G2 真实领取，同时源 A 原生评分占用 72 个独立 CPU 核。发布节点在技术门后归还该组 16 卡配额。

2026-12-04 08:04 UTC，原始多候选与自身提案校准的全部 436 场均已正式配对。各自证据为 `winner-native-paired.json`、`native-soft-mix-native-paired.json`。原始多候选和自身校准的 HD-score 分别为 18.573 和 18.596，校准配对差 +0.023，按重建抽样的 95% 区间为 −2.138 至 +2.100 点。教师提案校准已经在同一 G2 节点接续。三头完整汇总仍由队列等其正式回执自动触发。

## 监控交回

截至 2026-12-04 08:06:41 UTC，教师提案校准正式臂 `c4-edge-1204-hugsim-proposals-teacher-native-soft-mix-g2-v2` 在 G2 Job `dlc1y655hnd6ohva` 使用 16 张实际 PPU 和 96 CPU，已有 102/436 场通过逐场验收。运行进展见公共领取目录的 `PROGRESS.json`，项目审计输出在 `runtime/edge-hugsim/proposals-v1/teacher-native-soft-mix/`。

`c4-edge-1204-hugsim-proposals-pair-all-v1` 已公开入列，通过五个科学回执状态接续。尾臂发布 `teacher-native-soft-mix/rollouts-ready.json` 后，CPU 汇总复核三条多候选及复用的专家、BC 的冻结政策和同场首请求，随后发布 `runtime/edge-hugsim/proposals-v1/all-native-paired.json`。两项工单的当前源文件均与公开签名一致，后续由主智能体跟踪。
