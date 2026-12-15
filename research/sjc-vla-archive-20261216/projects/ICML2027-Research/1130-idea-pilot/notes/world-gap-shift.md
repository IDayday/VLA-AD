# 独立车距与未见决策时刻

冻结测试包含 28 个原重建和 54 个新时刻，全部来自旧训练留出的第 3 和第 4 折，分别有 26 和 28 个新时刻。26 个重建保留两个不同的自车状态，另外两个各保留一个。新时刻距原决策时刻 0.25–3.00 秒，中位数 0.50 秒。同一重建内两新时刻相隔 0.25–2.75 秒，中位数 1.00 秒。中心车距与自车速度的 Pearson 相关系数为 0.018。此前的固定近、中、远距离直接依赖自车速度，本设计用输入哈希给出独立的连续位移和车速，再执行原有的几何可行性筛选。

## 冻结抽样

每个严格场景对沿用原清路 IL 真实轨迹。候选决策步为 6–20，排除该重建的所有旧决策步。每个候选独立使用四个 SHA-256 域确定排序、中心车距、慢侧速度和快侧速度。三项数值的目标均匀范围依次是 10–34 米、0.3–2.5 m/s 和 3.5–7.5 m/s。每个状态只抽一次，按固定哈希排序接受前两个满足条件的不同状态。

验收要求真实 1.5 秒可用历史、沿用原直行条件、自车从未与两套匀速历史接触、历史交通体与重建路线距离不超过 5 米。保存全部 420 个候选和逐例理由。除历史筛选外，还记录交通体在未来 4 秒与重建路线的距离供敏感性检查。

| 分布或几何核对 | 实际接受的 54 例 |
| --- | ---: |
| 中心距最小／中位／最大 | 10.60／21.51／33.66 m |
| 慢侧速度最小／中位／最大 | 0.30／1.46／2.44 m/s |
| 快侧速度最小／中位／最大 | 3.68／4.99／7.44 m/s |
| 自车速度 vs 慢侧、快侧速度 Pearson | −0.210／+0.218 |
| 最小历史自车与交通体盒间距 | 0.806 m |
| 最大历史交通体路线距离 | 4.396 m |
| 未来 4 秒交通体离重建路线超过 5 米 | 9 |

420 例中，28 个属于旧决策步，13 个超出清路原回合，92 个未满足直行速度或转向限制，23 个未通过历史几何。几何拒绝中有 17 个历史接触、7 个超过路线阈值，其中一例同时触发两项。另有 210 个候选通过几何、位于同重建两次配额之后。候选顺序及几何判断均未读取目标模型输出或反事实结果。

## 原生运行入口

同一重建的两个新状态复用原生场景资产，分别渲染慢、快世界的 3 路相机与 4 次曝光。当前 RGB 要求逐像素相等。Qwen 每例同噪声做两世界及一次新鲜重复当前帧，每个分支生成原生 RL、IL 动作和独立缓存向量。完整产出单列保存在 `inputs/world-gap-shift/rendered` 和 `results/world-gap-shift`。

决策特征先于标签冻结。输出每个候选的案例 ID、动作名、以自车为原点的 17 个位置与航向点、4 秒名义里程。固定 2 动作与密集 23 动作沿用原速度控制。IL3 使用重复当前帧的原生 IL 和沿同一路径以 α=0.65、0.25 变速的动作。RL2 使用同一观测的原生 RL 与 α=0.40 变速。独立反馈文件只给规定速度及固定两动作接触。目标评价单独报告两种前车速度下的接触、首碰步和按名义直行里程归一化的得分，世界坐标和自车坐标的分离轴结果逐例核对。

10 个已归档原案例的小样核对中，密集动作的接触、分数和 IL3 的原始轨迹、首碰步均与源结果吻合。IL3 重新求解跟踪器的最大路径坐标差为 0.000085 米，最大归一化分差为 0.00025 点。

54 个新状态全部通过三路相同当前像素、连续历史、两头共同噪声和六条轨迹的独立验收。原生渲染 174.39 秒，Qwen 459.50 秒，独立 CPU 验收 11.72 秒。54×28 条候选轨迹在标签前冻结，模型部署选择与几何证书先锁定。目标标签逐例检验原世界坐标和发布的局部坐标有相同的接触及首碰步。[盲特征](../results/world-gap-shift/blind-features.json) · [固定探测反馈](../results/world-gap-shift/probe-only.json) · [目标标签](../results/world-gap-shift/private-labels.json) · [解盲顺序和哈希](../results/world-gap-shift/label-release-lock.json) · [验收回执](../results/world-gap-shift/acceptance.json)

- [冻结规则](../inputs/world-gap-shift/protocol.json) · [新状态清单](../inputs/world-gap-shift/manifest.json) · [候选、排除及分布](../inputs/world-gap-shift/cpu-preflight.json)
- [几何生成器](../src/world_gap_shift_inputs.py) · [原生渲染及 Qwen 入口](../src/world_gap_shift.py) · [渲染启动脚本](../src/world_gap_shift_render.sh)
- [候选轨迹和独立标签生成器](../src/world_gap_shift_scores.py)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python -B src/world_gap_shift_inputs.py
CUDA_VISIBLE_DEVICES=0 bash src/world_gap_shift_render.sh
CUDA_VISIBLE_DEVICES=0 bash src/qwen_run.sh src/world_gap_shift.py infer
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python -B src/world_gap_shift.py accept
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python -B src/world_gap_shift_scores.py features
```

盲特征发布后，固定反馈和完整私有标签分别用 `world_gap_shift_scores.py probes`、`world_gap_shift_scores.py labels` 生成。
