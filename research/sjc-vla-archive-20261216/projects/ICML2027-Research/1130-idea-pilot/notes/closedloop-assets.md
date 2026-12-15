# 可复核的真实闭环成本与评分资产

## 首选：Qwen-Drive 的 HUGSIM 闭环

`/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/accepted/hugsim/attempt-000/rollout-index.json` 可直接连接逐回合文件。实际读取 index：**436 场景，每个场景都同时包含 IL、RL 各三个驾驶种子，共 2,616 条闭环**。这是 IL 和 RL 两套驾驶策略的真实 HUGSIM 闭环，不是离线轨迹评分；两套共享 VLM 而动作专家权重不同。验收汇总 `.../accepted/hugsim/acceptance.json`，协议 `Qwen-Drive/1126-batch1-baseline/PLAN.md`。

index 的每行含 `case.scenario_id/model/seed/controller/scenario/yaml_sha256`、`episode`、最终 `score.hdscore/pdms/nc/dac/ttc/c/rc`。`episode/` 内 `OFFICIAL_METRICS.json` 是 HUGSIM 官方最终及逐时刻分项；`COMPLETE.json` 含终止原因、碰撞、`episode_seconds`、每步 `milliseconds`、会话种子和 `simulator_seed`。这些分数与回合总时长是结果或成本标签，只有回合结束后可用，不能作为决定是否开跑该回合的输入。运行时长是该运行环境实际 wall time，而非设备无关固有成本；特别注意首步冷启动与并发、路径读写等影响。

逐回合 `inference.jsonl` 首行为决策步 0，含生成 `reasoning` / token IDs、实际生成的 `native_trajectory` (50×3)、提交 `submitted_trajectory` (8×2)、`input.ego_observation`、导航、相机与自车时间索引。`camera-frames.zip` 为记录的输入画面。首步成本不可忽略：先生成 IL/RL 某侧首步轨迹或文本，已经发生对应的前向推理；若要同时比较两侧轨迹必须将两侧首步成本计入，不能视为免费。共享 VLM 是否允许只运行一次需要实际复用设计及计时验证。首帧前由首帧图片和初速度补历史，非真实过去的多帧观测。

### 六个实际回合抽检

同场景 `pandaset/scene-034-hard-00`，两策略各 seed 20261121/22/23，固定 YAML `cbc001b71b6949370d7e1d0f41b05288f204333f7584cb1bdd8bbb41ef569b4c`，同 `corrected_heading_v1` 控制器，六个回执的 `simulator_seed` 均为 3991284986；首步时间均为 0，首步 ego_velo=1.0、accelerate=0.0、command=2，ego_box 一致。历史协议以每场景固定交通种子，策略种子控制每步动作采样；它们**不构成三个独立随机交通未来**，之后不同动作会导致闭环状态分叉。相同 seed 在两策略之间也不能仅凭名字认定底层噪声逐位匹配。

| 策略 | seed | 官方 HD-score | 实际回合秒数 | 决策步数 |
|---|---:|---:|---:|---:|
| IL | 20261121 | 0.0680218 | 45.161 | 20 |
| IL | 20261122 | 0.0560136 | 39.004 | 20 |
| IL | 20261123 | 0.0687559 | 39.399 | 20 |
| RL | 20261121 | 0.0849432 | 47.904 | 22 |
| RL | 20261122 | 0.0760041 | 40.790 | 21 |
| RL | 20261123 | 0.0777249 | 39.130 | 21 |

路径按 index 中 episode 字段定位；例如第 1 条：`/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/hugsim-full/part-00/rank-00/il/eval/episodes/pandaset/scene-034-hard-00/20261121/attempt-000/`。首步生成用时以 `COMPLETE.json` 的 `decisions[0].milliseconds` 计，本样例 IL 三种子 3062/1738/1689 ms、RL 3015/1742/1677 ms，含首条冷启动的可能影响。实际首步图片字节、跨模型模型输入张量和初始全部交通体状态未在本次逐字节比对；不将场景/YAML及 ego 一致夸大为全观测等价证据。

## 对候选经济问题的适用性

该资产支持先看可得的初始场景输入或已付费的首步规划，预测后续完整回合得分差及成本；每策略各 3 个动作随机样本可作小样本先导，独立单位应按重建场景或 session 聚类，不把 2,616 条当独立路况。初始场景材料、首步生成和完整回合各自有成本；在“是否付费运行一次完整回合”之前禁止访问该回合的 `COMPLETE.json`、`OFFICIAL_METRICS.json`、首步之后的 `inference.jsonl` 等结果。若第一步并非免费，预算中要先扣首步推理费。三采样无法稳健估计各场景复杂尾部或多交通分布。此项为资产可行性核查，不是新算法的闭环效果。
