# ReCogDrive 零样本 HUGSIM

已核对静态资源、修正航向控制器和 NAVTRAIN 真图推理。新动作头的 HUGSIM 闭环与评分在封板后启动。当前交付包括冻结计划生成、单卡与 16 卡运行、完整人口验收和配对汇总。[静态场景与历史基线](../evidence/zero_hug/static.json) · [NAVTRAIN 实际推理](../evidence/zero_hug/navtrain-fixture.json) · [控制器与运行时静态复核](../cache/zero_hug-runtime/static-render-v2/ABI.json)

## 固定评测口径

- 使用小写 `/mnt/data/hugsim` 的 436 个发布兼容配置，来自 81 个重建。分域为 KITTI-360 113、nuScenes 88、PandaSet 127、Waymo 108。436 个 YAML 的摘要与两套既有清单一致。逐一确认 348 个非空场景与车辆文件、16 个 HD 地图缓存目录。[Alpamayo 兼容人口](/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/population.json) · [ReCogDrive 冻结人口](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/resources/PREPARED_POPULATION.json)
- 两臂共用当前前视 RGB、从因果历史插值得到的四个 0.5 s 自车位姿、当前速度与加速度、由当前转向估计的横向加速度及模拟器路线指令。启动段仅用当前速度向后补齐。既有右、左、前映射到 NAVSIM 右、左、直。40 个 0.1 s 原命令取索引 `4,9,…,39`。独立 clean 的八个 0.5 s 命令与 IL 走同一坐标变换，统一转成 HUGSIM 的 `(右, 前)`。封板支持旧配置和统一 public、transport、clean JSON。[原观察与坐标适配](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/frozen_code/r006/hg_observations.py) · [双头入口](../src/zero_hug_actor.py)
- 冻结 `corrected_heading_v1`、0.25 s 环境步进和原生 iLQR 的 100 次迭代、50 ms 墙钟、10⁻⁶ 收敛设置。两臂都用发布坐标记录及官方 `hugsim_evaluate`。相同配对以同一 GPU 和 rank 重置两次环境，首帧 RGB 与状态摘要完全一致作为验收条件。每卡一套模拟器和一个共用 VLM 的双头 actor，两个进程的 RNG 隔离。保留 Alpamayo 已使用的终点导航指令修复，两臂统一使用。[修正控制器源码](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/frozen_code/r006/hg_controller_diagnosis.py) · [终点适配源码](/mnt/workspace/Alpamayo/1121-first-baselines/code/hugsim/nav_endpoint.py) · [墙钟敏感性复核](/mnt/workspace/ICML-Drive-Composition/1202-factorial-policy/logs/hug/controller-reproducibility.md)
- 每个配置执行 S0–S4，交通种子按场景固定。IL 的逐步 DDIM 种子沿用原 `SHA256(SHA256(scenario|step)[:24]|20261008|noise)[:8]` 规则，新头确定性排序。2,180 对共 4,360 条回合，最多每回合 400 步。每个 rank 内交替先执行的头。均值以所有发布配置等权，保留逐域及逐噪声结果和按重建聚类配对区间。[原 ReCogDrive HUGSIM 评测协议](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/resources/PROTOCOL.json)

## IL 基线

历史 `corrected_heading_v1` 官方 ReCogDrive-IL 基线的 436×5 个种子回合全部存在，共 70,187 步，HD-score 0.16811075。它含历史执行环境与不同批次的重试回合。鉴于冻结 VLM 以往跨环境回放实测有差异，正式配对用当前冻结 ReCogDrive-VLM-2B、官方发布 IL 头和原来的五步 DDIM 重跑。真实 NAVTRAIN 联调验证已部署的 IL 头 347 个张量与公开权重逐位相同。[原始历史 IL 回合表](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/evaluation/full_v2/EPISODES.csv) · [历史验收](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/evaluation/full_v2/ACCEPTANCE.json) · [IL 权重核对](../evidence/zero_hug/navtrain-fixture.json)

## 封板后启动

由负责人提供冻结模型清单。路径可相对于该清单或使用绝对路径。`head` 可从训练 checkpoint 的 `config` 读取，也可显式给出相同的 `HeadConfig`。`state_key` 默认为 `model`，裸 state dict 可指定 `null`。`decision` 支持外部冻结的 `k`、`prior_weight`、`blend`，省略的值沿用动作头定义。

```json
{
  "name": "frozen-action-head",
  "checkpoint": "<冻结checkpoint绝对路径>",
  "state_key": "model",
  "cells": "<冻结cells绝对路径>",
  "tracking_table": "<冻结tracking-native-v22目录>",
  "decision": {}
}
```

`single` 为单卡一个配对，`gate` 为 16 卡每卡一个配对，四域各四个重建且覆盖 HD 地图，`full` 为正式全量。切换阶段或模型产生独立计划和输出目录。冻结计划绑定模型、候选表以及控制器与动作头等代码的摘要。运行器根据实际 Torch/CUDA ABI 选择已有只读渲染器，将地图和运行缓存置于本任务输出目录中。16 卡短入口可供已绑定队列调用，默认节点为 `dlcapsaa397jh5ti-master-0`，使用调度器分配的 16 个 `CUDA_VISIBLE_DEVICES`，一渲染进程加一双头 actor 每卡。单卡启动应显式选择一张已授权设备。

```bash
python -B "$task/src/zero_hug_protocol.py" freeze \
  --scope single --model "$frozen_model_spec" --output "$task/cache/zero_hug-single-plan.json"
CUDA_VISIBLE_DEVICES=0 bash "$task/src/zero_hug_run.sh" run --mode dsw \
  --plan "$task/cache/zero_hug-single-plan.json" --output "$task/cache/zero_hug-single-run"

# scope=gate 或 full 的计划由上面的 freeze 入口生成，mode=dlc 从队列读取设备分配。
bash "$task/src/zero_hug_run.sh" run --mode dlc \
  --plan "$task/cache/zero_hug-full-plan.json" --output "$task/cache/zero_hug-full-run"
```

每个已完成配对提交 `PAIR.json`，异常重跑以同设备重做未验收配对。验收核对全量场景×噪声、设备分配、终止标记、两臂首帧摘要、原始物理帧和官方指标摘要，以及新头每步选中候选与发布词表的一致性。`ACCEPTANCE.json` 写入配对和按重建聚类汇总。队列运行过程记录每 rank 完成对数、整体用时、每回合的 VLM、动作头、控制器和渲染用时。相同 iLQR 的墙钟停止条件仍存在，同卡配对和低并发减少了这一影响。[运行与验收入口](../src/zero_hug_run.py)

真实 NAVTRAIN 单卡联调的预热中位延迟为新头 416 ms、官方 IL 490 ms，含 VLM；新动作头约 4.4 ms，原生 IL 解码约 84.1 ms。峰值分配约 5.18 GB。这些数字来自同一 NAVTRAIN 图像复放，尚未测量本次 HUGSIM 渲染吞吐、DLC 目标设备或任何新模型 HUGSIM 分数。[NAVTRAIN 用时收据](../evidence/zero_hug/navtrain-fixture.json)
