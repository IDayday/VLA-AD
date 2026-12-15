# HUGSIM 分叉冒烟

本次检查同场景下更换四步规划头，能否在相同起始状态和噪声下改变车辆实际执行的动作。两条后续动作噪声流把四步窗口中的行为差异与窗口之后的随机续驾区分开。四个场景用于工程验收和观察案例，样本量支持的结论限于本组回放。

## 固定样本与回合

公开盐 `icml27-hugsim-fork-smoke-v1` 在四个数据源分别按哈希选一个基础重建，再选同重建下的一个兼容 YAML。选择输入来自 Qwen batch-1 的 436 个场景资产清单。每个场景四个臂，窗口 IL 或 RL，交叉固定续驾流 `20261201` 和 `20261202`。初始步骤和窗口的动作 seed 为该场 `session_seed + step`。仿真交通的随机种子沿用源代码从场景 ID 生成，各臂相同。 [冻结的 16 回合清单](../inputs/qwen-hugsim-forks.json)

| 数据源 | 兼容场景 | HD 地图 |
| --- | --- | :---: |
| KITTI-360 | `scene-8240_8440-easy-00` | 关 |
| nuScenes | `scene-0254-medium-01` | 开 |
| PandaSet | `scene-044-hard-00` | 关 |
| Waymo | `scene-177619591943-easy-00` | 关 |

每个原生物理步 0.25 秒。0–7 步固定 IL，8–11 步切到指定头，两头在同一场景的同一步使用相同动作噪声。第 12 步起统一 IL，动作种子从 `场景 ID、续驾流 ID、规划步` 散列生成，两条流均与前缀和窗口的种子无交集。每步只执行一个动作头和一个候选。自然终止回合保留在分母，记录它是否到达第 8 步，以及是否完成窗口。首次 KITTI-360 另有一个全程上游原生 IL 对照，与首臂比较前八步状态、相机 SHA-256、处理后输入、实际动作种子和噪声指纹，以及送达控制器的轨迹与控制数值。它单列，和四场 16 臂的工程分母独立。

## 运行与回执

```bash
cd /mnt/workspace/ICML2027-Research/1130-idea-pilot
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/qwen_hugsim_protocol.py

# 在同一任务包建立可写地图缓存副本，运行时依赖通过链接只读使用。
mkdir -p env/hugsim/runtime
if [[ ! -d env/hugsim/runtime/map_cache ]]; then
  cp -a --reflink=auto \
    /mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/map_cache \
    env/hugsim/runtime/map_cache
fi

CUDA_VISIBLE_DEVICES="${QWEN_PILOT_DEVICE:?先设置已授权的设备号}" bash src/qwen_hugsim_run.sh
```

使用本任务包的 `env/hugsim/runtime/`、`tmp/hugsim/`、`env/qwen-cache/` 和 `results/qwen-hugsim-forks/`。运行时先重定向 `simulator.RUNTIME` 再调用上游环境准备，`no_raw_nuscenes` 和 nuScenes 地图缓存由本任务包持有。复用 Qwen batch-1 `hug_capture` 的 RGB 时间采样和 `History` 观察构造。复用 Alpamayo `simulator.run_episode`、相同三相机、航向修正控制器与 HUGSIM 官方评测。外层增加按回合的观测、控制日志，物理步进、双 reset、提前终止和正式评分仍在上游函数中执行。`binding.json` 记录源文件和运行器 SHA-256。

`fork-steps.jsonl` 逐帧记录前后自车状态、交通包围盒摘要、三相机像素摘要、历史帧时间和导航、实际模型头与噪声、原生 50×3 与控制器输入 8×2 轨迹、实际加速度和转向角速度、碰撞、末端路程、路线完成率和用时。上游 `COMPLETE.json` 的 `inference_seed` 保留原固定递增校验，用作请求序号。实际传给动作专家的 seed 见 `fork-steps.jsonl` 每行的 `action_seed`，与真实噪声 SHA-256 一起审计。`OFFICIAL_METRICS.json`、输入 `data.pkl` 和运行器 `ACCEPTED.json` 供逐臂复核。相同臂成功后，重复提交相同协议复用完整回执并校验计划与日志摘要。

## 物理前缀一致性与续驾头扩展

原始 KITTI-360 原生控制和调度首臂在前四步完全一致。第 4 步自车起始状态、图像、模型输入、噪声和计划仍一致，实际加速度相差 `3.38e−7`。同输入的 CPU 求解轨迹重现了两个值，分别在第 27、29 次迭代取得。上游 iLQR 允许按 50 毫秒墙钟提前停止，第 29 次收敛。小幅控制差传播到第 6 步图像摘要，第 7 步原生坐标最大绝对偏差达到 0.161。严格身份检查因此中止第一版运行。两回合和诊断均保留。 [原始身份回执](../results/qwen-hugsim-forks/native-prefix-parity.json)

恢复版从同一个冻结模型计划和真实模拟开始。在共享前缀及需要复用的相同窗口内，模型仍每步计算一条原生轨迹，渲染、交通包围盒、处理后模型输入、噪声及计划全部与选定的真实源步核对。再用该源步已经实际执行过的控制推进真实物理，并逐步验证状态及结束条件。保留计时 iLQR 原本给出的 `nominal` 及求解迭代数和实际执行的 `applied`。第一条触发干预的窗口独立用计时控制器在线求解，其他同窗口头分支复用其对应的四步，分叉后采用各自实际计划与上游计时控制器。窗口或续驾中的墙钟截断作为运行扰动保留在回执。恢复使用原四场景、原 16 臂和相同的种子，结果写入 `results/qwen-hugsim-forks-replay/`。

扩展复制原协议，并把第 12 步起的接管头改为 RL。原结果和新增 16 臂合成 32 回合。扩展每个臂先验证同原对应臂的前 12 个物理步，沿用同一个动作噪声序列，随后用另一动作头重新生成并执行轨迹。第一次续驾种子先跨四场跑 IL/RL 窗口对，再处理第二次种子。 [扩展清单](../inputs/qwen-hugsim-forks-rl-continuation.json)

```bash
# 使用现有原生对照及诊断，先完成原16臂的恢复，再启动独立扩展。
CUDA_VISIBLE_DEVICES='' bash src/qwen_hugsim_extension.sh freeze
CUDA_VISIBLE_DEVICES="${QWEN_PILOT_DEVICE:?先设置已授权的设备号}" \
  bash src/qwen_hugsim_extension.sh base-replay
# 主试验的单卡窗口结束并交回设备后，显式接续扩展。
CUDA_VISIBLE_DEVICES="${QWEN_PILOT_DEVICE:?先设置已授权的设备号}" \
  bash src/qwen_hugsim_extension.sh managed --resume-after-dsw-window
```

`managed` 每次真实启动下一臂前检查 `results/qwen-hugsim-forks-rl-continuation/pause-after-arm.request.json`。在途回合自然结束并通过匹配核验后，才停止调度并关闭 GPU actor。重新获授权后归档请求，再从相同入口恢复，先验收并复用完整已接受回执。两面板完成后运行 `PYTHONDONTWRITEBYTECODE=1 python -B src/qwen_hugsim_contrasts.py --require-complete --output results/qwen-hugsim-forks-rl-continuation/contrasts-final.json`，输出逐场逐种子窗口差、续驾交互、名次翻转方向和种子敏感性。

原 16 臂已全部验收，逐臂模拟输入、官方评分和动作日志的 SHA-256 均复核一致。总计 962 个物理步，单回合 14–132 步，16 臂均至少执行一次续驾动作。前八步共状态和真实控制的检查全部通过，原生身份对照的五个数值差观测最大值均为零。正式基线面板在进入第一个回合后用时约 32 分 52 秒。 [原 16 臂验收](../results/qwen-hugsim-forks-replay/acceptance.json) · [逐步同一性](../results/qwen-hugsim-forks-replay/native-prefix-parity.json)

在固定 IL 续驾头、固定四步窗口下，Waymo 的窗口 RL 相对窗口 IL 的 HD-score 差在两条续驾噪声流下为 +0.60604 和 −0.03070。此个例显示同一真实窗口的比较可以随续驾变化。 [原逐场成对对照](../results/qwen-hugsim-fork-contrasts.json)

新增 RL 续驾面板的首臂自然完成路线，共 259 步，耗时 515.7 秒。前 12 步状态、相机、模型输入、动作噪声、计划及执行控制与原对应臂一致。完成官方评分和匹配验收后，在第二臂启动前交回 DSW 单卡。回执保留原始调度让位记录和下一臂，可用于续跑验收。 [首轮交卡回执](../results/qwen-hugsim-forks-rl-continuation/first-handoff.json)

## 完整 32 回合的续驾交互

4 个场景、2 条噪声流、2 个窗口头和 2 个续驾头的 32 回合全部通过官方评分与回执核对。8 个场景与种子组合的四个臂都完成窗口并实际执行续驾，没有窗口前或续驾前自然终止，也没有达到官方步数上限而截断。原 IL 续驾 962 个物理步，每臂 14–132 步。新增 RL 续驾 1,414 个物理步，每臂 14–269 步。两组共 2,376 步。新增每个臂的前 12 步均与对应原臂匹配，核对中的状态、轨迹和实际控制数值最大差为零。每组同时验证了续驾入口的图像和模型输入，以及续驾期间各臂共同执行步的实际噪声。 [独立扩展验收](../results/qwen-hugsim-forks-rl-continuation/acceptance.json)

表中每个差值都是同续驾头、同噪声流下的窗口 RL 减窗口 IL，以官方原始 0–1 HD-score 表示。交互是 RL 续驾下的窗口差减去 IL 续驾下的窗口差。

| 场景 | 续驾流 | IL 续驾窗口差 | RL 续驾窗口差 | 交互 | 名次翻转 |
| --- | ---: | ---: | ---: | ---: | :---: |
| KITTI-360 | 20261201 | +0.029636 | −0.527030 | −0.556666 | 是 |
| KITTI-360 | 20261202 | +0.040171 | −0.543116 | −0.583287 | 是 |
| nuScenes | 20261201 | −0.012446 | −0.000616 | +0.011830 | 否 |
| nuScenes | 20261202 | −0.004051 | −0.019254 | −0.015203 | 否 |
| PandaSet | 20261201 | +0.008981 | +0.008981 | 0 | 否 |
| PandaSet | 20261202 | +0.008981 | +0.008981 | 0 | 否 |
| Waymo | 20261201 | +0.606038 | +0.392442 | −0.213596 | 否 |
| Waymo | 20261202 | −0.030698 | −0.011194 | +0.019504 | 否 |

更换续驾头导致 2/8 个组合翻转，均来自 KITTI-360，两条噪声流的方向一致。固定续驾头、更换噪声流时，Waymo 在两个续驾头下都翻转。两个现象分别表明续驾策略和动作噪声可改变整回合对同一四步窗口的评价。证据仅覆盖四个重建，后半程依然使用上游的计时控制器。 [完整对照、分项与种子敏感性](../results/qwen-hugsim-forks-rl-continuation/contrasts-final.json)
