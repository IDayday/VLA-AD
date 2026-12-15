# AlpaSim eval875 零样本闭环评测

本任务以公开 ReCogDrive 2B IL 为对照，比较在 NAVSIM 冻结的单次直接轨迹头。每臂使用同一 NuRec 26.01 本地 `eval875`、主种子 `20261122` 和官方 Evaluator。套件仅用于最终闭环评测及接口验证。模型、检查点和特征宽度须在正式运行前冻结。当前已通过 CPU 静态配置、双臂 RPC 及一条真实输入重放。真实渲染、模型前向、控制器闭环和正式成绩仍需 DLC 运行。

## 套件和配对条件

- Alpamayo 与 Qwen-Drive 的本地评测清单有完全相同的 875 行，每个 `clip_id` 的所有字段均匹配。875 个唯一 USDZ 逐个检查了文件大小，合计 1,695,681,583,203 字节。清单 SHA-256 为 `ef3b00c32a514344eb49864259b661cea0efc1899918c4275a797995e7cf4dca`，NuRec 数据 revision 为 `ebbb8d5b433bcf072451a55e3d8b86c5ed7a9396`。全部 `policy_start_us` 为 `AUTO`。[清单和成本核验](../records/alpasim-asset-audit.json)
- AlpaSim workspace `0.197.0`，历史本地源码冻结引用 `58d2559aa66eed40aca43cb463d866816766f341`。运行环境中 runtime、Evaluator、控制器、gRPC 分别绑定 `3.1.0`、`1.36.0`、`1.24.0`、`0.56.0`。服务上报标签为 runtime `0.3.0`、NuRec GSplat `26.10.0` 和 physics `0.2.0`。每次作业记录关键源码、配置、检查点及 carline 来源 SHA-256。[本地版本记录](../records/alpasim-asset-audit.json) · [NVIDIA AlpaSim](https://github.com/NVlabs/alpasim) · [NVIDIA NuRec](https://github.com/NVIDIA/NuRec)
- 两臂沿用 Alpamayo 原生 IL 的场景 carline 和 hood 分配、记录的 V5 导航、2.2 秒记录轨迹预热、100 ms 重规划及控制步长、最多 199 步的场景窗口、20 个 0.1 秒控制步的非线性 MPC。允许场景数据窗口裁剪。使用 front-wide 单视角，配置 1080×1900、30 ms 快门。历史真实 RPC 解码得到的帧为 1080×1920，验收以真实解码尺寸和哈希为准。[配置配对验证](../records/alpasim-config-final/acceptance.json) · [真实首帧验证](../records/alpasim-historical-ingress/acceptance.json)
- 同一分片中，两臂在同一张卡上依次运行，并使用相同 case、seed、控制器、渲染器和物理配置。验收检查 ASL 的 driver session seed、前向计数和首帧解码 RGB、时间戳、位姿与状态哈希逐个相同。首步之后由各自已执行动作决定观测。单主种子共 1,750 个 rollout。历史重复种子 `20261121`、`20261123` 有独立入口，当前正式范围为 `20261122`。[运行入口](../src/alpasim_run.py) · [验收入口](../src/alpasim_audit.py)

## 双臂模型及输入边界

| 项目 | 公开原生 IL | 直接轨迹头 |
| --- | --- | --- |
| 模型 | 原 gRPC driver 从官方 IL checkpoint 与公开 ReCogDrive-VLM-2B 加载，保留 DDIM `[80,60,40,20,0]` 及原随机种子语义 | 本任务的 `DrivingPolicy.from_features(z, mask, aux)`，每个观测只返回一条轨迹 |
| 视觉状态 | 使用原 `ReCogDriveModel.predict` | `384` 路径使用冻结的公开 IL 特征投影和训练一致的 64 个 BF16 token，调用前转换为 float。`1536` 路径用公开 VLM 的未投影 64 个 token |
| 条件 | 单张 RGB，过去 1.5 秒、2 Hz 采样的四个位姿，当前 rig 平面速度和加速度，离散四类导航指令 | 相同的可见条件，`aux` 24 维按当前训练接口组织 |
| 发布标识 | `recogdrive-driver-0.151.0` | `c4-direct-driver-0.151.0`，复用同一 gRPC 包 |

航点为后轴 rig 局部坐标中的 `[8,3]`，列为向前 `x` 米、向左 `y` 米、平面航向 `yaw` 弧度，时间为当前相机锚点后 0.5 至 4.0 秒。原 gRPC driver 通过锚点位姿转换到仿真 local frame，并补当前原点，因而线上返回 9 个时间点。状态历史仅取相机时刻及之前，速度和加速度要求与相机严格同一时刻。双臂均只收离散导航命令。原始路线、导航文字及上一条预测从模型输入去除。运行时关闭未来 GT 和向量化观测发送，服务也拒绝这两个 RPC。渲染器、预热和官方评分器仍可使用其协议内资源。[坐标、模型及 gRPC 适配代码](../src/alpasim_adapter.py)

当前 `policy.py` 宽度在 `reshape(1,64,384)` 处固定。`--feature-width 1536` 需要同步指定任务 `src/` 下导出的 `--policy-module <模块>`，其 `DrivingPolicy.feature_width` 须为 `1536`，公开接口仍为 `from_features(z, mask, aux)`，且配套 checkpoint 需采用该模块格式。启动前检查并记录模块宽度。1536 的独立 AlpaSim 模型前向仍待验收。[当前部署接口](../src/policy.py) · [未投影特征入口](../src/raw_vlm.py)

## CPU 验证和 DLC 门

- CPU gRPC 冒烟使用真实 vendor 服务、公开原生 IL 侧的测试替身和直接轨迹头的 CPU 前向测试固件。每臂两次调用，首帧状态哈希相同，推理种子依次为 `20261122`、`20261123`，旋转坐标核对最大误差 `2.12e-6 m`。GT 与向量化观测返回 `PERMISSION_DENIED`。[RPC 验收](../records/alpasim-cpu-rpc-final/acceptance.json)
- 历史真实输入重放取 eval875 的一个成功原生 IL 运行，读到第一次 policy 请求即停止。两臂喂入该请求对应的真实 RGB、离散指令来源以及 23 次里程计观测中的 26 个位姿与动力学状态，首帧哈希相同，均返回一条锚点加八个未来位姿的轨迹。该重放使用前述 CPU 模型测试固件，原历史动作与分数没有读入。[真实输入重放验收](../records/alpasim-historical-ingress/acceptance.json)
- DSW 上静态检查通过的 SDK22 环境为系统 CUDA SDK 13、模型 Torch 2.11.0/CUDA 13.0、torchvision 0.26.0 和 SDK22 GSplat。真实 DLC 运行先检查所在节点 ABI。SDK20 使用 Qwen-Drive 已有 SDK20 渲染构建和当地 CUDA SDK 12。在 PPU 上首先确认两臂公开权重和特征真实加载、同一初始观测与种子、控制器消费轨迹、ASL 和官方指标文件。[CPU 运行时检查](../records/alpasim-runtime-abi.json)

以下命令从 `1202-vla-action-head` 执行。`checkpoint` 指向已经冻结且位于本任务内的直接轨迹 checkpoint。每次运行使用新的输出目录。`CUDA_VISIBLE_DEVICES` 由 DLC 任务分配，与 `--ranks` 一致。

```bash
checkpoint=/mnt/workspace/ICML-2027-candidate4/1202-vla-action-head/weights/FROZEN_DIRECT.pt
src/alpasim_run.sh --output runtime/alpasim-dlc-gate \
  --checkpoint "$checkpoint" --profile sdk22 --ranks 1 \
  --smoke-limit 1 --smoke-steps 45 --port-base 23800

common=/mnt/workspace/Alpamayo/public/envs/alpasim-common
export LD_LIBRARY_PATH="$common/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$common/bin/python" -B src/alpasim_audit.py --smoke \
  --batches runtime/alpasim-dlc-gate --output records/alpasim-dlc-gate-acceptance
```

正式分片按 `clip_id` 固定排序，取第 `shard` 个等间隔子序列。可直接用 `--shards 1 --shard 0 --ranks 16` 在单个 16 卡节点运行。若用 8 个分片，下面命令由 8 个独立 DLC 任务分别执行，`ALPASIM_SHARD` 取 0–7。共用一台节点的任务须使用不同的端口区间。含 `--smoke-limit` 的输出不能给正式验收使用。

```bash
src/alpasim_run.sh --output "runtime/alpasim-875-shard$ALPASIM_SHARD" \
  --checkpoint "$checkpoint" --profile sdk22 --seed 20261122 \
  --shards 8 --shard "$ALPASIM_SHARD" --ranks 16 \
  --port-base "$((23800 + ALPASIM_SHARD * 256))"

"$common/bin/python" -B src/alpasim_audit.py \
  --batches runtime/alpasim-875-shard[0-7] --output records/alpasim-875-acceptance
```

运行会保留每卡每臂的日志、ASL、逐帧 Evaluator parquet 和带种子的回执。正式验收只接收完整的 875 个配对场景和同一冻结绑定。两个指标沿用历史原生 IL 的官方 Evaluator 和汇总脚本。Scene Score 为逐场景均值，范围 `[0,1]`。At-fault Incident Distance 以官方统计的行驶公里数除以发生责任碰撞或驶离道路的 rollout 数。事故计数为零时，官方 JSON 将非有限指标输出为 `null`。相对 GT 路径 4 米处的历史聚合截断及 Scene Score 的 0.8 进度饱和阈值保持原配置。[验收代码](../src/alpasim_audit.py) · [NVIDIA AlpaSim](https://github.com/NVlabs/alpasim)

用两条合成 Evaluator parquet 回归验算。一个场景走完 14 米、进度达到 0.8 且无事故，另一个走完 10 米并发生一次责任碰撞。官方聚合给出 Scene Score `0.5`、事故间距 `0.024 km`。只输入无事故场景时分别给出 `1.0` 与 `null`。[官方 Evaluator CPU 验算](../records/alpasim-evaluator-cpu.json)

## 875 场成本

既有原生 IL 主种子的 875 条成功回执包含从 Runtime 请求到 ASL 与指标落盘的用时，均值 111.10 秒，P50 110.40 秒，P90 116.75 秒，最大 141.77 秒。原生 IL 单臂约 27.00 PPU 卡时。直接轨迹臂的渲染、模型及仿真联合用时需由 DLC 测出。下表用直接臂相对原生 IL 的场均用时比例计算，未计排队、服务启动、尾部、重试及最终聚合。历史 875 个 ASL 文件合计 69.61 GB，可作为单臂日志存储参考。[时间回执与来源](../records/alpasim-asset-audit.json)

| 直接臂用时 / 原生 IL | 总 PPU 卡时 | 16 卡理想用时 | 32 卡理想用时 |
| --- | ---: | ---: | ---: |
| 0.75× | 47.25 | 2.95 小时 | 1.48 小时 |
| 1.00× | 54.00 | 3.38 小时 | 1.69 小时 |
| 1.25× | 60.76 | 3.80 小时 | 1.90 小时 |
