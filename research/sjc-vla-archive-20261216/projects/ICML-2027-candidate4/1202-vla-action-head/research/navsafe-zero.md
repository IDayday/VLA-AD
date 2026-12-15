# NavSafe-∞ 独立零泛化验收准备

**目前优先在现有 PPU 上复现团队已经跑通的 NavSafe-∞ 闭环。** 委托人在2026-12-02 16:09 UTC确认使用现有PPU，并指出zhangt师兄的运行记录。其最终报告有280个场景、4策略、1,120个组合，1,119个有效计分，原生IL的280场均分47.683。团队配置保留Driving Score实现，采用实验性PPU场景渲染、对象编辑与交通控制适配，S0单种子。第一冻结主头与原生IL都需在本任务亲自执行这套条件。已有记录与当前的零样本评测分别留痕。原作者NRE 26.04协议的输入、资产和技术准备保留在下文。[师兄的最终报告](/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/dlc_deployment/final_results.md) · [团队PPU实现口径](/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/EXPERIMENTAL_PPU_BEHAVIOR.md)

## 版本、数据和正式判据

| 项目 | 已核对口径 |
| --- | --- |
| 当前作者版本 | `v0.2.0`，源提交 `64f2a772c9b73bb3be3c7220b5bfadb3f8f3af9b`，数据 `c13752hz/NavSafe@6d9abd26e1d2e35e363d8d0d539984908e000d1a`。每个场景一个约 20 秒的 COLMAP 精修 NuRec USDZ，200–201 个 Arrow 时间步。 |
| 文件覆盖 | `/mnt/data/NavSafe` 全部 6,687 文件、425,496,310,014 字节与发布清单逐项一致。每个 USDZ 的发布 manifest 与 `.sha256` 旁表一致，未逐字节重哈希 425 GB。其覆盖包含 `full_test`、`asset` 和 `gait_bank`。 |
| 场景与执行次数 | 28 个事件类型各 10 场景。用原作者自动 recipe 解析得到 62 编辑、218 原场景，4 个 manifest 标志与 recipe 冲突，按作者解析器采用 recipe。每臂种子 `0, 1, 1024` 均覆盖 280 场景，双臂共 1,680 次闭环。 |
| 旧版及其他任务 | 论文 v2 附录 C 记的是 `v1-4x5s` 四段重建，当代发布页 v0.2.0 已切换重建。这里是从 nuPlan 日志重建、改写事件的 NavSafe-∞。NAVSIM v1/v2、AlpaSim 以及常规 nuPlan 测试有各自的数据与计分。 |
| 主指标 | 使用锁定版本原作者评测器直接写入的 `navsafe_metrics.json → metrics.driving_score`。0–100，事件或路线进度乘违规罚因子，罚因子覆盖碰撞等项目。一般进度为沿日志路线的单调进度，原论文还列出红灯等事件的特殊定义。`metrics.json` 中同名量属于 EPDMS。当前 `score_run` 的 `route_timeout` 是终止/SR 通道，论文列为 `scenario_timeouts` 进入 DS 公式。以锁定原生版实际输出为准，禁止补一份手算公式替换。 |
| 我方达标判据 | 每种子全 280 场景均值得到三种子平均。只有两臂完整 840 次可计分且同协议配对时才判 `direct DS > 50` 且 `direct DS − 本次原生 IL DS ≥ 3`。基础设施失败和缺失明确记账；未补齐时不出通过结果。公开 leaderboard 或历史 PPU 结果均不代替我方 IL。 |

作者版本、发布数据与论文出处见 [NavSafe-∞ 发布页](https://navsafe-vail.github.io/)、[当前源的 v0.2.0 README](https://github.com/VAIL-UCLA/NavSafe-infty/blob/64f2a772c9b73bb3be3c7220b5bfadb3f8f3af9b/README.md)、[作者评测说明](https://github.com/VAIL-UCLA/NavSafe-infty/blob/64f2a772c9b73bb3be3c7220b5bfadb3f8f3af9b/docs/navsafe_eval.md)、[论文附录 C/D/H](https://arxiv.org/html/2609.26618v2#A3)。本地证据见 [发行文件与场景回执](../records/navsafe-assets-v020.json)。

## 双臂及技术验收

- 原生 IL 调用同提交 `recogdrive_server.py` 的 `ReCogDriveServer`、发布的 2B 视觉模型与 IL diffusion checkpoint。沿用原生 5 步采样及单轨迹输出。新 stdin 包装只隔离依赖并把冻结种子实际传入采样进程，作者环境进程的 `--eval-seed` 本身不会跨 Python 子进程。
- Direct 使用该项目冻结的 `continuous_policy.DrivingPolicy`，raw `64×1536`，或显式确认的历史 `policy.DrivingPolicy` `64×384`。一次输出 `[8,3]`，0.5 秒间隔，前向米、左向米、相对 yaw 弧度。继承作者 `parse_output` 作左右列映射 `[left, forward]`，对应作者 LQR。两臂均不读取方案菜单或增加挑选。
- 两臂共用同一个原生 `ReCogDriveAdapter.prepare_input`。只暴露作者裁剪和彩色通道变换后的 `CAM_F0` RGB、4 个因果相对位姿、命令 one-hot 和本车速度/加速度。模拟器用地图、场景轨迹和编辑器设置环境，包装器不给模型这些对象。世界坐标锚点只典型用于核验。已有上游历史填充语义保留。初次有效观测的图像及状态按字节验证相同，之后各自动态闭环。
- 同场同种子顺序执行，同一 NRE 服务恢复 actor edits 后再跑下一臂。采用发布脚本的 10 Hz 仿真、2 Hz 规划、全尺寸 recon 相机、最多 1200 帧、120 秒、8 帧热身、LQR、碰撞终止、`e_plus`、自动 recipe，关闭可视化。recipe 可以覆盖热身值，双方一致。发布评测器用 `--eval-frames` 时轨迹可能以帧数上限结束，仍交同一作者计分逻辑。
- CPU 输入测试用 1920×1120 合成图、四个运动历史和特权字段哨兵，实际得到 1920×1080 RGB。两臂 SHA 相同，直接头条件向量最大差为 0，8 点坐标和航向逐值一致。DSW 单卡加载现有普通 TRAIN 技术 checkpoint，direct worker 对同一输入产生有限 `[8,3]`，启动加推理 16.6 秒。当前 DSW host Python 缺 `diffusers`，已有 AlpaSim IL Python 中 `diffusers 0.38.0` 与 `peft 0.12.0` 冲突，未改公共环境。 [CPU 回执](../records/navsafe-cpu-fixture.json) · [DSW 策略子进程回执](../records/navsafe-dsw-policy-workers.json)。
- DSW 无 NVIDIA 设备、NRE 镜像或可连接的官方 renderer，且默认评价 Python 缺 `py123d` 和 `shapely`。v0.2.0 官方路径已从早期 Isaac 工作流迁出到 Python evaluator 加 NRE gRPC，这里真正卡在 NRE 渲染及评价依赖。师兄另有明确标注 `ppu_experimental` 的 gsplat/TorchScript 后端，使用专门的 Harmonizer 算子替换、独立的角色重建与编辑实现，当前共享 Python 3.10 staging 未在 DSW 完整展开且硬编码历史工作区路径失效。它不能证明与原作者 v0.2.0 的像素或 Driving Score 等价。权重 `harmonizer_nontemporal.pt` 已在共享资产中，1,448,843,112 字节。 [DSW 环境回执](../records/navsafe-dsw-doctor.json) · [NRE 26.04 gRPC](https://docs.nvidia.com/nurec/archives/26.04/api/grpc_api_guide.html)。

## 正式设置与命令

在具备 NVIDIA 设备的节点准备三种运行环境。评价 Python 用发布源的 Python 3.12、Torch 2.10、py123d 0.5.1 等锁定环境。IL worker 使用作者 `deploy/envs/vla/requirements.lock.txt`（Transformers 4.57.6）；direct worker 使用本工程权重和 raw frontend 已验收的依赖组合，要求对应的 NVIDIA Torch。独立 NRE 26.04 服务用 `--enable-editing-actors --renderer default --cache-size 4 --enable-harmonizer --harmonizer-cache <cache> --artifact-glob '/mnt/data/NavSafe/full_test/*/*.usdz'`，镜像数据及资产使用与 evaluator 一致的绝对路径挂载。各 lane 独占 renderer endpoint，renderer 复用，两个模型顺序执行。记录真实镜像 digest、启动参数、监听端口、官方日志，才开始短门。环境初始化可遵循 [作者安装与现有 renderer 说明](https://github.com/VAIL-UCLA/NavSafe-infty/blob/64f2a772c9b73bb3be3c7220b5bfadb3f8f3af9b/docs/navsafe_eval.md)。

```bash
cd /mnt/workspace/ICML-2027-candidate4/1202-vla-action-head
export PYTHONDONTWRITEBYTECODE=1
# If the clean source directory needs to be staged on a fresh shared filesystem:
mkdir -p runtime/navsafe_v020
git -C /mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/NavSafe-infty \
  archive 64f2a772c9b73bb3be3c7220b5bfadb3f8f3af9b | tar -x -C runtime/navsafe_v020
python -B src/navsafe_zero.py assets --output records/navsafe-assets-v020.json

python -B src/navsafe_zero.py renderer-receipt \
  --assets records/navsafe-assets-v020.json --image-digest "$NRE_DIGEST" \
  --renderer-host "$NRE_HOST" --renderer-port "$NRE_PORT" \
  --startup-log runtime/navsafe-lane/renderer-startup.log \
  --output runtime/navsafe-lane/renderer.json

python -B src/navsafe_zero.py freeze --assets records/navsafe-assets-v020.json \
  --checkpoint "$KNOWN_TRAIN_SMOKE_WEIGHTS" --label technical --purpose technical \
  --output runtime/navsafe-lane/technical-freeze.json

python -B src/navsafe_zero.py run --smoke \
  --freeze runtime/navsafe-lane/technical-freeze.json \
  --eval-python "$NAVSAFE_EVAL_PYTHON" --il-python "$NAVSAFE_IL_PYTHON" --actor-python "$DIRECT_PYTHON" \
  --renderer-host "$NRE_HOST" --renderer-port "$NRE_PORT" \
  --renderer-receipt runtime/navsafe-lane/renderer.json --output runtime/navsafe-technical

python -B src/navsafe_zero.py freeze --assets records/navsafe-assets-v020.json \
  --checkpoint "$FROZEN_DIRECT_WEIGHTS" --label "$FROZEN_LABEL" \
  --output runtime/navsafe-lane/formal-freeze.json

python -B src/navsafe_zero.py run --freeze runtime/navsafe-lane/formal-freeze.json \
  --eval-python "$NAVSAFE_EVAL_PYTHON" --il-python "$NAVSAFE_IL_PYTHON" --actor-python "$DIRECT_PYTHON" \
  --renderer-host "$NRE_HOST" --renderer-port "$NRE_PORT" \
  --renderer-receipt runtime/navsafe-lane/renderer.json --output runtime/navsafe-formal \
  --lane "$SHARD_ID" --lanes "$SHARD_COUNT"

python -B src/navsafe_zero.py aggregate --freeze runtime/navsafe-lane/formal-freeze.json \
  --output-dir runtime/navsafe-formal --report records/navsafe-formal-report.json
```

短门固定按 token 字典序取第一个原场景 `00185dab0ba153b9`、第一个编辑场景 `0057ce5b81c35a81`，种子 0，各 24 评分窗口步，并显式 `--no-navsafe-metrics`。只验首帧输入、接受的 8 点轨迹和引擎正常结束。正式 lane 随机数和配对清单由发布覆盖全展开，不用技术门或目标分挑头。中断目录可显式加 `--resume-incomplete` 移到保留路径后重跑，已验收 pair 会跳过。模型与源文件在冻结回执记录 SHA。正式运行前应保留软件版本、NRE 镜像及启动参数，与冻结一次绑定。本轮未发起 DLC 任务。

## 成本

双臂 1680 次闭环，最多 1,680×1200 = 2,016,000 个评测步及约 403,200 次重规划，另有热身。作者旧版 Appendix H 在两张 RTX 3090 的 renderer/evaluator worker 测到 DrivoR 单集 114.0 秒中位、203.3 秒 P90、271.7 秒最大，renderer 约 50 秒一次启动。用 114–203.3 秒代入，得到约 **53.2–94.9 lane 小时**或 **106.4–189.7 GPU 小时**。若 16 张兼容 NVIDIA 卡配为 8 对并且负载平衡，则约 **6.7–11.9 小时**，另加缓存、启动、波尾和重试。这个估算借用旧版不同策略且最长 60 秒的曲线，本次 120 秒预算下不能当上界。用两场双臂真实短门先验证服务和输入，接着用较完整的纯工程时长抽样测各臂单集耗时、峰值显存、缓存重拉、尾部超时后更新预算。 [作者 Table 8](https://arxiv.org/html/2609.26618v2#A8)。
