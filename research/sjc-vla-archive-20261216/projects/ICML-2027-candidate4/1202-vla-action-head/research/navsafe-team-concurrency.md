# NavSafe S0 单卡两路服务工程验收

工程重复固定两个已登记原场景，未编辑 `0027991369e05ab2` 与编辑 `0057ce5b81c35a81`。每条 lane 在同一张 DSW PPU 按原固定顺序执行原生 IL、冻结主头、同预算对照，继承原仿真、相机、控制和 seed 0。并行侧各使用四个独立 CPU，串行侧使用该实例可用的全部八个 CPU。各路用私有缓存、原启动器独立的挂载命名空间和独立子进程标准输入输出。两个阶段复用各自 lane 的缓存，都从新的命名空间开始。工程重复只进入独立工程目录。 [原 PPU 协议](navsafe-team-ppu.md) · [工程比对入口](../src/navsafe_team_concurrency_engineering.py)

## 判定和取证

沿用冻结的逐回合验收。对每臂和每场，将工程并行回合分别与工程串行单卡和原正式单通道回执核对。比较每步场景、帧、S0、像素、历史、当前状态和原始 8×3 float32 轨迹。另比对全部物理执行记录、车辆状态与轨迹数组、首帧 PNG、对象轨迹与可见性、原生分项、计分资格及终局。记录原始成品 SHA，JSON 比对仅归一化本回合输出路径和非物理运行元数据。工程计时以各回合父进程实际起止为准，两阶段各覆盖全部六回合。每两秒采样物理设备 HBM、利用率与主机可用内存。

两个锚点的正式单通道基准已通过来源与原回执 SHA 核验。正式入场门需同时达到单机至少 1.15 倍的整批吞吐和全部逐值一致，不能按单臂耗时代替整批结论。工程对照保留历史串行 DSW 的来源身份，早期缺少实际 8×3 数值的两条未编辑回合只作辅助。 [DSW 工程目录](../runtime/navsafe_senior_ppu/runs/engineering-concurrency-dsw-v1/) · [32 路路由 CPU 检查](../runtime/navsafe_senior_ppu/runs/engineering-concurrency-cpu-gate-v1/complete.json)

串行六回合用时 1,301.656 秒，双路用时 830.822 秒，实测端到端吞吐为 **1.567 倍**。两路同时工作的时间是 697.712 秒。六个对照回合在 DSW 并行、DSW 串行和原 DLC 单路之间逐步完全一致，12 个新回合的私有缓存身份全部正确。采样 HBM 峰值由 12,850 MiB 升至 24,963 MiB，设备容量 97,920 MiB。双路期间同一张卡上观察到四个服务进程，主机可用内存最低 35,646,728 KiB。该硬件门只覆盖两场固定工程锚点。 [DSW 完整回执](../runtime/navsafe_senior_ppu/runs/engineering-concurrency-dsw-v1/complete.json)

| 锚点 | 模型 | 串行耗时（秒） | 双路时该回合耗时（秒） |
|---|---|---:|---:|
| 未编辑 | 原生 IL | 288.352 | 335.561 |
| 未编辑 | 主头 | 156.751 | 180.089 |
| 未编辑 | 对照 | 161.453 | 182.098 |
| 编辑 | 原生 IL | 260.644 | 367.221 |
| 编辑 | 主头 | 218.913 | 231.448 |
| 编辑 | 对照 | 215.512 | 232.117 |

## 两路 DLC 入场门设计

新入口保留原 `trial_group`、认领锁、重试与计分验收逻辑。原冻结回执的 slot 仍是 0–15 的物理卡序位，以便原聚合器直接重核。工程 sidecar 另保存 `card + 16 × lane`，双路以此选择独立缓存和 CPU 集。整台节点有 32 个并行 lane。先核实 16 个设备 UUID 与登记机型、空闲和 HBM，CPU 额度至少覆盖分配的不同 CPU 亲和集。总主机可用内存的要求以单卡双路实测降幅外推并留 25% 加 32 GiB 的余量，至少 192 GiB。另在整机真实运行中核实至少 24 GiB 主机剩余余量及各卡最多 85% HBM，并保留原始样本。 [分片包装](../src/navsafe_team_concurrency.py)

16 卡两路技术门把原正式门的 16 个场景各复测两次，每条 lane 的场景不同，第二路将场景跨八个卡序位旋转。所有 32 组三臂有原单通道参照，技术结果位于独立工程根。原单通道门同节点最早启动至最后进程完成为 1,592.046 秒，以此作为吞吐基准。双路门通过整批比对、资源与 1.15 倍吞吐后，才允许在正式未完成分片启用。既有正式场景、分片和回执按原规则复验后直接复用。两路的 96 个技术回合全部在独立工程根。使用原任务申请的 16 张 PPU、128 vCPU 和 512 GiB 内存，并在技术计时期间关闭空闲填充。 [原资源登记](../records/tasks/c4-1202-navsafe-s0-part0.json)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/usr/local/bin/python

# 仅在单卡 DSW 门的 complete.json 达到全部资格后提交到原 16 卡门节点。
"$PY" -B src/node.py run "$PY" -B src/navsafe_team_concurrency.py gate --cpus-per-lane 4

# 仅在独立 16 卡门通过后，对未完成的分片使用同一并发设置。
"$PY" -B src/node.py run "$PY" -B src/navsafe_team_concurrency.py shard --shard 0 --cpus-per-lane 4

# 最终仍沿用冻结聚合器。
"$PY" -B src/navsafe_team_final.py aggregate
```
