# AlpaGym 异步闭环 GRPO

使用团队 AlpaSim 0.197.0-ppu22。每台节点在本机仿真、驾驶、评分和读取回放。训练进程跨节点汇总梯度，更新后的权重由各节点发布给本机驾驶进程。每个场景起点从同一版策略用不同种子各开两趟。

## 环境与输入

- 平台使用 Linux x86_64、PPU SDK 2.2 和对应的 PPU PyTorch 2.11。通过本目录的 `run` 启动，入口加载团队固定的 Python 环境。模型读取 `/mnt/LLM_weight/nvidia/Alpamayo2-Edge` 或 `/mnt/LLM_weight/nvidia/Alpamayo-1.5-10B`。
- `--scenario-file` 接受 JSON 数组。每项可以是场景 ID 字符串，也可以是包含 `clip` 和可选 `policy_start_us` 的对象。`policy_start_us` 以原录制开始后的微秒计。省略时沿用团队场景设置。NuRec 场景资产默认从团队数据盘读取，可用 `ALPASIM_SCENE_DIR` 覆盖。
- 在调用者目录准备场景清单和作业输出。每个作业使用新的本地 `ALPASIM_WORK_DIR`。跨机运行时另建各节点可写且同址的 `--cluster-dir`，供协调使用。回放、缓存、评分和训练结果写到各节点的调用者目录。

### 回合长度

`--steps` 是**每趟仿真步数**，包括模型接管前跟随录制轨迹的部分。异步入口接受 24～199 步，默认 25 步。2 Edge 的 NuRec 配置每步 0.1 秒，先跟随录制轨迹 2.2 秒，随后由模型决策。因此默认一趟约有 3 次有效驾驶决策，两趟一组约有 6 次。设置 `--steps 100` 且场景剩余时间充足时，每趟约有 78 次有效决策。场景较短时，仿真器会按剩余录制时长截短。选择较长回合时应给回放缓存和节点本地盘预留空间。

## 节点与卡的分工

| 模型与更新范围 | 共卡 `--topology shared` | 分卡 `--topology split` |
| --- | --- | --- |
| 2 Edge 整个动作专家，`--scope expert` | 11 采样＋5 训练 | 4 渲染＋8 驾驶＋4 训练 |
| 2 Edge 整个 VLM，`--scope vlm` | 8 采样＋8 训练 | 4 渲染＋6 驾驶＋6 训练 |
| 1.5-10B 整个 VLM，`--model 1.5 --scope vlm` | 12 采样＋4 训练 | 可显式配卡 |

上表是每台 16 张 PPU 的启动配置。共卡让采样卡同时渲染和驾驶，分卡给渲染和驾驶各自的设备。`--driver-cards`、`--trainer-cards`、`--renderer-cards` 可以传张数或逗号分隔的设备 ID。单个 ID 写成 `15,`。跨机各节点采用相同角色数量。

`--groups-per-card` 控制一张驾驶卡并发的双趟组数。`--mini-batch` 是每张训练卡每次更新收集的驾驶决策数。`--expert-forward-batch` 控制动作专家训练时一次前向处理多少条决策。`--publish-every` 控制多少次优化更新后发布一版权重。`--max-lag` 限制回放的策略版本差，`--max-inflight` 限制每台未消费的组数。

## 启动

统一 DLC 作业中，每台执行同一条命令。入口读取 `WORLD_SIZE`、`RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。先将 `local_run`、`cluster`、`scenes` 设为调用者自己的路径。DLC 上将 `NCCL_SOCKET_IFNAME` 设为实际承载节点互联的接口，以下用 `net0`。

```bash
share=/mnt/data/alpasim/0.197.0-ppu22
export ALPASIM_WORK_DIR="$local_run"
mkdir -p "$ALPASIM_WORK_DIR"
export NCCL_SOCKET_IFNAME=net0 NCCL_IB_DISABLE=1
"$share/alpagym/async-grpo/run" --model edge --scope expert --topology shared \
    --scenario-file "$scenes" --cluster-dir "$cluster" \
    --output "$local_run/job" --evidence "$local_run/evidence"
```

- **独立 DLC 作业**在上述命令附加 `--nodes`、`--node-rank`、`--master-addr`、`--master-port` 和 `--members`。`--members` 按 rank 顺序列出实际 Pod 名，用逗号分隔。各台使用同一个主节点地址、端口、清单和协调目录。
- **单台 16 PPU**附加 `--nodes 1 --node-rank 0 --local-smoke --master-addr 127.0.0.1`，`cluster` 可以设为本机的独立目录。共卡可从 `--topology shared --driver-cards 8 --trainer-cards 8 --renderer-cards 0 --groups-per-card 4` 起步。分卡可从 `--topology split --renderer-cards 2 --driver-cards 8 --trainer-cards 6 --groups-per-card 4` 起步。
- **同步 GRPO**通过[多节点同步入口](/mnt/data/alpasim/0.197.0-ppu22/alpagym/multinode/README.md)运行。也可用本目录 `run-sync` 沿用同步入口参数，开启这里的采样与回放优化。同步模式等待当前批完成更新和权重发布，再开始下一批。

当前有三个独立 DLC 任务的实跑覆盖。统一 DLC 入口支持读取平台分配参数。四节点入口可配置，四节点实跑仍待验证。`--passes` 控制清单遍数，`--phase-timeout-seconds` 控制作业内部阶段时限。`--save-final` 保存最后一版可训练模块及各训练进程的优化器状态。每次启动从团队原始权重加载。

## 渲染器与可选优化

- **NuRec**是默认渲染器。双趟共享场景渲染服务，命中完全相同的画面请求时复用结果。两趟始终独立维护车辆状态和回放。
- **L3**使用 `--renderer-backend l3`，并给 `--l3-manifest` 指定团队的 `alpagym/multinode/l3-runtime/scenes.json` 或调用方的渲染资产索引。`--scenario-file` 从该索引中选择场景。2 Edge 使用六路相机。[L3 场景配置](/mnt/data/alpasim/0.197.0-ppu22/alpagym/multinode/README.md#l3-与-nurec)
- **固定起点**可设置 `--warmup-groups` 排除首次预热。`--shared-rollout-queue --rollout-prefetch` 开启节点内派发和预取。NuRec 的 `--rollout-clip-affinity` 将派发约束在场景缓存范围内，`--rollout-prefer-home` 让采样位置先处理自己的组，再接已预热的组。
- **2 Edge 动作专家**可设置 `ALPAGYM_OVERLAP_REPLAY_WRITE=1` 让驾驶和回放写盘重叠，配合 `ALPAGYM_PREFIX_CACHE_ENTRIES=2` 复用输入完全一致的冻结 VLM 首步前置状态。`--mmap-replay --pack-expert-replay --pin-expert-replay` 减少回放读取、组装和搬运开销。另一种驾驶方式是 `--rollout-batch-size` 动态合批，使用它时关闭上述独立 Driver 写盘环境开关。
- **单节点驾驶优化**可在独立 Driver 路径上使用 `--driver-decode-graph --driver-decode-compile --driver-decode-cached-prefix`。最后一个选项同时要求开启首步前置缓存。NuRec 可用 `--force-gt-frame-cache` 复用跟随录制轨迹阶段的画面，模型接管后按实时位置渲染。这些选项的多机性能待验证。
- **回放管理**可加 `--discard-consumed-replay --replay-cleanup-workers 4`，在相应决策成功参与更新后回收本地回放。需要同时采样和 CPU 评分时，可用 `--reuse-sampling-while-scoring`。

参数全集通过 `run --help` 查看。`run-sync --help` 也需要可写的 `ALPASIM_WORK_DIR`，用于在调用者目录组装同步入口。
