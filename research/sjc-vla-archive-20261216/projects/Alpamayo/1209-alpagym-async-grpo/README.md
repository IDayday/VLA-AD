# AlpaGym 异步 GRPO

异步入口在 `src/run`。每台机器在本地采样、评分、读回放和发布权重，训练进程跨节点同步梯度。每个场景起点开两趟，组内使用相同的策略版本。使用团队版 AlpaSim 0.197.0-ppu22 及其固定运行时依赖。[团队发布](/mnt/data/alpasim/0.197.0-ppu22/alpagym/async-grpo/README.md) · [性能与验收报告](../doc/work-output/1209-alpagym-async-grpo/report.html) · [发布验收归档](evidence/team-publication/INDEX.json)

## 配置卡数

| 2 Edge 更新范围 | `--topology shared` 每节点 | `--topology split` 每节点 | 每训练卡 mini-batch |
| --- | --- | --- | --- |
| 整个动作专家 | 11 采样＋5 训练 | 4 渲染＋8 驾驶＋4 训练 | 8 |
| 整个 VLM | 8 采样＋8 训练 | 4 渲染＋6 驾驶＋6 训练 | 8 |

以上是 192 起点实测后保留的启动默认值。固定起点短闭环可按下节选择各拓扑的实测配方。可用 `--driver-cards`、`--trainer-cards` 和 `--renderer-cards` 覆盖。参数也接收用逗号分隔的具体卡号，单个卡号加尾逗号，例如 `--trainer-cards 15,`。一份多机任务每台采用相同配比，全部角色用卡互不重叠。节点已有 `CUDA_VISIBLE_DEVICES` 时，显式卡号沿用其设备列表。

`--groups-per-card` 设定每张驾驶卡同时开几个双趟组，正式三、四节点入口支持 2、3、4。`--mini-batch` 是每个训练副本一次提交的本地有效驾驶决策数。`--publish-every` 设定每隔几个已提交优化器步给驾驶进程加载新版。`--max-lag` 控制训练端接受的版本差，`--max-inflight` 控制每台可积压的未消费组数。NuRec 共用渲染进程和画面缓存，L3 通过 `--renderer-backend l3 --l3-manifest` 选择场景资产。

## 启动方式

统一 DLC 作业在各台下发同一参数，`src/run` 读取 `WORLD_SIZE`、`RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。每台给 `ALPASIM_WORK_DIR` 和 `--output` 分配节点本地目录，`--cluster-dir` 指向同一份可写共享运行目录。独立 DLC 另显式传 `--nodes`、`--node-rank`、`--master-addr`、`--master-port` 及按 rank 排列的 `--members`。公共队列上的三节点试跑用 `submit_trial.py`。

例如在三个节点分别执行以下命令。`shared_run` 指向所有节点都能访问的本次新目录，`scenes` 是本次训练清单，`local_run` 在各节点的本地盘上。在当前 DLC 节点上以 `net0` 承载 PPU 集合通信。

```bash
export ALPASIM_WORK_DIR="$local_run"
export NCCL_SOCKET_IFNAME=net0 NCCL_IB_DISABLE=1
"$entry" --model edge --scope expert --topology shared \
    --scenario-file "$scenes" --cluster-dir "$shared_run" \
    --output "$local_run/job" --evidence "$local_run/evidence"
```

`entry` 指向异步 `run`。改为 `--topology split` 即选择渲染、驾驶、训练分卡，也可显式传三类卡数。正式训练可加 `--save-final`，在节点本地输出最后一版待训练模块和各 rank 的优化器状态。

用公共队列指定三个独立 DLC 作业时，示例如下。

```bash
python3 -B submit_trial.py edge-expert-sample -- \
    --scenario-file "$PWD/scenes-192.json" --warmup-groups 192 --passes 3 \
    --driver-cards 11 --trainer-cards 5 --renderer-cards 0 \
    --groups-per-card 3 --mini-batch 8 --expert-forward-batch 2 --publish-every 2
```

提交脚本按授权节点的实际 Pod 名定向，并接受 `--timeout-seconds` 设置单节点分片时限。三份任务都写入公共队列后才打开领取条件。日志和验收聚合留在 `evidence/`。用 `python3 -B verify_run.py 运行名` 核对实跑覆盖、跨节点权重指纹及四项性能指标。

测稳态吞吐时，先让 `--warmup-groups` 覆盖清单里所有起点，再计同一清单的复跑。示例的 192 个起点每个两趟，第一遍为预热，后两遍共 384 组进入计时。

## 固定起点的采样选项

异步的起点数量由 `--scenario-file` 决定，每个起点固定两趟。每台在重复训练时接回自己负责的起点。想减少切换时，可以先按「节点数 × 每台驾驶卡数 × 每卡组数」选一批。三节点分卡且每台 8 张驾驶卡、每卡 3 组时，对应 72 个起点。预热一遍用 `--warmup-groups 72`，`--passes 3` 随后计两遍。更多起点会分批派发。每个采样位置会在复跑中切换其负责的起点。

- `--rollout-batch-size` 设置每个 Driver 一次前向最多处理几趟的请求。默认为 `0`，使用原来的独立 Driver。真实合批适用于 2 Edge 动作专家实验。
- `--rollout-driver-replicas` 设置每张驾驶卡上的常驻 Driver 数。开启合批后可调整，每个 Driver 分到完整的双趟组。`--groups-per-card` 控制整张卡的组数。
- `--shared-rollout-queue --rollout-prefetch` 允许本节点空闲采样位置接下一组，并提前组装仿真请求和预取 NuRec 场景。用 `--warmup-groups` 排除首次预热，计时阶段只向跑过该起点的位置派活。对于 96 组固定清单，当前实验用 `--passes 4 --warmup-groups 192`，预热两遍后计两遍。
- `--rollout-clip-affinity` 给 NuRec 共享派发加两场景缓存约束。每个采样位置的固定派发场景也需能放进缓存。如果清单更大，可以增加并发位置，或用固定派发执行完整清单。
- `ALPAGYM_OVERLAP_REPLAY_WRITE=1` 让独立 Driver 的驾驶与节点本地回放写入重叠。可再设 `ALPAGYM_PREFIX_CACHE_ENTRIES=2`，让冻结 VLM 在每趟首个驾驶请求的完整模型输入一致时共用前置状态。正式配置仍然为每趟生成独立的动作、随机种子和回放。

同步训练通过 `src/run-sync` 使用同样的采样选项，预热配置用 `--rollout-warmup-passes`。同步的下一批驾驶等当前批更新并发布权重之后再开始。

三种拓扑的固定起点实测配方和两档清单大小见[采样优化验收](../doc/work-output/1209-alpagym-async-grpo/report.html#rollout)。原始同步基线继续从团队 `multinode/run` 启动。

## 持续复跑的动作专家配方

原始 2 Edge、NuRec 六相机和三台 16 PPU 环境下，96 起点完整预热后再复跑五遍。每台 9 张采样卡和 7 张训练卡的共卡方案实测 18,290 有效组合/小时。每个起点两趟，480 组全部用于更新。下面的参数可与前文的统一任务或独立 DLC 启动参数合用。

```bash
export ALPAGYM_OVERLAP_REPLAY_WRITE=1 ALPAGYM_PREFIX_CACHE_ENTRIES=2
"$entry" --model edge --scope expert --topology shared \
    --driver-cards 9 --trainer-cards 7 --renderer-cards 0 --groups-per-card 4 \
    --mini-batch 8 --expert-forward-batch 8 --publish-every 2 \
    --max-inflight 64 --max-lag 24 --rollout-oldest-first \
    --mmap-replay --pack-expert-replay --pin-expert-replay \
    --scenario-file "$scenes" --cluster-dir "$shared_run" \
    --output "$local_run/job" --evidence "$local_run/evidence"
```

复现实测加 `--warmup-groups 96 --passes 6 --steps 25 --seed 20261208`。固定派发时，`--rollout-oldest-first` 优先把空出的在途名额给更早遍次的起点，起点仍由原采样位置负责。`--mmap-replay`、`--pack-expert-replay`、`--pin-expert-replay` 减少训练端读取、组装和搬运回放张量的时间。长跑可在节点本地启用 `--discard-consumed-replay`，于更新提交后回收回放并保留验收记录。

`--profile-trainer` 和 `--profile-driver` 分别记录每张训练卡、每次驾驶的阶段耗时。两条 CPU 线程、首步完整输入缓存和 PPU 图像处理另作单节点实测。继续使用 GPU 吞吐、显存和版本差数据复核换模型、换场景后的配比。[实际结果](../doc/work-output/1209-alpagym-async-grpo/report.html#rollout)

单节点长测用固定 32 个起点，每个起点两趟。共卡支持 8 采样＋8 训练的固定派发，分卡支持 2 渲染＋8 驾驶＋6 训练。两档都可启用 `--driver-decode-graph --driver-decode-compile --driver-decode-cached-prefix` 和 `--force-gt-frame-cache`。图解码复用首步前置状态，录制轨迹阶段的相机画面放在节点本地缓存。驾驶模型接手后按实时位置渲染。

也可以在 NuRec 试用 `--shared-rollout-queue --rollout-prefetch --rollout-clip-affinity --rollout-prefer-home`。每个位置先跑自己的起点，完成后可接手已经在那里预热的起点。有备选位置的配方先预热两遍。`--profile-rollout-rpc` 可核对逐趟的控制、出图和驾驶请求耗时。各档吞吐、显存和版本差见[固定起点实测](../doc/work-output/1209-alpagym-async-grpo/report.html#rollout)。

固定派发按 `--warmup-groups 32 --passes 101 --seed 20261208` 复现 100 遍热态验收。收尾接活用 `--warmup-groups 64 --passes 102 --seed 20261144`，使两档 6,400 趟热态回放的种子一致。日常配方选固定派发，降低显存占用。实跑用[32 起点清单](scenes-batch-32-local.json)。
