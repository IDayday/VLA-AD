# 12 月 7 日 DLC 接入与正式实验接续

> **已按委托人最新指示于北京时间 12 月 6 日 23:10 停用。** 项目的 DSW 换机、接入和后续自动排单均已停止。下文保留此前方案及已产生的证据。[关停回执](../records/dlc-rotation-dec07/closed-by-user.json)。

三个替换作业使用同一经核对的云端作业规格。`dlcxixhcbhkobgqd`、`dlc11yqzgrwk2fdt` 和 `dlcjguzuzzb9f98u` 的镜像、CPU / 内存、16 张 PPU、共享挂载、工作进程入口和最长 4,320 分钟均与已验收的同规格原节点一致。云端 `Running` 只表示云平台开始运行作业。通过共享目录握手、工作进程绑定和 16 张物理卡实算后，研究任务才可领取。

## 运行入口

以下命令都从任务包根目录执行。

```bash
python3 -B src/edge_cluster/expansion_dec07.py tick --job dlcxixhcbhkobgqd
python3 -B src/edge_cluster/expansion_dec07.py tick --job dlc11yqzgrwk2fdt
python3 -B src/edge_cluster/expansion_dec07.py tick --job dlcjguzuzzb9f98u

tmux -S /dev/shm/icml-candidate4-20261207-ops/tmux.sock list-panes -t '=new-intake'
```

`new-intake` 会话通过工作区通用云端监控等待排队变化，并调用上述幂等命令。会话存活期间独立于 Codex 窗口和旧节点释放；北京时间 08:00 不终止接入。根线程管理旧节点，自接入程序不停止任何云端 Job。需要手动恢复监督会话时，应先确认原会话确已退出，再运行 `python3 -B src/edge_cluster/expansion_dec07_supervisor.py`。程序持有 CPFS 锁，避免两个监督进程并行创建绑定。

每次绑定显式指定真实 JobId 和对应唯一 master Pod，使用工作区 `pai-dsw connect` 安全入口。出现 `NEEDS_ACKNOWLEDGMENT` 时，监督回执留给操作者。只有操作者已经在原入口确认后，才执行 `python3 -B src/edge_cluster/expansion_dec07.py resume-ack --job <JobId>`。VPC 不符或远程写入状态未知时，按该 JobId 的专属回执复核；不自动绕过或重发。`relaxed` 授权的具体进程限额由 Pod 记录。

## 准入与验收回执

共享目录为 `records/dlc-rotation-dec07/admission/`。`cloud-contract.json` 记录云端配置签名。每台的 `cloud-latest.json`、`intake-state.json`、`pod-verified.json`、`real16-probe.json` 分别记录云端实际状态、动作进度、真实 Pod 身份、每张 PPU 的 UUID 与实算。`<JobId>/admission-ready.json` 只在官方公共队列的 OWNER / RESULT 与 PPU 实算一致时生成。再次验收读取云端、工作进程、绑定和原初实算结果，复用原回执。`offline-contract-replay.json` 复算两个旧节点真实 16 卡成功样本，并验证 12 个不一致输入均被拒绝。`single-dsw-device-engineering.json` 记录同一探针在 DSW 真实单 PPU 的矩阵乘法与设备 UUID 核对。

替换节点使用公共计算设施的项目隔离生产池 `runtime/edge-external/dlc-dec07-production`，队列组 `c4-vla1202-dec07`。原通用池的空闲填充只针对经过核对且仍未绑定的该替换作业关闭，避免同 Pod 两套任务争抢 PPU。`supervision/LIVE.json` 保存当前三台观察状态，`supervision/<JobId>-human-action.json` 记录需要操作者处理的事件，`supervision/science-latest.json` 记录研究接续。

```bash
/mnt/workspace/compute-pool/bin/pool --pool "$PWD/runtime/edge-external/dlc-dec07-production" --workspace /mnt/workspace status --group c4-vla1202-dec07 --json
```

## 端点实验接续

已有原生 v2、NavHard 和真实 DSW 工程门的固定端点 `human-v2-e40-endpoint-fixed`，仅当先前已登记的硬 B 与限距 B 的原生闭环接续规则均许可、原池没有同实验、并有一台替换节点实际通过 16 卡验收时，通过 `expansion_dec07_dispatch.py` 登记一次 436 场完整 HUGSIM 与验收汇总。当前任务绑定 JobId、原冻结演员与回执，生成 `endpoint-B-expansion.json` 和 `endpoint-B-dispatch.json`。若相同资格已完成目标，保留跳过回执。已领取的 A/B、现有 NavSafe 名册及原有验收规则单独继续。

原池已为 `dlch36bkb1sl1c3u` 签名单一端点 `c4-e4-human-endpoint-b-hug436`，待前序限距实验原生回执。主池与替换池共用 `endpoint-dispatch.lock`。替换接续已读回原任务签名并保留，证据见 `existing-endpoint-reuse.json`；后续新增研究任务仍可用明确 JobId 调用 `expansion_dec07.py submit`。

## 固定硬 B 的 NavSafe 接续

`human-v2-e40-a00` 保留 v2 单列、ε=.004、α=0 和同三份真人 BC，与已登记的旧队列共用同一真实闭环 16 场与两组 132 场。替换节点在通过 16 卡准入后，只领取旧池尚未领取的固定任务。项目调度器与公共 worker 竞争同一个原始任务的原子领取目录。旧 worker 先领取则保留原作业。转交成功才归档原任务的完整字节，再为实际接收 JobId 签名。机型验收、资格权重、五摄和控制器不因调度改变。

`hard-b-navsafe/latest.json` 记录进度及真实执行位置。独立的 `hard-b-navsafe/offline-transfer-replay.json` 用原四条任务定义核验已领保留、旧规格逐字节归档、两个竞争领取失败、续运行的节点唯一性，以及仅有队列进程退出时无法放行。替换未就绪时，原 h36 工程 16 场及两台原节点上的分片继续按原定义和依赖排队。任何来源的真实 16 场全部按官方原生评分和首帧观察核验后，守护自动写 `runtime/edge-external/navsafe/human-hard-b/full-264-release.json`。

两个 132 场的任务各自验证16张设备及原始场景、种子和接受记录。B 的完整原生汇总落 `runtime/edge-external/navsafe/human-hard-b/matched-with-b/complete.json`，包含原64、原生G2、同三份真人参考的单提案及历史多提案。只有已有 A 的280场也真实齐全才另外写 `matched-with-a/complete.json`，并记录两套冻结演员的身份。当前准入或场景未齐时，只发布阶段覆盖。
