# 第 1 批基线运行交接

[PLAN](PLAN.md)固定评测、种子及采集范围。命令从当前任务目录执行。场景与权重清单在 `resources/`，输入和输出均在共享盘。项目推理环境依附节点 Python 3.12 和 PPU Torch，标准入口按当前 CUDA ABI 选择相应渲染扩展。不需要在任务镜像内安装 Python 依赖。

## DSW 复核入口

`work/dsw-nav/` 有真实小样本查询、双协议分项、统一索引和表征分片。`work/dsw-hug-{il,rl}/` 有航向修正版闭环回执。`work/dsw-alpa-v5-active-{il,rl}/` 有正式 V5 映射的 DSW 验收。

```bash
model=../1125-qwen_drive_integration/code/run_model.sh
"$model" code/probe.py work/new-parity
"$model" code/replay.py work/replay-requests.json work/new-replay.json
```

重放请求为 JSON 列表，每条给出 `trace`、`sample_id`。HUGSIM 和 AlpaSim 另给 `input_stream` 指向对应无损帧归档或 ASL。需要提取表征时另传 `positions` 和 `output`，例如 `["0:0", "-1:last"]` 表示第 0 层的第 0 个 token 与最后一层的最后有效 token，向量写入指定 SafeTensors。

## DLC 序列

按[共享计算池流程](../../DSW-DLC工作流.md)使用实际绑定、已分配的 16 卡。检查设备、Python、共享盘和 PPU SDK 后运行真实冒烟。下列命令可作为计算池任务命令。选择不同运行目录保留每轮证据。用 `--port-base` 给并行的多套模拟器划独立端口。

```bash
python3 -B code/dispatch.py nav work/dlc-smoke/nav --smoke --ranks 16
python3 -B code/dispatch.py nav-score work/dlc-smoke/nav-score --smoke --ranks 16 --predictions work/dlc-smoke/nav
python3 -B code/dispatch.py hugsim work/dlc-smoke/hugsim --smoke --ranks 16
python3 -B code/dispatch.py alpasim work/dlc-smoke/alpasim --smoke --ranks 16
```

NAVSIM 冒烟 18 个真实查询分到 16 卡，同一套轨迹给七项协议评分。`nav-score` 使用 CPU 并行，卡数可独立声明为 0。两个闭环各覆盖 8 个场景、2 个权重和主种子，使 16 卡均跑实景。AlpaSim 此处用 45 步验证，正式用 199 步。记录各节点运行时摘要、实际 PPU 核函数、跨卡重放偏差、吞吐、存储写入和分片恢复。期望同一软件栈及卡型上输入、token、噪声与原生轨迹逐位重放，任何跨 ABI 偏差在正式启动前核定。

## 正式运行与验收

正式任务由 `campaign/submit.py` 注册。TEST 推理先占用两个节点，随后 TRAIN／TUNE 接续。两个节点各有 16 个 rank，按阶段共享推理输出目录。评测版次和闭环平台的启动顺序由[任务依赖记录](work/dlc-formal/dag.json)固定。v2 单阶段通过索引复用 v1 的完整预测。NAVHARD 评分引用 v1 中输入相同的预测和 v2 新增预测。

HUGSIM 的四个三种子分片和 AlpaSim 的八个主种子分片由计算池分配。每个 worker 常驻一个规划头并为各场景复用渲染进程。重跑相同目录时读取覆盖回执，仅处理余下输入。AlpaSim 正式产出位于 `work/dlc-formal/alpasim-main/`，其余两个种子搁置。[范围变更回执](work/dlc-formal/alpasim-scope/ready.json)

正式 DAG 已注册逐阶段科研验收，按各协议核对模型、适用种子、划分及闭环场景。AlpaSim 按两模型各 875 个主种子回合验收。最终任务更新[正式报告](../doc/work-output/1126-batch1-baseline/index.html)与项目研究导航。

- 公共监控调用 `poollib.monitor.watch` 前台等待，本批快照见 `work/dlc-formal/public-monitor-latest.json`。监控范围取当前任务依赖和两台已绑定节点。
- 推理分片见 `work/dlc-formal/nav-inference/`，v2 预测引用见 `work/dlc-formal/nav-union/`。
- 逐阶段验收见 `work/dlc-formal/accepted/`。
- 全批验收回执为 `work/dlc-formal/final/acceptance.json`。

### 11 月 26 日暂停

四台 DLC 已排空。停止时 AlpaSim 主种子 1,204 个回合已落盘，剩余 546 个回合。恢复后先核验两个中止分片的 326 个已落盘回合，再按冻结清单续跑缺项。两台 SDK 2.0 新节点已接入，真实场景冒烟卡在 NuRec 的 `debugpy` 依赖。[暂停回执](work/dlc-formal/pause/receipt.json) · [逐回合索引](work/dlc-formal/pause/rollout-index.json) · [封存的队列项](work/dlc-formal/pause/held-tasks.json)

## SDK 2.0 开发环境重跑

用 `campaign/sdk20/submit.py` 注册新环境的独立任务，先注册 `smoke`，再注册 `formal`。每台节点按实际 JobId 绑定，各平台的正式任务依赖本机真实 16 卡验收。NAVSIM 单卡进程数由同环境的精确一致性与吞吐对照选择，CPU 正式评分用 32 进程。运行 `python -B campaign/sdk20/watch.py` 在公共监控前台等待。

[任务依赖](work/sdk20-rerun/dag.json) · [正式验收](work/sdk20-rerun/accepted/) · [当前报告](../doc/work-output/1126-batch1-baseline/index.html)

历史 SDK 2.2 未完成的主种子 AlpaSim 执行在暂停点结束。旧基线成绩、配方、指标表、环境和回执已保留，大型生成载荷按跨 ABI 审计清理。[成绩与记录索引](work/sdk20-rerun/legacy-sdk22/results-and-records.json) · [清理回执](work/sdk20-rerun/legacy-sdk22/cleanup-receipt.json)

DLC 常驻 worker 从节点启动入口或 DLC 平台终端启动。DSW 的 `pai-dsw connect exec` 用于只读诊断和有界操作，其 64 GiB 地址空间硬限制会传给子进程。实测 CUDA 12.9 的 cuBLAS 内存池初始化在受限进程中停滞。[最小复现实验](work/sdk20-rerun/address-space-audit/receipt.json)

SDK 2.0 正式 NAVSIM 用每卡 4 个常驻推理进程和每评测 32 个常驻 CPU 评分进程。GPU 与 CPU 以落盘的分片清单对接。两套闭环每节点一个 16 卡大任务。后续新建 DLC 按项目约定采用公共通用 worker。[七项评分一致性](work/sdk20-rerun/stream-validation/acceptance.json) · [并行与大任务回执](work/sdk20-rerun/overlap-and-large-tasks/ready.json)

SDK 2.0 已完成全批验收。AlpaSim 两个模型各覆盖 875 个主种子场景，另外两个种子按计划搁置。两台 DLC 均已在云端停止，计算池绑定已退休。[全批验收](work/sdk20-rerun/final/acceptance.json) · [AlpaSim 回执](work/sdk20-rerun/accepted/alpasim/acceptance.json) · [dlc1vxq32j4iezmp 释放回执](work/sdk20-rerun/release-dlc1vxq32j4iezmp/receipt.json) · [dlcshr0rmkh89dm3 释放回执](work/sdk20-rerun/release-dlcshr0rmkh89dm3/receipt.json)
