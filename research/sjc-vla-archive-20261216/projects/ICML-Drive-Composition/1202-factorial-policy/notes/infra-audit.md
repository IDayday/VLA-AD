# 运行台账与算力补充

[队列台账 TSV](../results/infrastructure/task-ledger.tsv) · [机器可读台账](../results/infrastructure/task-ledger.json) · [利用率 TSV](../results/infrastructure/scientific-utilization.tsv) · [利用率原始分钟值与汇总](../results/infrastructure/scientific-utilization.json)

台账覆盖计算池 `icml-drive-composition-1202` 项目组的登记项、任务包提交凭据及同前缀归档记录。`run_seconds` 取启动凭据到结束凭据的间隔，`allocation_seconds` 从资源领取开始计算。排队等待计至领取，在途条目截止快照时刻。失败或无启动凭据的条目保留状态、退出码和已知原因。`scientific_receipts` 指向样本覆盖和结果验收，进程终态另见 `state`。TSV 与 JSON 时间均为 UTC。

资源统计使用获配的 16 PPU，纳入同一授权节点上本项目完整占卡的任务区间。CPU 评分、排队、任务间隔和自动空闲填充排除在占卡分母外。平台每个 `JOB_GPU_ACCELERATOR_DUTTY_UTIL` 样本对应其时间戳前 60 秒。主表只使用整个 60 秒均落在同一科研分配区间的样本，以 PPU 秒加权。覆盖率以实际占卡秒数为分母，未覆盖时段按 0% 和 100% 得出范围。另提供按边界秒数截取的平台估计，供核对分钟边界；跨任务和空闲填充的分钟值在该估计中可能混合。加载、预热、渲染、控制、统计与收尾时间均保留在各自科研分配区间。

HUGSIM 正式面板使用每卡一个 actor。DSW 上每卡两个 actor 的短对照总体吞吐为 1.61 倍，两个较长回合出现得分差异。控制器复放核实首处分歧来自同一输入下墙钟上限触发了不同的 iLQR 迭代停止点。利用率属于执行条件和资源使用记录。 [密度对照与控制器复放](../logs/hug/controller-reproducibility.md)

## 首版台账

2026-12-02 06:43:01 北京时间核对首版队列与平台分钟数据。61 个正式队列任务全部完成，每个退出码均为 0，66 份科学验收凭据的 SHA-256 均与台账一致。最后的 BA 和 BBA 各验收 16/16 个 HUGSIM 回合，进程分别运行 407.215 秒和 375.154 秒。[首版快照](../results/infrastructure/initial-61/) · [BA 验收](../logs/hug/uncapped-ba16-a1/acceptance.json) · [BBA 验收](../logs/hug/uncapped-bba16-a1/acceptance.json)

| 任务资源 | 完成 | 失败 | 逐任务进程耗时之和 |
| --- | ---: | ---: | ---: |
| 纯 CPU | 48 | 0 | 12,019.692 秒 |
| 16 PPU | 13 | 0 | 16,418.566 秒 |

科研占卡窗口从北京时间 02:07:30.344 到 06:41:30.113，13 段分配合计 72.973 PPU·小时。261 个可归属到单一任务的完整分钟全部有平台样本，覆盖分配时间的 95.38%。按卡时加权的活动利用率为 48.03%，按未覆盖时间的两个极值计算，全分配区间均值范围为 45.81%–50.43%。该口径低于 75% 的工作区参考值。逐任务利用率和边界估计值见上面的资源表。

## 作者修订追加任务

| 队列任务短名 | 科学验收 | 进程耗时 | 科研占卡 |
| --- | ---: | ---: | ---: |
| `hug16-rankmatched-bb-v1` | 16/16 回合，860 帧 | 404.321 秒 | 1.797 PPU·小时 |
| `hug16-rankmatched-bab-v1` | 16/16 回合，838 帧 | 435.672 秒 | 1.936 PPU·小时 |

两项追加任务与 BA/BBA 共用同一节点、16 个有序场景和逐场景 rank 分配，四臂均关闭控制器的墙钟上限。新增占卡 3.734 PPU·小时。[BB 验收](../logs/hug/rankmatched-bb16-v1/acceptance.json) · [BAB 验收](../logs/hug/rankmatched-bab16-v1/acceptance.json)

北京时间 07:06:14.612 刷新修订版台账。累计 63 项队列任务全部完成，48 项纯 CPU、15 项 16 PPU，0 项失败。68 份科学验收凭据的 SHA-256 与台账核对一致。科研占卡窗口为 2026-12-02 02:07:30.344 至 07:04:08.439，15 段分配合计 76.707 PPU·小时。273 个可归属到单一任务的完整分钟全部有样本，覆盖分配时间的 94.91%。按卡时加权的活动利用率为 46.79%，未覆盖时间按极值处理时全区间均值范围为 44.40%–49.50%。[修订版队列台账](../results/infrastructure/task-ledger.tsv) · [修订版逐任务利用率](../results/infrastructure/scientific-utilization.tsv)

## DSW 本地失败证据

下列 DSW 日志记录了可核实的失败预检或冒烟。计时采用各尝试的显式回执，本节所列失败日志缺少匹配的起止凭据，耗时留空。后续正式验收以台账的对应标记为准。

| 本地尝试 | 日志记录 |
| --- | --- |
| Edge 初次双权重冒烟 | 历史环境的 `tqdm` 元数据链接失效。 [总日志](../logs/edge/dsw-smoke.log) · [进程日志](../results/edge/tune-smoke/rank-000.log) |
| 公开 ReCogDrive 依赖检查 | `peft` 0.12.0 低于入口要求的 0.17.0。 [日志](../logs/public_recog/import.log) |
| 公开 ReCogDrive 双头冒烟 | 初次 planner rank 退出。 [日志](../logs/public_recog/dsw-smoke.log) |
| 公开 ReCogDrive 原图前端冒烟 | 三次前端 rank 退出记录。 [初次](../logs/public_recog/dsw-raw.log) · [原图入口核查](../logs/public_recog/dsw-raw37.log) · [同模板核查](../logs/public_recog/dsw-raw-coherent.log) |
| 公开 ReCogDrive 原生 v1/v2 评分冒烟 | 两次 `dict.update` 调用参数错误。 [v1](../logs/public_recog/dsw-v1.log) · [v2](../logs/public_recog/dsw-v2.log) |
| 公开 ReCogDrive v2 节奏评分冒烟 | 本地模块遮蔽标准库 `profile`。 [日志](../logs/public_recog/dsw-native-pace-v2.log) |

```bash
python3 -B src/infra/operational_audit.py --utilization
```
