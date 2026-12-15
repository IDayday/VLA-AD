# 第 4 批第一阶段运行与复核

本轮运行主种子完整评价与前 16 组 TRAIN 补种子。 [方案](PLAN.md)

| 环节 | 数量 | 入口 |
| --- | ---: | --- |
| 冻结拟合与评价 | 630 个方案、745 个场景 | [冻结摘要](work/frozen.json) |
| DSW 串行验收 | 3 个真实场景 × 6 个干预方案 | [运行日志](work/dsw.log) |
| 当前 DLC 接入 | dlcecowzv1nijwr0，16 PPU | [提交回执](work/qwen1128-b4-p1-main-gate-v2-submission.json) |
| 新 DLC | dlc1w5979ncgqbmd | [公共等待器](work/node-wait/STATE.json) |
| 主种子评价 | 469,350 条轨迹 | [验收](work/main/acceptance.json) · [630 个方案](work/main-rank.tsv) · [收尾提交](work/qwen1128-b4-p1-main-primary-v5-submission.json) |
| TRAIN 补种子 | 14,624 条轨迹 | [验收](work/recheck/acceptance.json) · [16 个方案](work/three-seeds.tsv) |
| 报告 | 单文件 HTML | [正式报告](../doc/work-output/1128-batch4-rl-representation-intervention/index.html) · [离线验收](work/report-acceptance.json) |

主作业使用 Qwen-Drive 原生模型路径，按同一场景组织 15 个方案的小批文件，并保留每条生成文本、注入诊断、八点轨迹和正式分项。每卡 4 个常驻推理进程。16 卡节点各有 32 个 CPU 评分进程，8 卡节点有 16 个。各节点先完成整节点并发验证，再按冻结清单认领尚未完成的推理与评分分片。完整的主种子分片齐备后发布全榜，再按全榜选出的前 16 个方案补两个动作种子。

实时进度由 [code/status.py](code/status.py) 读取本批公共队列回执和工序检查点。[前台监控记录](work/campaign-watch-foreground.jsonl) 同时检查两个科学验收回执和追加节点。各节点的进度计数都读取同一分片目录，合计按其中已确认的最大值取数。

第一轮提交的命令行转义错误定义归档在公共队列 `archive/qwen1128-b4-p1-malformed-submission`。`-v2` 主作业在 105 对、结束符、96 维的固定 1.5 倍协方差配置触发范数检查。DSW 在实际失败场景复现 FP32 平方和溢出，生成的表征位移和最终轨迹仍有限。`-v3` 从完整分片续算，在生成完成后用 FP64 重算溢出的诊断范数。干预公式、缓存、动作采样和评分继续用相同计算。`-v2` 尚未领取的旧任务单移到公共队列 `archive/qwen1128-b4-p1-superseded-v2`。[复现日志](work/norm-dsw.log) · [恢复验证](work/norm-recovery-dsw.json)

下层提示词缓存复用单独在 DSW 测试。[单卡对照](work/prefill-dsw.json) · [调用入口](code/optimized_pipeline.py) 追加节点需通过 16 卡逐条一致性检查，且复用路径实测耗时中位数至少减少 4%，才在该节点开启。验证记录位于 `work/prefill-gate-<node>/receipt.json`。

双节点加入后，同一场景的文件锁在两个 DLC 容器中同时处于持有状态，导致重复生成。`-v4` 用共享盘上的原子建目录来认领场景、评分分片和汇总执行权。实测两个节点竞争 64 个目录，每个目录恰有一个赢家；DSW 用真实分片验证了评分进程并发写入及结果一致性。旧作业用检查点收尾，只续算缺失分片。新旧任务接受相同方案、场景与评分口径。[共享认领验证](work/cross-node-claims.json) · [旧作业排空](work/v3-drained.json)

用户追加授权 8 卡节点 `dlcodvw972lndntg`。节点需先登记独立 8 卡组，再运行 32 路推理、16 个 CPU 评分进程的一致性验证与正式分片。与其他节点使用同一认领和评分协议。接入状态以 `work/node-eight-admitted.json` 和对应节点的 `gate-*/acceptance.json` 为准。[启动脚本](code/activate_eight_node.sh) · [8 卡入口](code/launch_eight.py) · [主种子提交回执](work/qwen1128-b4-p1-main-eight-v4-submission.json)

主种子最后一波场景还在运行时，按完整场景分配会让已完成的推理进程空等。DSW 核对块级调度的生成和轨迹与原路径逐条一致后，`-v5` 保留三个 `-v4` 主种子作业的全部已完成分片，只将剩余块按场景和方案范围重新分配。每单元最多两个原始方案块，沿用同一套评分、完整性验证及补种子入口。[切换回执](work/tail-cutover.json) · [剩余清单](work/tail-main.json) · [单卡检查](work/tail-dsw-smoke.json)

两个实验回执齐备后，[正式报告生成器](code/publish_report.py) 重核冻结摘要、主种子全榜、复验与 TSV 一致性，内嵌图和下载数据，更新研究导航。可在本任务包运行以下命令复核并生成报告。

```bash
PYTHONPATH="$PWD/../1128-batch3-rl-representation-analysis/work/deps" \
  MPLCONFIGDIR="$PWD/work/report-mpl-cache" OPENBLAS_NUM_THREADS=1 \
  python -B code/publish_report.py
```

### 全量 TEST 与 TRAIN 补充评测

冻结的排名、截止时间和主种子见 [schedule.json](work/full/schedule.json)，完整输入与分母见 [inputs.json](work/full/inputs.json)。[full_eval.py](code/full_eval.py) 每 16 个场景保存一块推理与正式评分，两个节点共享 CPFS 原子认领，每卡 4 个常驻推理进程，每台节点 32 个 CPU 评分进程。小规模 DSW 冒烟复现真实 TEST 和 TRAIN 的基线路径，各 DLC 推理进程在首次正式运行时与 DSW 校核干预结果。

[前台监控](work/full/foreground.jsonl) 记录全量各组的实际进度和验收。`work/full/rank-*/acceptance.json` 保存两种划分的逐组正式指标，[总验收](work/full/rollup.json) 与 [汇总 TSV](work/full/summary.tsv) 收齐已验收方案。截止时间以 `schedule.json` 为准，实际启动以节点生成的 `rank-*/start.json` 为准。[13:00 核查回执](work/full/cutoff-check.json) 记录截止时已启动四组，第四组仍在运行，随后完成两种划分。

第一组的一台节点在并发校验时遇到 CPFS `Stale file handle`，随后以相同源码和冻结输入续跑，最终两台节点的 128 路推理均通过校验。原作业和重试保留独立的队列回执。[重试回执](work/full/rank-01/retry-a.json)
