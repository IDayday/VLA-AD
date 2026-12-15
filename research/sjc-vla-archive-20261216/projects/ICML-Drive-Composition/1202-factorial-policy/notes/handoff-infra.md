# 基础设施与补充实验交接

现场快照为 2026-12-02 04:34:56 北京时间。唯一授权节点为 `dlcapsaa397jh5ti-master-0`。当时 HUGSIM 时钟组占用 16 PPU、64 CPU，v2 补种子占用 32 CPU。12 月 2 日 04:26 回读云端 `GetJob` 为 Running，开始于 12 月 1 日 17:26:41，时限 4,320 分钟，计算池绑定有效至 12 月 4 日 17:26:41。队列、运行任务和已有监控均保留。

恢复后的确切状态、运行耗时和完整分钟覆盖见[运行台账与算力补充](infra-audit.md)。CPU 补写已于 04:37:10 完成，见[两个补种子和混种验收](v2-backfill.md)。

## CPU 补种子与噪声耦合

- 已有唯一补写任务 `v2-qwen-robust-backfill`，状态 RUNNING。种子 `20261121` 已完成 12,146 场景，60,721 次单轨迹评分，原生对角误差 ≤1.12×10⁻¹⁶。相同 v2 口径下 A=88.364、B=85.017、Arc5 路径 +1.374、时钟 −4.721 分。
- 种子 `20261123` 最后读取日志为 6,080/12,146。它结束后，同一任务会用三个种子运行跨帧噪声重配分析。早期汇总目录为 `results/v2/robustness-backfill/results/v2/`，混合结果在该目录的 `mixed-seeds/acceptance.json`。
- `v2-qwen-test-seed21`、`v2-qwen-test-seed23`、`v2-noise-coupling` 原任务仍 QUEUED。补写只向原种子写入可哈希复用的 `raw/` 分片和相同 `protocol.json`，早期聚合回执另存。原种子任务后续会通过锁和哈希验收复用这些分片。现有任务身份和标准汇总路径保持可追溯。 [补写约定](v2-backfill.md) · [提交凭据](../logs/infra/icml-drive-composition-1202-v2-qwen-robust-backfill.submit.json)

## 完成的 Edge 与 Qwen 开环校准

- Edge 配对推理及 v1 重评分均 COMPLETE。2,048 个 NAVTEST 场景，26,624 次单轨迹评分，采集 session 数为 44。导航锚定的基础权重和联合 SFT 为 58.84、86.98 PDMS。路径与时钟在同一有限支撑口径下分别贡献 +20.65、+7.49 分。全量路径减时钟的最弱识别区间为 [−1.89, 29.85] 分。 [Edge 结果和支持范围](edge-pair.md)
- Qwen 校准的 NAVTEST v1、NAVTEST v2 和 NAVHARD v2 均 COMPLETE，受理原生回读误差 ≤1.12×10⁻¹⁶。唯一冻结拟合 `results/calibration/fit-v2/fit.json` 基于 TUNE 17,475 条轨迹和 14,386 个合法时间窗配对。主校准相对原生 RL 分别为 −0.104 v1 PDMS、+4.440 v2 ePDMS、+3.102 两阶段 ePDMS。常规三次时钟比较和非配对对照见汇总。 [联合摘要](../results/calibration/open-loop-summary.json) · [预注册与关键区间](calibration-contract.md)
- 新 HUGSIM `phase_rl` 的 81 场景已通过 DSW 冒烟并提交 `hug81-calibrated-a1`，目前 QUEUED，排在时钟组后。原生 `bb` 的 81 场景已验收。待新增对照验收，按同场景、重建、配置、种子、控制器、首次输入与噪声证据完成配对分析。

## 恢复时的只读查询与结果分析

```bash
cd /mnt/workspace/ICML-Drive-Composition/1202-factorial-policy
python3 -B src/infra/pool_tasks.py status v2-qwen-robust-backfill v2-qwen-test-seed21 v2-qwen-test-seed23 v2-noise-coupling hug81-clock-a1 hug81-calibrated-a1
tail -n 20 /mnt/workspace/compute-pool/pools/main/claims/icml-drive-composition-1202-v2-qwen-robust-backfill/output.log
tail -n 5 logs/hug/progress-supplement.log
```

人工跟进可使用 `python3 -B src/infra/pool_tasks.py watch --poll-seconds 30 --timeout-seconds 7200 v2-qwen-robust-backfill hug81-calibrated-a1`。若已有前台终端会话失效，查看 `logs/infra/v2-qwen-robust-backfill-watch.jsonl`、`logs/calibration/eval-watch.jsonl` 及公共池结果和任务原始日志。任务是否继续以实时队列和运行回执为准。复用前核对原队列状态、科学验收和分片哈希。

HUGSIM 两个 `acceptance.json` 的 `complete` 均为真后，运行下面的配对分析。程序会核对原生和校准协议，输出按重建聚类的区间、增减场景数和首次输入／噪声对齐数量。

```bash
OPENBLAS_NUM_THREADS=1 python3 -B src/calibration/analyze_hug.py \
  logs/hug/h81-a1 logs/hug/calibrated81-a1 \
  --output results/calibration/hugsim
```
