# HUGSIM 会话切换交接

北京时间 07:04:43，修订后的 12 个面板、1,422 个正式仿真回合全部验收，共 85,412 次闭环重规划。终版逐个复核 4,266 个原始文件与 9,954 个官方评分项。盲审触发的作者修订新增两个同设备面板，新的 16 个 BB 可逐位复现原无墙钟 BB，四格预算与节奏依据同重建、同种子、同硬件的 16 行公开表复算。阶段性 BB 汇总首次读取共享文件时返回 ESTALE 116，最终全量重新读取及 SHA256 核对成功。网络与节点配置没有改动。逐回合证据、完整区间和复算入口见[统一 HUGSIM 交付](../results/hug/README.md)。修订前的 [1,390 回合快照](../results/hug/closed-loop-evidence-pre-review-1390.json) 保留原哈希。DLC 作业均正常返回，节点继续保留。以下记录保留切换时的状态。

北京时间 **2026-12-02 04:34:51** 只读核对。任务包在 `/mnt/workspace/ICML-Drive-Composition/1202-factorial-policy`。公共池 main 已绑定的唯一授权 DLC 为 **dlcapsaa397jh5ti**，Pod 为 **dlcapsaa397jh5ti-master-0**。每个正式任务使用 16 PPU、64 CPU、640 GiB、单卡一个 actor，禁用 idle fill。DSW 本任务已释放 GPU。切换会话时所有正式作业和前台独立监控均继续运行。

## 已验收和待收尾

作业短名均由 `src/infra/pool_tasks.py` 自动加前缀 `icml-drive-composition-1202-`。下表的目录均位于 `logs/hug/`。

| 作业短名 | 输出目录 | 状态与覆盖 | 主要分析 |
|---|---|---|---|
| hug81-factorial-a1 | h81-a1 | COMPLETE，324/324，81 个重建 × AA/BB/AB/BA，20,326 次重规划 | factorial-summary.json、historical-diagonals.json、executed-motion.json、source-domain-sensitivity.json |
| hug81-projection-a1 | projection81-a1 | COMPLETE，324/324，81 × low/high/rlsmooth/mid | projection-summary.json、executed-motion.json、direct-executed-comparisons.json、source-domain-sensitivity.json |
| hug81-clock-a1 | clock81-a1 | RUNNING，181/243，81 × anchored/free_clock/retime | clock-summary.json、executed-motion.json、direct-executed-comparisons.json、source-domain-sensitivity.json |
| hug81-calibrated-a1 | calibrated81-a1 | QUEUED，0/81，phase_rl | executed-motion.json、direct-executed-comparisons.json、source-domain-sensitivity.json；calibration 负责人与主线程另做外部汇总 |
| hug16-native-repeat-a1 | replay16-a1 | QUEUED，0/16；四个域各4个预注册重建，重复原生 RL BB | null-summary.json、executed-motion.json |
| hug16-uncapped-a1 | uncapped16-a1 | QUEUED，0/64；同16重建 × AA/BB/anchored/phase_rl | stopping-rule-sensitivity.json、stopping-rule-executed-motion.json、executed-motion.json |
| hug81-normalized-pace-a1 | pace81-a1 | QUEUED，0/162；81 × BBA/AAB，仅交换归一化时钟 | pace-transfer-summary.json、executed-motion.json、source-domain-sensitivity.json |

合计注册 **1,214 个正式计算回合**，其中含 16 个原生重复和 64 个明确标注为非官方控制器的回合。主种子统一 20261122，逐次推理使用初始种子加重规划序号。当前只有前两组可写作已完成科学结果。公共 ReCog 双检查点短任务已完成，clock 后续优先级依次 47、49、50、51，另有已排队的 `public-recog-raw-joint`（49）。uncapped 等待已注册的主对照与 null；pace 又等待 uncapped 与 public-recog-raw-joint。池的 `--after` 以父任务成功为条件。每个目录的 protocol.json、frozen-code/ 和各自 queue submit receipt 保留实际身份及源代码摘要。

## 已核实的研究判断

- 四格 HD-score 分别为 AA .4246、BB .3970、AB .3908、BA .4236。BA 使用 RL 几何、IL 整体时钟，较 BB 的 HD 差 +.0266 [−.0177,.0677]。BA 与 BB 的实际无碰撞回合为 33/81 与 29/81，路线完成为 32/81 与 29/81，配对区间跨零。
- BA 相对 BB 的实际每回合 P95 纵向绝对 jerk 为 2.026 对 2.355 m/s³，配对差 −.329 [−.466,−.187]。取两回合的相同经过时长仍有 −.233 [−.378,−.081]，同期平均行驶速度差 +.009 [−.165,.184] m/s。BA 的实际绝对加速度 P95 减少 .203 m/s²，明显减速区间比例由 4.54% 降至 2.51%。
- 新增 residual 的 low 比 BB 官方计划舒适度 +.220 [.177,.265]，实际 P95 jerk 差 +.101 [−.024,.233]，HD −.0003 [−.0370,.0326]。和 midpoint 直接比较，low 实际 jerk +.207 [.060,.354]。high 比 BB 实际 jerk −.333 [−.459,−.202]，平均行驶速度也低 .247 m/s。四臂第一步处理后输入和噪声在 81/81 一致。固定头部来源不表示动作改变后两车仍见到相同状态。
- 执行效果口径在 [executed-metrics.md](../logs/hug/executed-metrics.md)。0.25s 的实车纵向速度观测做一、二阶差分，每回合分别取绝对值 P95。另有完整回合与配对较短时长两套结果、实际碰撞和实际到达，原始逐回合数据见每目录 executed-motion-cases.jsonl。HUGSIM 官方 comfort 则评价每步提交的未来计划。直接方法对照的 RHS 均以其命名 comparator 为准。
- 81 个不同重建来自 KITTI-360 26、nuScenes 18、PandaSet 15、Waymo 22。KITTI 的26段均来自同一 drive，12对重建使相机0帧号发生重叠，其中一对重叠37帧。nuScenes 对应14个原始日志，其余有15个 PandaSet 序列标识和22个 Waymo 段前缀，更大采集会话身份尚未核实。按已知或名义52源组重采样，BA jerk 差的区间是 [−.450,−.191]。四个来源中点差同向，逐域剔除为 −.349 至 −.319。参见 [来源说明](../logs/hug/source-grouping.md)。
- 单卡双 actor 的 DSW 压测仅作工程对照，4个回合的吞吐约快1.61倍，长回合 HD 差分别 −.0286、+.0714。两个示例均有相同输入和提交计划，但控制器在 50ms 限制下分别停在第35、32次与第32、31次迭代（从0计）；两次后续速度不同导致观测与 VLA 输出分叉。精确命令复核见 [控制器方法记录](../logs/hug/controller-reproducibility.md)。两密度先后在共享 DSW 运行，主机、文件系统负载未锁定。非官方敏感性只移除墙钟上限，保留 100 次上限和 1e−6 收敛阈值；DSW 两个独立进程在 PandaSet-033 上 44/44 条完整输入、动作及后步实体位姿相同，七项分数也相同。此复现结论限于已重复的一例，16重建敏感性尚待验收。
- BBA/AAB 的 DSW 两个真实回合已通过。另在81组首步双向共162个核对中，与 NAVSIM 的 extended_bank XY 最大差 3.55e−15 m，无超出原4s路径的查询，末位姿全同。因折线拐点被重新采样，离散弦长可与路径上命令行程不同。[注册说明](../logs/hug/pace81-a1/registered-operator.md)。

## 恢复与验收

在任务包根目录查询。已有工作只需读取当前状态。

```bash
cd /mnt/workspace/ICML-Drive-Composition/1202-factorial-policy
python -B src/infra/pool_tasks.py status hug81-factorial-a1 hug81-projection-a1 hug81-clock-a1 hug81-calibrated-a1 hug16-native-repeat-a1 public-recog-raw-joint hug16-uncapped-a1 hug81-normalized-pace-a1
tail -n 3 logs/hug/progress.log
tail -n 2 logs/hug/progress-supplement.log
tail -n 1 logs/hug/progress-uncapped.log
tail -n 1 logs/hug/progress-pace.log
```

各组原有独立前台进程等待公共池终态，并调用相应科学汇总。可查 `scheduler-watch.log`、`motion-watch.log`、`analysis.log` 和 `motion-analysis.log`。pool COMPLETE 表示程序退出码成功。完整覆盖由输出目录根部 acceptance.json 的 complete、episodes、逐case身份与官方评分文件确认；每个 episodes/.../accepted.json 已独立复核所有步的配对原始头与提交轨迹。若会话切换中分析进程退出，在相关已验收组单独恢复下列只读取回合、重写该组汇总的命令：

```bash
python -B src/hug/summarize.py h81-a1
python -B src/hug/projection/summarize.py h81-a1 projection81-a1
python -B src/hug/clock/summarize.py h81-a1 clock81-a1 --projection projection81-a1
python -B src/hug/reproducibility.py summarize
python -B src/hug/iteration/summarize.py formal
# 对单个完成的目录执行，例如 clock81-a1
python -B src/hug/executed.py clock81-a1
```

最后一条同时运行实际执行指标、来源/剔除域分析及该目录对应的直接配对。分别用于 `projection81-a1`、`clock81-a1`、`calibrated81-a1`、`replay16-a1`、`uncapped16-a1` 和 `pace81-a1`。对于 pace，自动产生独立 `pace-transfer-summary.json`（BBA vs BB/BA，AAB vs AA/AB）。对于 uncapped，自动产出停止规则下实际执行对照。对校准汇总，与基础设施负责人协调原生及锚定/自由时钟直接对照，并把完整验收同步给论文负责人。每组验收后可用 `python -B src/hug/utilization.py 作业短名 输出目录名` 计算其完整 60 秒覆盖的利用率。主 factorial 占用14.35 GPU小时，完整覆盖52分钟（96.6%），平均54.45%；单卡双并发的动作与分数变化是保留单 actor 的依据。

若出现 FAILED/INVALID，核对指定 Pod 的 claim、rank worker log 及具体异常，保留已有 accepted 回合；不要把其他任务的释放、停机或队列变更当作本交接的一部分。报告以未完成组的最终 paired CI、覆盖、实际动作指标和方法对照为准。
