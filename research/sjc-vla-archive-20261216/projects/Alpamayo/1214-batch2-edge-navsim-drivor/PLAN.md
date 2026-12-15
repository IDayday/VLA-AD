# Alpamayo 2 Edge 第二批 NAVSIM 强基线预实验

**本批 GD1、GA1、GD2、GA2、GD2-EC、GA2-EC 的全部成绩归为预实验。** 动作头使用历史自划的 84,225 场训练。后续正式实验见[完整 NAVTRAIN 计划](../1214-ga-full-navtrain/PLAN.md)。

## 汇报命名

| 模型 | 本批实验旧称 | 预实验或基线权重 |
| --- | --- | :---: |
| GD1（group-drivor-v1） | 新版 G1 | E10 |
| GA1（group-alpamayo-v1） | 新版 G2 | E10 |
| GD2 | 新版 G5 | E10 |
| GA2 | 新版 G2+v2 | E9 |
| GD2-EC | 新版 G5 加惯性重排 | E10 |
| GA2-EC | 新版 G2+v2 加惯性重排 | E9 |
| base（nCOC） | 新版 nCOC | E7 |
| base (Alpamayo 2 Edge) | 原始 NVIDIA 2 Edge | 原权重 |

[跨基准汇报](../doc/work-output/1214-navsafe-eight-fast/report.html)依次列出 NAVTEST v1 PDMS、NAVTEST v2 ePDMS、NAVHARD 两阶段及分阶段 ePDMS、HUGSIM HD-Score / PDMS、AlpaSim Scene Score / 责任事故间距和新版 NavSafe 驾驶分 / 成功率。

## 实验记录

固定新版 nCoC 第 7 轮 `checkpoint-11095`。本批先运行 G5 和 G2+v2，随后放行 G1 和 G2。相同训练、验证与测试清单沿用第一批。训练随机种子为 2，正式 NAVTEST 的主种子统一为 `20261122`。

| 配置 | 生成器与评分器场景输入 | 评分训练与选轨 | 首轮入队顺序 |
| --- | --- | --- | ---: |
| G5 | 末层 Prefill 全 token 经线性映射到 256 维 | v2.2 八分项与既有 G5 规则 | 1 |
| G2+v2 | 每层动作解码块分别读取第 7、14、21、28 层 KV，生成和评分各自学习 Query | v2.2 八分项与既有 G5 规则 | 2 |
| G1 | 末层 Prefill 全 token 经线性映射到 256 维 | DrivoR v1 六分项与既有 G1 规则 | 后续放行 |
| G2 | 每层动作解码块分别读取第 7、14、21、28 层 KV，生成和评分各自学习 Query | DrivoR v1 六分项与既有 G2 规则 | 后续放行 |

每组用单节点 16 卡、全局批量 64，训练 10 轮。保留第一批的语言 LoRA、学习率、损失权重和自车状态编码，视觉和原投影冻结。生成器输出 64 条 4 秒 8 点轨迹。CPU 按当前候选在线评分，每节点 64 个评分进程，评分损失截断进入生成器的梯度，两项损失均能更新共享语言 LoRA。

训练、验证、测试分别沿用 84,225、17,168、12,146 个场景的固定清单。每轮检查点通过后自动放行全量 NAVTEST。每卡 4 路 GPU 推理，CPU 32 路边推理边评分，同一份轨迹输出 v1 PDMS 与 v2 单阶段 ePDMS。对照用 [新版 nCoC E7 同种子回执](../1210-edge-navsim-llm-only/stage7/extension/records/navtest-e07-s20261122.json)。

正式任务在真实单卡验收后放行。G2+v2 另做单节点 16 卡冒烟，对齐八项在线评分、检查梯度并记录稳态步时。队列按第一批实测和新配置的评分成本优先登记 G5 与 G2+v2。

本批仅在已核验的允许节点接单。`dlc1tdyfbfyzmun6` 和 `dlcm5crnvab9d4pd` 保留旧任务的训练安排。旧 G1 最终改在 `dlc1tdyfbfyzmun6` 从第 8 轮重启续训，旧 G2 留在原节点。新版 NAVTEST 的节点准入单独配置，`dlcm5crnvab9d4pd` 可在空闲时领取新四组的逐轮评测。 [评测队列切换回执](records/navtest-admission.json)

`dlcm5crnvab9d4pd` 释放前已完成其领取的新批 NAVTEST。`dlch51tsb9i3j45f` 和 `dlc1cnpg5nenooj4` 由师兄使用，排除在本项目的训练和评测准入范围外。 [当前准入名单](records/admission.json)

`dlc1lm9slngzahc4` 和 `dlc1tdyfbfyzmun6` 也退出本批准入。四台剩余节点各运行一条单节点训练线。每轮 NAVTEST 仍在检查点通过后自动放行，等待准入节点腾出整机 16 卡。

- G1 和 G2 的训练与逐轮评测任务单已在领取前归档，保留完成的单卡验收。 [暂缓回执](records/deferred-g1-g2.json)
- [正在执行的队列](records/formal-submission.json)
- [第一批实现与实测](../1213-batch1-edge-navsim-drivor/PLAN.md)
- [nCoC 第 7 轮权重](../1210-edge-navsim-llm-only/stage7/extension/formal/train/checkpoint-11095/)

### 首批放行验收

- G5 和 G2+v2 都通过新版基模的单卡训练与梯度检查。G2+v2 另通过单节点 16 卡冒烟，12 个更新步、64 路在线评分，预热后 3.93 秒/步。新版主种子双评分入口完成 G2+v2 的单卡真实场景验收。 [G5 单卡](runs/dsw-g5/accepted.json) · [G2+v2 单卡](runs/dsw-g2v2/accepted.json) · [G2+v2 十六卡](runs/smoke16-g2v2/accepted.json) · [新种子评测入口](runs/dsw-eval/accepted.json)
- 正式 G5 在 `dlc1kgae4r1bi2iq` 上启动，G2+v2 在 `dlc1tbxednwlxv82` 上启动，两者均已完成实际更新步。 [节点准入与任务范围](records/admission.json)

- 新版 G1 和 G2 已按同一权重、数据和主种子重新放行。两条任务沿用完成的单卡验收，各自的十轮 NAVTEST 已重新登记。指定排除节点保留在准入名单之外。 [重新放行回执](records/reopen-g1-g2.json)

- 主种子的逐轮成绩由验收回执汇总，表内标出待验收的轮次。 [NAVTEST 成绩单](records/navtest-scorecard-20261122.csv)

### 跨基准补评

四组均在同一主种子 `20261122` 的十轮 NAVTEST 全量验收后选权重。G1、G2 按 v1 PDMS，G5、G2+v2 按 v2 单阶段 ePDMS。主指标并列时比较另一项，两项仍并列时取较早轮次。每组预实验成绩对应选中的同一份权重，并用于四项主种子补评。

| 测评 | 完整范围与执行协议 |
| --- | --- |
| NAVHARD | 5,912 场景及 225 个官方配对组。单节点 16 卡，每卡四路推理、32 路 CPU 并行评分，报告 v2.2 官方两阶段 ePDMS |
| HUGSIM | 团队盘 `fast4`，436 场，每卡四路，航向修正及无 iLQR 墙钟截断。报告原指标和 HD-Score |
| AlpaSim | 团队盘 `single-eval`，录制导航 eval875，每卡 6 路闭环、2 个渲染服务、3 份驾驶模型。报告官方 Scene Score 和 At-fault Incident Distance |
| NavSafe | 完整 280 场，团队 NuRec 26.10、现有响应式交通和 LQR 协议。报告 Driving Score、成功率和实际计分覆盖 |

动作头每次生成 64 条 4 秒 8 点候选，始终使用本组训练出的评分器，向仿真器发出一条选中轨迹。HUGSIM 和 NavSafe 直接使用原 8 点。AlpaSim 在原轨迹节点间插值到其 10 Hz 控制接口。NavSafe 使用仿真器提供并转换到自车坐标系的速度和加速度。HUGSIM、AlpaSim 传入纵向速度和加速度，侧向速度填零，侧向加速度用纵向速度与观测航向角速度的乘积估计。评测经 DSW 单卡实景验收后由现有四台准入节点领取全量任务。

[选权重程序](benchmarks/select_checkpoint.py) · [补评队列](records/benchmark-submission.json)

### NAVTEST 与 NAVHARD 三种子补测

保持主种子选出的四份权重。分别使用 `20261123` 和 `20261126` 重新推理、计分，合计补充 16 项任务。NAVTEST 每个种子只推理一次，双评分同轮验收。NAVHARD 继续使用官方两阶段汇总。每组在十轮主种子 NAVTEST 完成并选权重后自动登记补测，三个种子的成绩按等权平均汇报。

[补测队列](records/benchmark-seed-panel.json)

G5 E10 的 1126 NAVHARD 因 v2 评分进程池的子进程异常退出，原任务留下 31 个有效预测分片和 2 个有效评分分片。恢复任务复用校验通过的分片并补齐其余预测，16 路评分沿用原官方协议。恢复后通过 5,912 场及 225 组全量验收，NAVHARD 两阶段 ePDMS 为 45.8988。 [恢复与验收回执](records/navhard-g5-1126-recovery.json)

### 固定候选的惯性重排

使用 G5、G2+v2 的十轮主种子候选池和预测分项。按 NAVSIM v2 相邻起点映射，在每条日志里依时间推进。将两帧舒适性通过的候选乘数设为 1，其余设为 0.01，再用各组原评分聚合选择。首帧沿用原选轨。仿真阶段只读取当前自车状态、时间与日志信息，以及模型候选。上一帧参考为这一运行刚选中的轨迹。 [World4Scorer 重排代码](https://raw.githubusercontent.com/World4Scorer/World4Scorer/main/tools/inertial_reranking/rerank.py)

每组十轮各重算 12,146 场景的 PDMS 和单阶段 ePDMS。复用未换轨场景的逐场仿真结果，对换轨场景重新计算两个版本的逐场评分，并在完整相邻关系上重新计算全部跨帧 EC。以原始选轨的同一轮成绩做配对对照，发布切换率、EC、碰撞和可行驶区域分项。以重排后的 ePDMS 决定两组各自最佳轮次。初始补评条件为最佳轮发生变化，范围为主种子的 NAVHARD、NavSafe、HUGSIM。

[重排任务队列](records/inertial-submission.json)

重排器的选轨输入只含当前帧自车状态、当前候选与预测分、时间戳、日志标识及此前实际获选的模型轨迹。NAVHARD 的 2,956 条跨帧边由当前输入中的上一帧标识确定，并校验同日志及正向时间差。选轨序列先持久化，再启动读取完整 metric cache 的官方评分。 [输入与历史链接核验](records/inertial-input-parity.json)

主种子下两组共 20 轮完成双评分验收。G5 仍选 E10，PDMS 94.2846，单阶段 ePDMS 94.7811（同轮 +1.1328）。G2+v2 仍选 E9，PDMS 94.1519，单阶段 ePDMS 95.0047（同轮 +0.8739）。按最初的条件，两组均保持原最佳轮。 [逐轮成绩](records/inertial-navtest-scorecard-20261122.csv) · [选权重回执](records/inertial-best.json) · [初次判断回执](records/inertial-cross-initial-decision.json)

按后续指令，两组最佳权重均使用 `20261122` 重跑惯性版的 NAVHARD、NavSafe、HUGSIM 和 AlpaSim，共八个单节点 16 卡任务。NAVHARD 重新生成所有候选，按当前观测中的历史帧链接依次选轨，再用官方两阶段评分。三个闭环基准在各自的会话中只延续本模型实际发出的上一条计划，并沿用本批原闭环测评配置。AlpaSim 使用团队盘 `6/2/3` 配置及当前可观测位姿，按模拟器已经记录的本会话选轨对象匹配上一次 rollout。各任务依赖本基准真实单卡冒烟回执，沿用四台准入节点。 [正式队列](records/inertial-cross-submission.json) · [监控](records/inertial-cross-watch.json)

按用户指定的调度顺序，待领取任务优先级为 AlpaSim 0、新版 nCoC E7 的 NavSafe 1、HUGSIM 2、NAVHARD 3 或 4。节点按就绪任务领取，各基准可以重叠运行。原始 2 Edge NavSafe 保持原有优先级。 [调度回执](records/benchmark-priority-order.json)

按后续指令，终止在途的三项 NavSafe，并撤下待领取的新版 nCoC E7 NavSafe。已完成的正式 NavSafe 成绩保留，终止任务中的部分场景保存在原目录。 [撤下与终止回执](records/navsafe-withdrawal.json)

### 同节点 CPU 并行

四台节点的短窗口 CPU 采样显示有余量。保留正在运行的独占任务，将尚未领取的 GPU 补评任务改为允许同机纯 CPU 作业。惯性重排每项分配 12 核，GPU 任务保留原配额，四台准入节点及各项科学输入沿用本计划。 [采样回执](records/benchmark-cpu-sampling.json) · [队列切换](records/benchmark-cpu-co-scheduling.json)

### 全批验收

四组完成 40 轮主种子 NAVTEST 双评分，固定检查点的 16 项三种子补测全部验收。两组惯性重排共 20 轮双评分完成，主种子 NAVHARD、HUGSIM 和 AlpaSim 均完成同权重对照。按用户指令终止的三项 NavSafe 保留部分可复核场景。 [正式报告](../doc/work-output/1214-batch2-edge-navsim-drivor/report.html) · [汇总回执](records/main-results.json)

### 64 候选的 NAVTEST Oracle

GA1 用 E10 的候选池计算 PDMS，GA2 和 GA2-EC 共用 E9 的候选池计算 ePDMS。两池均为主种子 `20261122`，覆盖 12,146 场、每场 64 条候选。逐候选使用官方仿真与评分分项，进度项按官方单候选规则对齐参考轨迹。PDMS 逐场取最高分。ePDMS 使用官方相邻帧映射与两帧扩展舒适性，动态规划得到全链总分最高的候选序列。汇报实际选轨分、Oracle 分与差值。

两项全候选评分各使用 72 个 CPU 进程。优先在两台仍有 CPU 配额且支持同机加单的准入节点启动，正式训练的两台节点继续各自的独占任务。ePDMS 汇总核对历史实际选轨与惯性重排成绩，再将结果写入预实验报告。 [队列回执](records/oracle-submission.json) · [动态规划核验](runs/navtest-oracle/dp-smoke.json)

两份候选池均完成 777,344 条候选评分。GA1 的 PDMS Oracle 为 98.3062，距实际选轨 3.1836 分。GA2 和 GA2-EC 的共同 ePDMS Oracle 为 97.8430，两组距上限分别为 3.7123 和 2.8384 分。全量重算还复现了三组原始报告的实际选轨分。 [预实验报告](../doc/work-output/1214-batch2-edge-navsim-drivor/report.html#oracle) · [验收与逐场明细](runs/navtest-oracle/accepted.json)
