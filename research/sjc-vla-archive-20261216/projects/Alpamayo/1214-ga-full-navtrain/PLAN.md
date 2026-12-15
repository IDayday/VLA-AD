# GA1、GA2 与 GA2-EC 的完整 NAVTRAIN 正式实验

**执行已获准。** 两个独立训练任务产出 GA1 和 GA2。GA2-EC 在 GA2 的候选上做因果惯性重排。三组均用主种子完成六项评测。

## 训练数据与基模

本次按用户确认使用 [NAVSIM v2.2 官方 navtrain.yaml](../../ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml) 的全部 **103,288 个唯一场景**。以[官方日志名单](../../ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/planning/script/config/training/default_train_val_test_log_split.yaml)核对各自来源。官方训练部分 85,109 场和验证部分 18,179 场全部参与梯度更新，本次没有独立 NAVVAL。后续任务统一遵循[项目数据约定](../AGENTS.md#资产与测评)。

| 核对对象 | 官方训练部分 | 官方验证部分 | 总数 |
| --- | ---: | ---: | ---: |
| 本次 GA1 与 GA2 各自每轮的目标覆盖 | 85,109 | 18,179 | 103,288 |
| base（nCOC）E7 的历史 SFT | 83,521 | 17,872 | 101,393 |
| 六组预实验所用的动作头训练集 | 70,763 | 13,462 | 84,225 |

沿用 [base（nCOC）E7 的 checkpoint-11095](../1210-edge-navsim-llm-only/stage7/extension/formal/train/checkpoint-11095/)。历史 SFT 覆盖按[基模数据回执](../1210-edge-navsim-llm-only/stage7/records/data.json)绑定的两份索引与官方日志名单交叉核对。预实验训练集来源见[旧训练入口](../1214-batch2-edge-navsim-drivor/code/assets.py)。两个任务都从 E7 加载 VLM，各自新建语言 LoRA、自车编码器、生成器、评分器、优化器及学习率调度器。

### 全量验收

1. 直接从官方名单确定训练成员。按 token 对齐原始日志、帧索引和传感器文件。已核对官方训练池与 [NAVTEST](../../ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml) 的 12,146 个 token 交集为零。正式运行前再次逐项比对集合。NAVTRAIN token 升序、每行一条、含末尾换行的 UTF-8 文本 SHA-256 为 `5614a8a32a7030bda7cc71696e085f59116df442ba6c0b2604bb0649fea7f083`。
2. 相对预实验补齐 19,063 场。依照[官方场景加载](../../ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/common/dataloader.py)读取历史四帧和自车状态，用未来 8 个位姿作 4 秒轨迹监督。旧 SFT 的 6.4 秒窗口筛选曾排除 1,895 场，逐场按当前任务所需输入和目标复核。对两组使用同一份训练清单，验证标准和加速加载路径的输入一致性。
3. 逐 token 验证图像、标定、历史位姿、导航、轨迹、v1 与 v2 在线评分缓存和进度归一化数据。缺件先从官方源补建并复验。遇到无法恢复的缺项，列出 token、原因和影响，待解决后再放行正式训练。禁止静默删样、替换样本或以旧清单回退。
4. 预实验的 GD1、GA1、GD2、GA2、GD2-EC、GA2-EC 统一归档为预实验成绩。正式任务使用独立任务 ID、路径、清单指纹和验收回执。候选、选权重和评测均追溯至本次新检查点。

## 两条训练线

| 配置 | 评分器 | NAVTEST 选权重主指标 |
| --- | --- | --- |
| GA1 | DrivoR v1 六分项 | v1 PDMS |
| GA2 | v2.2 八分项 | v2 单阶段 ePDMS |
| GA2-EC | GA2 同轮候选与预测分加 EC 重排 | 重排后 v2 单阶段 ePDMS |

两条训练线沿用[预实验模型](../1214-batch2-edge-navsim-drivor/code/model.py)和[训练配方](../1214-batch2-edge-navsim-drivor/code/train.py)。冻结视觉编码器、视觉投影和语言骨干原参数。语言 LoRA 的秩为 32，V 覆盖全部 28 层，Q 覆盖前 27 层。四层动作解码器依次读取第 7、14、21、28 层 KV，生成和评分各自学习 Query。每场生成 64 条候选，评分器用本次前向候选及在线仿真分监督。评分器输入的轨迹坐标截断梯度，两项损失均更新本组语言 LoRA。

- **训练种子统一为 2，与预实验相同。** 对齐 Python、NumPy、PyTorch、分布式采样器和各卡随机数规则。两组使用同一场景顺序和同形模块初值。记录初值与每轮采样顺序指纹，断点恢复同时恢复各卡随机状态。
- 各组单节点 16 卡，训练 10 轮，全局批量 64。AdamW，LoRA 学习率 `5e-5`，动作头学习率 `2e-4`，权重衰减 `0.01`，前 10% 步数预热后余弦衰减。每节点 64 路 CPU 流水线评分，检查 GPU 等待评分的耗时。
- 每轮 1,613 个完整批次和 56 个有效样本的尾批，共 **1,614 步**，每组 **16,140 步**。分布式尾批如需补位，屏蔽补位损失并按全局有效样本数归一化。逐轮核对 103,288 个唯一有效 token。调度、冒烟、断点恢复、进度与[选权重校验](../1214-batch2-edge-navsim-drivor/benchmarks/select_checkpoint.py)全部由新清单推导步数。

## 六项评测

评测只用主种子 **20261122**。每轮可恢复检查点验收完成后立即放行该轮 NAVTEST。每卡四路推理与 32 路 CPU 评分并行，同一条获选轨迹同时计算 v1 和 v2，双评分齐全后发布。GA2 每轮保存全部 64 条候选和预测分，供 GA2-EC 逐轮独立选轨与评分。两条训练线共 20 次全量推理，产出三组各十轮、共 30 份双评分。

沿用[预实验的逐轮重排与选权重规则](../1214-batch2-edge-navsim-drivor/inertial/watch_inertial.py)。GA2-EC 在每条日志中按时间递推，只用当前可见自车状态、时间、模型候选、预测分与本次运行上一帧获选的计划。首帧或历史失效时按原分选择。EC 通过的候选保留原分，其余乘 0.01。完成选轨后才计算评测奖励。闭环历史按场景隔离。

三组分别从十轮中按上表主指标选出一份权重，并列时先比较另一项，再取较早轮次。GA2-EC 可以选中与 GA2 不同的轮次。报告明示 NAVTEST 参与选模，另列同轮 GA2 与 GA2-EC 的 NAVTEST 差值。后续评测各自使用入选权重与选轨策略，共产出 12 份跨基准评测结果。AlpaSim 最初从三组撤销，有空闲节点后按用户指示恢复。 [撤销回执](records/alpasim-withdrawal.json) · [GA1 补评提交](records/ga1-alpasim-submission.json) · [GA2 与 GA2-EC 补评提交](records/ga2-alpasim-submission.json)

三组 AlpaSim 均采用各自入选权重和主种子 20261122，调用团队盘单模型加速入口。使用每卡 `6/2/3` 布局，完整覆盖 eval875，并报告 Scene Score 和责任事故间距（km）。

GA2 的 AlpaSim 按指示迁到 `dlcvy04jvbvkwf4k`。迁移时保留 672 个已提交回合，新节点补评剩余 203 场。两个节点的回合按 eval875 清单合并，使用同一版官方评估器全量汇总。 [迁移回执](records/ga2-alpasim-migration-execution.json)

GA2 与 GA2-EC 的入选权重哈希相同时，NAVHARD 的 64 条候选及基础评分只生成一次。GA2 按原分选轨，GA2-EC 经独立的 CPU 重排再选轨，两组各自提交官方两阶段评分。复用时逐项核验权重、主种子、场景清单和候选分片哈希。权重哈希不同时分别生成候选。HUGSIM 与 NavSafe 分别推进各自闭环，按各自实际轨迹获取后续观测。

| 评测 | 范围与协议 | 主表字段 |
| --- | --- | --- |
| NAVTEST v1 | 12,146 场，v1.1 | PDMS |
| NAVTEST v2 | 同一批预测，v2.2 单阶段，完整汇总相邻帧 | ePDMS |
| NAVHARD | 5,912 场，225 个官方配对组，v2.2 两阶段 | 两阶段 ePDMS（阶段 1 / 2） |
| HUGSIM | 团队 fast4，436 场，航向修正，取消 iLQR 墙钟截断 | HD-Score / PDMS |
| AlpaSim | [团队单模型加速版](/mnt/data/alpasim/0.197.0-ppu22/single-eval/README.md)，875 场，单卡 6/2/3 | Scene Score / 责任事故间距（km） |
| NavSafe | [团队通用 fast 入口](/mnt/data/NavSafe/eval-3ff667e-ppu22-generic/README.md)，280 场，单卡 4/4/1，启用 Harmonizer 与新版让行豁免 | 驾驶分 / 成功率 |

## 执行与交付

执行获准后先验收数据，再做 DSW 单卡和单节点 16 卡冒烟。覆盖两组梯度、在线评分、尾批、断点恢复、双评分和 EC 历史隔离。用公共计算池提交两条独立单节点任务，按当时授权名单复核节点。启动后 5～10 分钟检查吞吐、评分等待、显存和覆盖，使用公共监控跟踪训练及评测至验收。

主表前两行是原始 Alpamayo 2 Edge 和新版 nCOC E7 的同主种子基线，随后列出 GA1、GA2 和 GA2-EC。HTML 主表仅标红各列最高主指标，NAVHARD 按两阶段总分，HUGSIM 按 HD-Score，AlpaSim 按 Scene Score，NavSafe 按 DS。发布逐轮成绩、选权重回执、评测覆盖和新检查点指纹。正式结果写入本任务的 HTML 报告与成绩 CSV。旧六组只在预实验记录中引用。

### 提交记录

官方训练清单覆盖 1,192 条日志的 103,288 场，所需相机路径、轨迹和两版已有评分缓存均齐全。原始采样存在 944 次超出 0.4～0.6 秒的窗口内帧间隔记录，相邻场景的窗口可重复统计同一间隔。输入和目标沿用官方场景加载的帧顺序与标称 0.5 秒采样间隔。单卡训练从新增场景取样，两组均通过梯度和在线标签检查。 [数据验收](records/data-accepted.json) · [GA1 单卡](runs/dsw-g2/accepted.json) · [GA2 单卡](runs/dsw-g2v2/accepted.json)

两台空闲节点分别领取 16 卡冒烟。训练任务依赖对应的冒烟回执，各轮 NAVTEST 依赖新训练检查点，GA2-EC 依赖同轮 GA2 的预测和双评分。三个选权重任务在各自十轮验收后登记 NAVHARD、HUGSIM 和 NavSafe，先验收选中权重的实景冒烟，再运行完整基准。三组 AlpaSim 补评沿用实景冒烟的验收流程，正式报告依赖 12 份跨基准回执。 [节点准入](records/admission.json) · [提交记录](records/submission.json)

逐轮 GA2-EC 重排使用公共队列的空余 CPU。其优先级为 1，NAVTEST 推理为 2。已有 GPU 任务继续运行，独占节点依照公共池规则接单。 [队列调整回执](records/ec-cpu-priority.json)

两组均通过 12 步的单节点 16 卡冒烟并启动正式训练。首次检查时 GA1 完成 103 步，GA2 完成 60 步，训练清单和种子一致，187 个同名可训练参数的初值指纹一致。单卡 NAVTEST 的 8 场双评分和新训练样本的 6 场加速加载一致性均通过。NAVHARD 已用 12 个真实场景验证 GA2 生成候选、GA2-EC 只在 CPU 上复用候选以及两组分别完成官方评分。 [启动回执](records/launch-check.json) · [同权重复用回执](runs/navhard-ec-probe/accepted.json)
