# LoopVLA 第二批实验 · Alpamayo 2 Super NAVSIM

第一阶段已完成团队资产复核、全量标注输入清点和 DSW 单卡验证。全量清单覆盖官方 `navtrain` 的 103,288 条，沿用项目按采集 session 划分的 TRAIN 85,813 条和 TUNE 17,475 条。

## 输入与标注口径

- 权重只读引用 `/mnt/LLM_weight/alpamayo2`。配置声明 `Alpamayo2Super`，模型卡为 34B。记录模型 revision、分片和配置指纹。实现采用 [NVlabs/alpamayo2](https://github.com/NVlabs/alpamayo2) 的 `auto_labeling` 模板和 JSON 解析。
- 以 [官方 navtrain scene filter](configs/navtrain-official.yaml) 核对 [本地切分清单](../../ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json) 的 token 集合。每条标注关联原始 token、采集 session、日志和帧序号。标注输入范围为 TRAIN 和 TUNE。
- 观察输入用 NAVSIM 的 4 帧公开历史，使用同步帧时间戳，约 2 Hz。六个模型槽映射为 `L0/F0/R0/L2/R2/F0中心长焦裁剪`，图像以 588 × 336 送入官方处理器，保存原始图像路径和时间。保持 Super 原生 10 Hz 自车历史与 6.4 秒真实未来轨迹格式。先使用有连续测量的 NAVSIM 原始自车位姿，再查匹配 token 的 nuPlan 位姿。历史起点容许最多 2 毫秒的同步误差。缺失场景留在全量分母并单独登记，未来轨迹只使用实测位姿。未来相机画面不进入模型。
- 四个字段为关键场景要素分析、自车运动分析、轨迹分析及因果链。保存原始模型文本和结构化字段。官方采样配置 `top_p=0.98`、`temperature=0.6`、最多 1024 个新 token，以样本 token 派生种子，失败重试用固定的派生序列。输出是教师模型推断，结构验收和人工语义核查分别记账。

## 执行与验收

1. 冻结完整清单和模型身份，核对训练与验证的去重、原始图像和真实未来轨迹覆盖。按场景单独提供轨迹窗口缺失清单。
2. DSW 单卡以 BF16 与 SDPA 对真实 TRAIN 与 TUNE 样本生成 CoC，检查输入时间、逐 token 对齐、四个文本字段、输出数量、显存和单场景耗时。权重与基础 PPU 依赖只读复用。Transformers 4.57.6、Tokenizers 0.22.2、Hugging Face Hub 0.36.0 安装在任务包内。
3. 用 Super 单独跑一轮 NAVTEST 小样本规划分。固定六个不同采集 session 的相邻场景对，主场景左转、直行、右转各两个。每个场景用种子 20261121 生成一条轨迹，模型仅接收历史观测与导航。用相同预测计算 v1.1 PDMS 和 v2.2 ePDMS，主表使用含真实相邻场景的六个主场景。样本定义、轨迹与评分独立保存。
4. 单卡验证归档至 `doc/work-output/1207-batch2-super-navsim-labeling/report.html`。报告将输入覆盖和模型输出覆盖分别列出。

## 全量 NAVTEST 单卡规划评测

按用户补充指令，在 DSW 单卡对 **NAVTEST 的 12,146 个场景**执行一轮 Super 规划评测。固定主种子 **20261121**，沿用本任务的单卡探针及 [Alpamayo NAVSIM 首选种子](../../Alpamayo/1127-batch4-edge-navsim-posttraining/selection/README.md)。冻结与探针一致的六槽相机映射、实测位姿历史、语言提示和单轨迹采样。对 NAVSIM 的第四个无方向指令值沿用已有适配约定 `Continue straight`，登记实测覆盖。GPU 常驻一个模型进程，每场景原子保存一条轨迹。CPU 分别读取同一份预测运行 v1.1 PDMS 和 v2.2 单阶段 ePDMS，v2 在完整切分上聚合跨帧舒适度。

使用 `work/navtest-s20261121/` 保存清单、轨迹、失败记录和阶段回执，可按已落盘的场景接续。启动后核验真实预测和评分。成绩验收后归入本实验原报告。

### 单卡并发校验

在已有预测处接续同一次运行。用相同输入、种子和官方采样方式对照串行、单模型两样本批处理和 CPU 预取。两样本试验保留各场景独立的随机数序列。复算逐场景轨迹、PDMS、ePDMS 及分项，只有轨迹和双评分一致且吞吐实测改善的候选才接续正式推理。CPU 单独测试一进程 v1 和两进程 v2 的方案，按其在流水线中的实际积压决定是否替换当前配置。凭据归 `work/navtest-s20261121/concurrency-check/`。

实测后采用单模型、逐场景 GPU 推理与下一场景 CPU 预取，保留 v1 和 v2 各一个后台 CPU 评分进程。选择依据见 [配对计时及轨迹](work/navtest-s20261121/concurrency-check/gpu.json)、[配置验收](work/navtest-s20261121/concurrency-check/accepted.json) 和 [稳定吞吐快照](work/navtest-s20261121/concurrency-check/steady-estimate.json)。本次 DSW 临时前台监控仅在异常或双评分与报告均完成时返回，退出时清理脚本。终验核对三路场景覆盖、种子、逐场景均值及报告。

### 22:30 迁移至公共计算池

按用户指令，于北京时间 **2026-12-07 22:30** 停止 DSW GPU 推理，保留已完整落盘的场景。将余下 token 按冻结清单顺序交错均分为三个分片。在公共主计算池提交三个 16 卡任务，优先级 **100**，低于第一批当前任务。允许使用已绑定的 `dlcjguzuzzb9f98u`、`dlc11yqzgrwk2fdt`、`dlcxixhcbhkobgqd`，由公共队列按就绪状态动态领取。

每卡一个 BF16 常驻模型，沿用源种子和 CPU 预取。每个节点的 16 个进程各用一条 DSW 参考场景验证迁移一致性，全部通过后发布正式轨迹。DSW 继续评分，复用已提交检查点。在公共 `pool watch` 中监控三个分片，以全量 token、固定种子和双评分验收合并结果。交接清单、提交回执和启动后一轮复核归 `work/navtest-s20261121/dlc-handover/`。

### 主种子推理 CoC 归档与质量评估

本轮只执行 NAVTEST `20261121`。逐 token 原样保留规划模型自行生成的 CoC，并从最终轨迹文件导出 JSONL。统计文本覆盖、因果措辞、可明确识别的动作及未判定比例。对明确动作分别检查同一次预测轨迹和真实轨迹的前 4 秒，记录一致、冲突和信息不足的场景。NAVSIM 位姿断档时，查原始 nuPlan 数据库的同 token、同时间戳实测位姿。仍缺的场景单列清单。真实未来仅用于质量核查。

按动作检查的一致、冲突、未判定分层抽取至多 24 个场景，用实际多相机历史图和日志检查因果理由，保留可得到佐证、存在反证和证据不足的逐案例记录。分层复核用于定位质量问题。完整场景的文本归档与质量结果存到 `work/navtest-s20261121/annotation-quality/`。TRAIN/TUNE 全量标注不在本轮执行范围。

## 第二阶段 · NAVTRAIN 轨迹 SFT

本阶段用 NVIDIA 官方 SFT 适配 NAVSIM。先在 16 PPU 上尝试 Stage 1，工程验收通过后训练 VLM 并在 TUNE 上选模。Stage 2 从选中的 VLM 开始。Stage 1 工程尝试失败时，归档失败原因，Stage 2 直接从发布权重开始。实施前固定公开配方及其推理依赖版本。 [NVIDIA 官方 SFT 配方](https://github.com/NVlabs/alpamayo-recipes/blob/f8528d43ed1433b9a4d09d547facfe371f1ed527/recipes/alpamayo2_sft/README.md)

### 数据与评价

- 只从 NAVTRAIN 的 TRAIN 切分取优化样本。85,813 条中，85,699 条具备六槽相机历史和真实 6.4 秒未来位姿，其中 48,097 条来自 NAVSIM 连续位姿、37,602 条由 nuPlan 原始实测位姿补齐。114 条缺失场景单独登记。复用第一阶段按场景的时间戳、坐标变换及 10 Hz 位姿输入，训练监督使用 64 个真实未来位姿。 [输入覆盖回执](work/input/summary.json) · [缺失清单](records/missing-future-poses.json)
- 保持已验收的六槽相机映射、四帧历史、导航提示及处理器。公开配方的示例数据来自 PAI，NAVSIM 适配需验证样本键、相机时序、坐标、未来标签掩码及推理时的条件前缀。训练目标为轨迹，CoC 归档继续作为分析材料。
- TUNE 17,475 条独立留作验证与选模，参数更新仅使用 TRAIN。TUNE 各档统一使用主种子 `20261121` 和同一套单轨迹评分。选模后按相同种子和评分口径复测 NAVTEST 的 12,146 个场景。冻结基线为 PDMS 60.59、ePDMS 57.82。保留逐场景成绩并报告配对差值。 [冻结基线](work/navtest-s20261121/ACCEPTED.json)

### 两阶段训练、选模与回退

- **Stage 1 工程尝试与训练。** 用真实六相机样本核对反向、优化器更新和检查点保存恢复。通过后冻结动作专家，用真值轨迹 token 的交叉熵更新 VLM，训练 1 个 epoch。四档检查点分别搭配同一个冻结动作专家，在完整 TUNE 上生成单轨迹并计算 ePDMS 和 PDMS。以 ePDMS 最高者作为 Stage 2 的 VLM 起点，ePDMS 同分比较 PDMS，两项均同分取较早的检查点。记录四档成绩和入选检查点的身份。
- **Stage 1 工程失败回退。** 若现有资源上的适配与可行修复仍无法完成 Stage 1，归档失败阶段、实际设备与软件版本、代码和配置、输入和复现步骤、报错日志、显存与梯度证据、已尝试的修复及归因。保留已产出证据，记录回退决定，跳过 Stage 1 及其选模，从原始 Super 发布权重进入 Stage 2。
- **Stage 2 训练轨迹头。** 正常分支加载 Stage 1 的 TUNE 最优 VLM，回退分支加载原始发布 VLM。两条分支都冻结 VLM，使用分离梯度的 KV 缓存和真实未来轨迹，只训练扩散动作专家。训练 1 个 epoch，用完整 TUNE 在四档中按同一规则选模，再用入选模型跑 NAVTEST。记录实际采用的分支和初始化权重。 [Stage 2 配置](https://github.com/NVlabs/alpamayo-recipes/blob/f8528d43ed1433b9a4d09d547facfe371f1ed527/recipes/alpamayo2_sft/configs/sft_stage2.yaml) · [官方训练实现](https://github.com/NVlabs/alpamayo-recipes/blob/f8528d43ed1433b9a4d09d547facfe371f1ed527/recipes/alpamayo2_sft/models/trainable_alpamayo2_super.py)
- **检查点。** 两个实际运行的训练阶段各遍历一次 85,699 个 TRAIN 场景，在 **0.25、0.50、0.75、1.00 epoch** 各保存一份可续训检查点。对应至少覆盖 21,425、42,850、64,275、85,699 个唯一场景，在达到门槛后的首个优化器更新边界保存，计入尾批，分布式补齐单独登记。按 1 epoch 的实际更新步数设置总步数和 warmup。

### 队列优先级

- **最高优先级**用于 Stage 1 和 Stage 2 的工程验收、正式训练与 TUNE 选模，包括 TUNE 推理、CPU 评分与选模汇总。Stage 1 成功时，Stage 2 在四档 TUNE 验收和选模完成后接续。Stage 1 工程失败时，失败归档完成即走 Stage 2 回退分支。
- **Stage 1 第三个检查点的单次调整。** 0.75 epoch 的三片 TUNE 推理与 CPU 评分按低优先级 `100` 排队，低于当时 Loop 实验的评价优先级 `-66` 和 `-64`。原任务在检查点通过前重新提交，选模仍等待四档全量 TUNE。 [队列变更回执](work/sft/records/vlm-q3-low-priority/receipt.json)
- **Stage 1 最后一轮 TUNE 的节点调整。** `dlcjguzuzzb9f98u` 和 `dlc11yqzgrwk2fdt` 当时交给其他任务。使用 `dlcxixhcbhkobgqd` 的 16 卡跑单片全量 TUNE，选模通过后自动接续动作头的工程验收和正式训练。 [节点分配记录](work/sft/records/expert-q4-three-nodes/node-assignment-before.json)
- **后续 TUNE 与 NAVTEST 流水评分。** 第一片推理有可读取的轨迹后即可启动独立 CPU 评分，PDMS 和 ePDMS 分别保留 4 和 8 个工作进程。提交回执用于读取推理任务清单，状态为 `SUBMITTED`。评分进程要等各片推理成功退出、轨迹覆盖和两版逐场景成绩齐全后出具验收回执。Stage 1 第四档沿当时的串行队列完成，动作头四档和最终 NAVTEST 使用流水线。 [队列变更回执](work/sft/records/expert-tune-pipeline/score-gate-correction/receipt.json)
- **普通优先级**用于最终 NAVTEST 推理和两版评分，在 Stage 2 的 TUNE 选模完成后提交。提交时按公共队列的实际优先级顺序映射最高档和普通档，已启动任务按公共池规则运行至结束。 [公共计算池操作手册](../../compute-pool/README.md)
- **三台节点恢复可用。** 动作头最后一轮 TUNE 停妥原单片推理和评分，验证并保留已落盘轨迹及已完成评分块，再由三个节点恢复为三片。最终 NAVTEST 同样由三片推理和一个流水评分任务完成。 [重分片与复用回执](work/sft/records/expert-q4-three-nodes/receipt.json)

### PPU 资源与验收

- DSW 的 PPU-ZW810E 实测 97,920 MiB（95.63 GiB）。本地 BF16 发布模型权重约 66.71 GiB，动作专家约 24 亿参数。按 BF16 梯度、FP32 Adam 状态与主权重全驻留估算，仅训动作专家也需约 98.2 GiB，且还有 KV、激活及工作区开销。单卡用于真实样本前向、损失核对和优化器卸载下的小步冒烟。
- 先验证一台 16 PPU 的 DLC，使用 ZeRO-3、每卡 micro-batch 1，Stage 1 保留梯度检查点。以本地权重的张量元素数估算，理想分片后 Stage 1 的权重、梯度和 Adam 状态约占 **31–35 GiB/卡**，Stage 2 约 **6–7 GiB/卡**。实际峰值还需要容纳前反向激活、参数聚合、通信缓冲及保存权重时的额外开销。真实六相机样本上验证两个阶段的反向、优化器更新、显存、吞吐、冻结参数指纹、权重保存和恢复。Stage 1 显存吃紧时先核验官方 CPU optimizer offload 配置。四份 Stage 1 完整续训检查点按约 1.7 TiB 估算，以冒烟落盘量修正。
- Stage 1 官方参考配置为 32 张 H100，Stage 2 为至少 16 张 H100。当前单节点 16 PPU 属于待验收的移植配置。Stage 1 若在现有资源上的分片和卸载尝试后仍无法完成，按上面的工程失败分支处理。公共队列的每项任务由单节点领取。 [官方硬件要求](https://github.com/NVlabs/alpamayo-recipes/blob/f8528d43ed1433b9a4d09d547facfe371f1ed527/recipes/alpamayo2_sft/README.md#requirements) · [官方卸载配置](https://github.com/NVlabs/alpamayo-recipes/blob/f8528d43ed1433b9a4d09d547facfe371f1ed527/recipes/alpamayo2_sft/configs/deepspeed/zero3_optimizer_offload.json) · [公共计算池操作手册](../../compute-pool/README.md)

## 第三阶段 · NAVTEST 官方 Auto-labeling 质量评估

- 在 DSW 单卡限时运行发布版 Alpamayo 2 Super 的 NVIDIA 官方 `auto_labeling` 文本任务。复用 NAVTEST 相机适配和真实历史位姿，条件轨迹使用实测 6.4 秒未来。输入缺失单列，模型收到截至 `t0` 的四帧相机上下文。归档四字段结构化输出、原文、条件和逐场景耗时。 [NVIDIA 自动标注说明](https://github.com/NVlabs/alpamayo2/blob/59776920bbd981f2c989213bba5ee8594e71ed1d/README.md#text-task-notebooks)
- 从主种子 `20261121` 已验收的 NAVTEST 结果中，按 Super 的规划评价及真实动作交叉抽样。覆盖高分、低分和中间组，以及左转、右转、停车或减速、直行或提速，优先包含不同安全指标触发类型。推理结果和抽样清单归 `work/navtest-official-autolabel/`。
- 推理期间从已生成的标注冻结首批分层与难例复核清单，其余已生成的标注也逐条核验。依据历史相机、可取得的未来复核画面、真实 6.4 秒轨迹和日志目标，验证动作、场景事实和因果依据。用已存的 Super 4 秒规划轨迹诊断困难场景。按真实轨迹一致性 40 分、画面事实 35 分、因果质量 20 分、四字段可用性 5 分给出综合分，记录逐样本结果和离线 CoC 蒸馏的建议门槛。分层诊断分数注明覆盖及适用范围。将每个生成场景的 Super 原始规划轨迹、规划 CoC、官方自动标注 CoC、判读和证据链接合并为按 token 查找的 JSONL。

## 第四阶段 · SFT 最优权重的 344 场景配对复评

- 冻结第三阶段 344 个 token、审阅顺序和输入，以两个 TUNE 最优检查点组合作为官方 Auto-labeling 的推理后端。保持原逐场景种子规则、实测 6.4 秒未来轨迹、相机输入及官方文本生成配置。保存输出原文、四字段和权重来源。
- 复评文本质量相对实测轨迹的变化。旧规划轨迹和规划 CoC 仅供查阅。该实验的未来轨迹由实测数据固定提供。
- 沿用第三阶段画面、真实轨迹和评分量表。四字段相同可复用可追溯的原判读，内容变化的有效标签逐条审阅。三次官方重试均格式失败的条目保存生成原文并计可用质量 0 分。归档分项、新旧差值、达标转移和可复核证据。结果归 `work/navtest-sft-paired/`，在同一批实验报告附第四阶段。

## 补充实验 · AutoVLA-D 和发布版 Super 的同场景 CoC 比较

采用 Alpamayo 项目 `1210-edge-navsim-llm-only` 中下载的 AutoVLA-D 原始 CoC。NAVTEST 无标签交集，在两个任务共同的 NAVTRAIN TRAIN 上抽取 300 个同 token 的样本，由 DSW 单卡用 NVIDIA 官方 Auto-labeling 和真实 6.4 秒未来生成 Super CoC。对比公开标签的解释和 Super 因果链，并对提前冻结的 36 个样本核验相机画面和真实轨迹。分别考察动作、场景事实、因果关系与风格。[抽样和验收计划](work/autovla-coc-comparison/PLAN.md) · [评分量表](work/autovla-coc-comparison/review-rubric.md)

DSW 已完成 300 条，覆盖 300 个唯一 token，全部解析成功。36 条提前冻结的配对深审中，Super 84.6 分，AutoVLA-D 72.4 分。已归档各条原标签、实测轨迹、审阅证据和单卡断点续跑凭据。[正式报告](../doc/work-output/1207-batch2-super-navsim-labeling/report.html#autovla-d-super-coc) · [配对验收](work/autovla-coc-comparison/review-accepted.json)

扩样独立完成 300 条，合计 600 个不同 TRAIN token，600 条均可配对，首批产物与判读保留。72 条深审中 Super 为 83.1 分，AutoVLA-D 为 71.2 分。词数、字段覆盖和动作筛查重新用 600 条计算。[600 条正式汇总](../doc/work-output/1207-batch2-super-navsim-labeling/report.html#autovla-d-super-coc-600) · [合并验收](work/autovla-coc-comparison/comparison-600.json)

## 补充实验 · DSW 单卡标注共同 TRAIN 全量

按用户要求扩展同场景 CoC 任务。对两项目共同的 84,225 条训练样本沿用发布版 Super 与实测 6.4 秒未来。先复用已验收的对应标签，其余交给同一 DSW 单卡并用脚本监督。输入缺失单独登记。保存逐条 CoC、原文和执行凭据，完成后做全量覆盖验收。 [执行计划](work/train-full-autolabel/PLAN.md)

### 公共计算池续跑

DSW 暂停时，301 个小批次已保存 2,401 条，连同此前复用的 603 条共 3,004 条。校验暂停清单与小批次哈希后，将余下 81,221 条拆为 27,074、27,074、27,073 条。每片申请 16 卡，由公共计算池节点按队列动态领取。每卡一个发布版 Super 实例，沿用冻结的官方自动标注协议和逐 token 种子。加载后复跑一条 DSW 实测输入，核对结构化标签、原始 CoC、条件与种子，再写入本卡的独立断点。全量结束后核对任务回执和 token 覆盖，合并逐条标签并单列失败。 [续跑清单](work/train-full-autolabel/dlc-handover/checkpoint.json)

## 补充实验 · TUNE 全量自动标注

沿用共同 TRAIN 已验收的发布版 Super、BF16/SDPA、官方 Auto-labeling 和 CPU 单样本预取。范围为冻结 TUNE 的 17,475 个场景。39 条缺实测 6.4 秒未来的场景单列，经校验的正式 DSW 冒烟标签可复用。其余样本按日志和帧序分三片，每片申请 16 卡，由公共队列节点动态领取。每张卡复跑已验收参考样本，按小批原子提交原文、结构化 CoC、逐场景种子与实测条件。使用公共池进度和心跳前台值守，完成后核对冻结清单、有效标签、生成失败和缺失输入的互斥覆盖，归档 TUNE 逐条标签与回执。 [冻结清单与结果](work/tune-full-autolabel/)

## 团队资产 · 官方 NAVTRAIN 训练与验证标注

使用 NAVSIM devkit 的 `navtrain` 场景过滤与 `train_logs`、`val_logs` 固定日志名单，冻结官方训练 85,109 条及验证 18,179 条。按 token 复用 101,647 条已验收 Super 标注并更新归属。1488 条补跑样本组成公共池的一项 16 卡任务，其中 1,474 条是此前范围外、具备真实 6.4 秒未来的样本，14 条是历史生成失败。新样本沿用逐 token 种子，历史失败追加三个确定性种子。沿用发布权重、官方模板、BF16/SDPA 及 CPU 预取。153 条缺实测未来的输入登记在最终例外清单。

每卡以原验收参考样本复跑核对，再原子提交小批结果。前台值守至任务退出、覆盖验收和发布完成。团队目录发布 AutoVLA-D 原文件、Super 官方 train/val 的逐条 CoC、覆盖验收与例外清单及一份 README。AutoVLA-D 原入口软链回团队文件，Super 历史归档留项目。运行代码、过程日志和中间文件归本任务。 [补跑与发布记录](work/official-navtrain-autolabel/)
