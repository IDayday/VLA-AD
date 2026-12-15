# Alpamayo 2 Edge · 冻结视觉分支的 NAVSIM 联合训练与 CoC 对照

**[第七阶段 · 全量真实 NAVTRAIN 的 nCoC 基线](#stage7) 已完成六轮训练与两轮续训。** 第 6 轮为默认交付基线。第 7 轮为续训候选，按现用三种子汇总为 88.2230 PDMS、88.2461 单阶段 ePDMS、36.2954 NAVHARD 两阶段 ePDMS。[正式三种子成绩](../doc/work-output/1210-edge-navsim-llm-only/report.html#navtrain-three-seeds)

后续三种子评测采用 `20261122`、`20261123`、`20261126`，主种子为 `20261122`。下文已完成的阶段以记录中的实际种子为准。[项目测评口径](../README.md#navsim-轨迹评测)

**[第六阶段 · 精选 65K](#stage6) 已完成。** 四轮训练和八项评价均已验收，未达到替换原 nCoC 基线的条件。[成绩汇总](stage6/records/adaptive-primary-results.json) · [失分复盘](../doc/work-output/1210-edge-navsim-llm-only/report.html#selected-diagnosis)

冻结视觉分支的 CoC 和无 CoC 各完成 **8 轮**，按 G2 同时解冻 ViT 和投影层的 CoC 组完成 **3 轮**后取消续训，保留可恢复检查点。三组每个已完成的检查点都已通过全量 NAVTEST。两组冻结视觉模型的第 4 轮补评已完成 NAVTEST、NAVHARD、HUGSIM 和 NavSafe，AlpaSim eval875 的[逐场结果](stage4/alpasim-handoff/complete-final/paired-scores.json)已[核验归档](stage4/records/alpasim-paired-20261121.json)。已验收结果汇总在同一份报告。[两组八轮配置](stage2/configs/fixed-epochs.json) · [G2 关停回执](stage3/records/complete.json) · [正式报告](../doc/work-output/1210-edge-navsim-llm-only/report.html)

## 训练配置

两组冻结视觉模型从 NVIDIA 原始 2 Edge 权重起跑，训练 `vlm.model.language_model`、`vlm.lm_head` 和 `expert`（含动作输入输出投影），冻结 ViT `vlm.model.visual` 和视觉投影层 `vlm.model.projector`。输入为真实图像和导航。G2-CoC 复用第 4 批 g2 的视觉解冻范围。与本任务冻结视觉 CoC 组作同轮对照时，分差包含学习率调度差异。[第四批方案](../1127-batch4-edge-navsim-posttraining/PLAN.md) · [g2 第 5 步](../1127-batch4-edge-navsim-posttraining/runs/g2-r2/update-5.json)

- 复用第 4 批 g2 的原版联合 SFT 前向。LLM 在真实未来轨迹的离散 token 上算交叉熵，动作专家用真实连续轨迹做 flow matching。专家从 `future_start` 截止的 VLM KV 取条件，KV 做 `detach()`，专家损失的梯度不会回传到 VLM。沿用官方 `max_grad_norm=1.0` 的全局裁剪；裁剪尺度会同时取决于 LLM 与专家梯度。继续用原图广角、前长焦裁剪和同一份 84,225 个 TRAIN 场景。[原版损失与 KV 实现](../1127-batch4-edge-navsim-posttraining/vendor/alpamayo-recipes-622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2edge_sft/models/sft.py) · [训练清单](../1127-batch4-edge-navsim-posttraining/work/index/summary.json)
- 冻结视觉两组各完成 10,536 个优化步。16 卡 DDP、每卡 batch 1、累计 4，等效 batch 64。训练种子与数据种子 42。FP32 参数、BF16 混合计算，AdamW，语言侧 `3.5e-6`、专家 `1.4e-5`。每轮保存完整检查点供评测和下一轮恢复，保留优化器、调度器及各 rank 随机状态。

## 验收与评测

1. DSW 单卡用真实数据验证一次独立动作损失反传和短训练。确认动作损失只产生专家梯度，语言和专家参数均实际更新，冻结参数无梯度、未进入优化器。用存档重载模型，校验冻结权重逐张量完全一致，并跑一个小批 NAVTEST 轨迹和双评分入口。
2. 单卡通过后，向已有绑定的原 DLC worker 提交独占 16 卡任务，等此前任务完成再由 worker 领取。新增节点按下文验收后加入公共池。训练起步记录梯度和优化器审计，逐轮保存并逐张量校验冻结权重。每项长流程保留进度和结果回执。[DSW-DLC 工作流](../../DSW-DLC工作流.md)
3. 每轮检查点验收后自动解锁全量 NAVTEST 评测，覆盖 12,146 个场景，采用第 4 批主种子 `20261121`。每场景只生成一条轨迹，两套评分使用同一条轨迹，报告 v1 PDMS 与 v2 单阶段 ePDMS。无 CoC 导航直出，两组 CoC 采用原生解释后规划。两组冻结视觉模型各汇报八轮。[评测清单指纹](../1127-batch4-edge-navsim-posttraining/selection/index/accepted.json)
4. 正式 NAVTEST 固定每卡 4 个常驻推理进程，共 64 路。v1 和 v2 各设 16 个 CPU 评分进程，共 32 路，在轨迹块落盘后并行打分。每轮核对两版评分的场景覆盖、进程配置和推理评分重叠记录。DSW 使用公共计算池的前台 `watch` 循环，按 60 秒读取指定节点和本任务进度。通过完成回执核对状态，故障恢复复用已验收的权重、轨迹及评分块。[监控入口](stage2/code/watch_lanes.py) · [前台监控记录](stage2/records/lanes-watch.log)

结果统一更新到正式报告，逐轮分数、覆盖、耗时、参数审计和公共队列凭据可从附录复核。两组 AlpaSim 正式结果验收后，在研究导航历史产出区增加入口。[正式报告](../doc/work-output/1210-edge-navsim-llm-only/report.html)

## 执行记录

- DSW 单卡通过。动作损失独立反传时，LLM 和 LM head 无梯度，动作专家有非零梯度。两步联合训练后语言侧和专家权重均已更新，保存权重中的 443 个视觉张量与原始权重加载值逐项一致。新权重重载后跑通了 3 个真实 NAVTEST 场景的单轨迹和两套评分。另完成一次跨 epoch 的优化器与学习率恢复测试。[DSW 验收回执](records/dsw-accepted.json)
- 首次提交使用节点 `dlc1eyurd7t0qa1g` 的已有绑定和节点本地准入标记，等待原任务运行完再领取。启动 `edge1210-frozen-vision-joint-a1` 后，审计误把 warmup 的零学习率首步当成必须更新的一步，rank 0 在分布式退出阶段等待，尚未写出训练检查点。核对进程归属后仅停止该实验的 `torchrun`，保留失败回执和调用栈。[节点核对](records/node-preflight.json) · [A1 失败记录](records/attempt-a1/pool-result.json) · [卡点调用栈](records/early-stacks.json)
- 修正权重更新审计，允许在 warmup 开始后确认真实更新，并把审计失败同步传给各 rank。用正式学习率调度在 DSW 重验，第 1 步学习率为 0，第 2 步三个模块均通过更新审计。以同一训练与评测配置重新提交 `edge1210-frozen-vision-joint-a2`。[复验日志](records/dsw-warmup-a2.log) · [A2 提交回执](records/queue.json)

## 第二阶段 · 加入 AutoVLA-D CoT 监督

新增一组保留 CoC 能力的 SFT。与第一阶段都从相同的原始 2 Edge 权重起跑，沿用相同 TRAIN 清单、基础学习率、全局裁剪、冻结范围和专家 `detach()` 路径。逐轮汇报 CoC 组的成绩及其与无 CoC 同轮成绩的差值。

1. 从 AutoVLA-D 官方发布下载原始 `cot.jsonl`，按 Drive 文件长度及 SHA-256 核验。以 NAVSIM sample token 对齐第 4 批 TRAIN。统计重复或冲突、无效记录、覆盖、TUNE 和 NAVTEST 的交集，训练装配时只允许 TRAIN token。AutoVLA-D 只提供解释标签，动作 token 和连续轨迹都从同一份本地真实未来位姿构造。[AutoVLA-D 发布](https://github.com/ShivaTeam/AutoVLA-D#release)
2. 使用 Alpamayo 2 Edge 官方导航加 CoC 的模板与完整 assistant 标签掩码。84,225 个 TRAIN 场景全部匹配可用标注，均用 CoC 文本加离散未来轨迹监督 LLM，沿用配方 text `0.2`、轨迹 `1.0` 的 token 权重。两组使用相同训练样本，每轮 1,317 个优化步。专家依旧在连续真实轨迹上做 flow matching。DSW 用匹配到的真实标注和历史图像复核 token 位置、损失、梯度隔离、冻结权重、原生 CoC 生成与轨迹导航直出。[标签验收](stage2/records/annotations-accepted.json)
3. 每个 epoch 保存权重后，在同一份全量 NAVTEST 12,146 场景上用主种子 `20261121` 计算 PDMS 和单阶段 ePDMS，每卡 4 个推理进程，合计 32 个 CPU 评分进程。正式成绩取原生 CoC 后规划的重评，每场景一条轨迹。固定留出样本另行核对 CoC 格式与轨迹有效性。
4. 用公共 DLC 节点等待器监控 `dlc19z22h7q4016k`、`dlc1jonuvfsbuhmc`。新增节点运行后核对云端 JobId、镜像、挂载、16 卡与心跳，再绑定公共计算池并跑真实接入验收。训练和全量评测各占用一个 16 卡节点，有空闲的第二台合格节点时可并行领取就绪任务。只有一台合格节点时，按下文优先级顺序执行。

### 节点交接顺序

按用户更新，无 CoC 版先继续到最近的正式检查点，即第 1 轮 `checkpoint-1317`。只暂扣其外层调度进程，使本轮训练子进程照常运行并完整保存。核对模型、optimizer、scheduler、训练状态和 16 个 rank 的 RNG 都已落盘，且训练进程已退出后，再结束旧调度任务、释放其池内占用并确认冻结权重。保留前台训练监控及检查点接续凭据。[暂停已设定](records/phase1-pause-armed.json)

CoC 评测优先级 1，CoC 训练优先级 2，原生 CoC 留出集诊断优先级 3。无 CoC 训练优先级 20，评测优先级 21。训练与评测分别入队，下一轮训练和本轮评测在检查点验收后自动解锁。只有一台合格且心跳正常的 16 卡节点时，CoC 完成训练及评测后放行无 CoC。合格节点达到两台时，无 CoC 可提前按低优先级使用空闲节点。如果之后只剩一台，等 CoC 完成后再领取新的低优先级任务，在途计算继续执行。[公共队列编排](stage2/code/dispatch.py) · [实时准入状态](stage2/records/plain-admission.json)

切换固定八轮预算时，保留两组已完成和运行中的前三轮。前三轮 CoC 按六轮余弦调度，无 CoC 按四轮余弦调度。从第 4 轮起，两组各自使用第 3 轮的完整检查点恢复，并以八轮预算计算后续学习率。第 8 轮后训练结束，NAVTEST 分数用于逐轮汇报。同轮成绩的差值包含前三轮调度差异。[第 4–8 轮入口](stage2/code/fixed_job.py) · [旧任务归档](stage2/records/superseded-adaptive-epochs/manifest.json)

无 CoC 第 1 轮已在第 1,317 步完成暂停，保留完整权重、AdamW 状态、调度器、训练进度和 16 份 RNG，冻结张量核验通过。CoC 第 1 轮在原 16 卡节点启动。`dlc1jonuvfsbuhmc` 验收通过后领取无 CoC 第 2 轮训练。[实际暂停回执](records/phase1-paused.json) · [新增节点验收](stage2/records/node-acceptance-dlc1jonuvfsbuhmc.json) · [CoC 单卡验收](stage2/records/dsw-accepted.json)

## 第三阶段 · 按 G2 解冻视觉分支的 AutoVLA-D CoT SFT

新增一组，原定训练四轮。最终完成 **3 轮**，用户随后取消续训。按用户确认，新增组从同一原始 2 Edge 权重起跑，沿用 G2 的原图广角和长焦裁剪，ViT 与视觉投影层均更新，两个模块的学习率倍率均为 `0.1`。[G2 正式参数审计](../1127-batch4-edge-navsim-posttraining/runs/g2-through-epoch-006/parameter-audit.json) · [新增组配置](stage3/protocol.json)

沿用 CoC 组的 84,225 个 TRAIN 场景、AutoVLA-D 文本监督、真实轨迹 token、连续轨迹动作损失和固定种子。保留 LLM 与动作专家联合更新、动作专家 KV 梯度隔离和全局裁剪 `1.0`。使用 16 卡 DDP、等效 batch 64 和四轮预算的余弦调度。前三轮均完成对应检查点的全量 NAVTEST，报告 PDMS 和单阶段 ePDMS。评测用原生导航加 CoC 提示，让模型先生成解释，再生成一条轨迹。复用每卡 4 个推理进程、合计 32 个 CPU 评分进程，以及下文的 256 token 预算与轨迹起始标记规则。

先在 DSW 单卡用真实样本核对 ViT 与投影层均有梯度且实际更新，以及动作损失只能更新动作专家。重载冒烟权重并跑通 NAVTEST 双评分。公共池任务在单卡验收和已有组的交接回执均就绪后自动解锁。CoC 与无 CoC 的现行任务优先级保持原配置，新增组评测优先级 4、训练 5、原生 CoC 诊断 6。[第三阶段编排](stage3/code/vit_dispatch.py)

无 CoC 第 8 轮 NAVTEST 先通过验收并解锁了第三阶段。用户确认视觉配置前，曾启动只解冻 ViT 的临时尝试。确认后在约第 730 步仅终止该训练，并归档八个未领取任务。正式的 G2 视觉配置使用新队列身份和输出目录，从发布权重重新起跑。[交接回执](stage3/records/group-ready.json) · [临时尝试与撤回回执](stage3/records/attempt-vit-only/manifest.json)

同时解冻 ViT 和投影层的配置已通过 DSW 两步训练、权重重载与三个真实 NAVTEST 场景的两套评分。正式第 1 轮在 `dlc1eyurd7t0qa1g` 启动，第 2 个优化步的 16 卡审计确认了两层及语言侧和专家探针的实际更新。[DSW 验收](stage3/records/dsw-vit-projector-accepted.json) · [16 卡起步审计](stage3/runs/g2/train/training-audit-01.json)

G2 组原先第 1 轮的轨迹直出分数已作废，沿用该轮权重开展重评。第 2–4 轮的旧评测定义在领取前撤回。正式报表采用已完成三轮的原生 CoC 后规划分数。第 1 轮权重已用新的推理接口通过 DSW 三场景双评分验收。[G2 新评测配置](stage3/native-eval.json) · [G2 重评单卡验收](stage3/records/dsw-native-epoch-01.json) · [旧成绩与撤回回执](stage3/records/superseded-anchored-navtest/manifest.json)

G2 第 2、3 轮逐个使用对应正式检查点，在 DSW 的三个真实 NAVTEST 场景检查原生 CoC 生成、自然到达轨迹起始标记和有效单条轨迹，并跑通两套评分。两轮均在同轮、同权重、同推理协议的验收通过后领取全量任务。[更换前的评测定义](stage3/records/superseded-for-checkpoint-generation-smoke/manifest.json)

按此前暂停续训的流程，G2-CoC 先完成当前第 3 轮。第 3,951 个优化步的模型权重、AdamW、学习率调度器、训练状态和 16 个 rank 的随机状态通过验收，并确认当前训练任务退出后，记录暂停回执。随后把从该检查点恢复的第 4 轮训练以公共池最低优先级重新入队。已撤回旧第 4 轮训练定义。[暂停已设定](stage3/records/paused-training-handoff/manifest.json)

第 3 轮训练进程已正常退出，第 3,951 步的完整状态验收通过。第 4 轮曾以公共池最低优先级 `1000` 重新入队。按用户最终要求，已在领取前撤回第 4 轮续训、全量 NAVTEST 和 TUNE 留出集诊断，并关闭自动续训。保留第 3,951 步模型、AdamW、学习率调度器、训练进度和 16 份随机状态，可按原四轮预算恢复。[暂停验收](stage3/records/paused-training-handoff/checkpoint-accepted.json) · [撤回回执](stage3/records/cancelled-epoch-04/manifest.json)

## 冻结视觉分支的 CoC 组正式重评

复用冻结视觉分支的 CoC 组第 1–8 轮检查点。在原生导航加 CoC 模板下，用真实历史图像、历史自车位姿和导航生成解释，再让动作专家使用该段生成的条件输出一条轨迹。复用 12,146 个 NAVTEST 场景、种子 `20261121` 和两套原评分器，保持每卡 4 个推理进程和总计 32 个 CPU 评分进程的流水线。生成文本和边界状态跟随场景输出留档。

`dlc1jonuvfsbuhmc` 已验收，当前无排队内科研任务，使用它完成八轮重评。每个检查点的指标均以本次重评为正式结果，旧导航直出分数仅作运行记录。无 CoC 和新增 G2 视觉配置的实验照常推进。正式比较注明冻结视觉 CoC 的推理模板变化。[节点准入](stage2/records/native-coc-eval-node.json)

沿用此前原生 CoC 核验的 256 token 预算。模型自然输出轨迹起始标记后直接进入动作专家。若到预算末步仍未出现该标记，在末步加入它，继续使用已生成的解释。逐场景统计非空文本、到达预算的次数及完整评分覆盖。DSW 单卡用第 8 轮权重通过 3 个真实 NAVTEST 场景的可重复生成和两套评分，并用 2 token 预算单独验证了边界补全后的轨迹输出。[重评单卡验收](stage2/native-navtest/records/dsw-epoch-08.json) · [边界验证](stage2/native-navtest/records/dsw-budget-close.json)

## 第四阶段 · 两组冻结视觉模型第 4 轮的补充评测

使用冻结视觉 CoC 与无 CoC 各自第 4 轮、第 5,268 步的完整检查点。CoC 使用原生解释后规划，无 CoC 沿用导航直出。每个场景或闭环规划步都只使用一条轨迹。

1. NAVTEST 沿用已有主种子 `20261121`，补齐 `20261122`、`20261123`。正式报告只列三种子的等权平均 PDMS 和单阶段 ePDMS，逐种子结果留档供复核。
2. NAVHARD 沿用原第 4 批的三种子口径，采用 5,912 个原始和合成场景、225 个官方配对组、反应式 IDM 两阶段 ePDMS，报告各阶段及总分。
3. HUGSIM 两组都用主种子 `20261121`，复用 436 个配置与 `corrected_heading_v1` 航向修正控制器。单节点 16 卡，每卡一个推理进程，同一张卡上的场景依次运行。报告 HD-Score 和场景覆盖。
4. NavSafe-∞ 两组都用主种子 `20261121`，使用官方 280 个场景及其编辑脚本、LQR 闭环和官方评分器。以团队 NuRec 26.10 PPU 提供画面和动态交通，关闭 Harmonizer。按重建相机标定为 Edge 渲染五路画面，远距前视由前视中心裁切。两组都在 DSW 完成原始和编辑场景的闭环评分，核对了服务端动态交通控制和编辑资产的实际插入。正式结果记录覆盖、平均 DS 和成功率。[数据核验](stage4/records/navsafe-inventory.json) · [单卡验收](stage4/records/navsafe-runtime.json)
5. 暂缓提交两组正式 AlpaSim，先交给另一线程验证并发和缓存优化。基准仍使用各自第 4 轮权重、主种子 `20261121`、固定 875 场景、录制导航及团队 AlpaSim 0.197.0 PPU 和同版 Evaluator。收到用户通知后核对优化版与原入口的结果及覆盖，再接收交付。报告 Scene Score 及责任事故距离。[团队运行时](/mnt/data/alpasim/0.197.0-ppu22/README.md)

AlpaSim 最终交接放在 `stage4/alpasim-handoff/`。`code/` 保存最终优化版本及启动配置，`baseline/` 和 `optimized/` 保存同场景的原始输出、评分与运行日志，`comparison.json` 记对照口径与结果。中间调试与缓存留在优化线程的任务目录。正式评测的场景、回放和官方评分保存在 `stage4/alpasim-handoff/complete-final/`，核验记录在 `stage4/records/`。

NavSafe-∞ 两组各跑完 280 个回合。CoC 的一个 V-8 场景提前离开可行驶区域且未抵达交叉口，官方评分规则排除该回合。验收逐场景证据后，在 DSW 仅做 CPU 汇总。正式记录同时保留各自有效分数和 279 个共同可评分场景的对照。[CoC 汇总](stage4/records/navsafe-coc-20261121.json) · [配对核验](stage4/records/navsafe-paired.json)

前四项补评维持更高优先级。G2-CoC 前三轮全量 NAVTEST 已完成。第 2、3 轮各自在同一检查点通过 CoC 生成验收后，以 `999` 的优先级领取。第 4 轮待评任务已随续训撤回。AlpaSim 以 20261121 完成 875 对评测。[核验脚本](stage4/code/verify_alpasim_pair.py)逐一匹配起点、回放编号和官方评分，并重算两项指标。[放行回执](stage4/records/g2-evaluation-admission.json) · [关停回执](stage3/records/complete.json)

`dlc19z22h7q4016k` 在第四阶段转入运行，通过共享挂载、16 卡通信和推理评分一致性验收后加入公共池。节点按队列优先级领取补评和续训任务。[第三节点验收](stage2/records/node-acceptance-dlc19z22h7q4016k.json)

## 第五阶段 · NAVSIM 与 SimScale 混合的三节点 nCoC SFT

新增一组冻结视觉 nCoC，从与原 nCoC 相同的 2 Edge 发布权重起跑，默认沿用 **8 轮**固定预算。冻结 ViT 和视觉投影层，联合更新 LLM、LM head 和动作专家。VLM 只接受轨迹监督，动作专家读取截至 `future_start` 的已 `detach()` VLM KV，联合梯度全局裁剪仍为 `1.0`。沿用原相机输入、导航、训练种子 42、AdamW、学习率和分模块倍率。模型继续按 **6.4 秒、64 步、每步 0.1 秒**推理。阶段代码、配置、清单、检查点与回执归 `stage5/`。[原 nCoC 配方](configs/joint.yaml) · [第五阶段训练入口](stage5/code/train.sh)

### 数据清单与隔离

- 按用户确认，以完整 NAVSIM NAVTRAIN 和 NAVVAL 为训练候选，分别对应项目绑定的 `TRAIN`（85,813）和 `TUNE`（17,475），验收通过的两部分都用于更新参数。旧 `window` 汇总排除了 TRAIN 1,588 条和 TUNE 307 条，其中也包括历史不足或断帧。重建时保留原有历史、图像、标定、导航和轨迹连续性检查，单列 6.4 秒合格、补回的 4 秒样本和各项排除原因，补回数量以新索引验收为准。[NAVSIM 切分绑定](../../ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json) · [旧 6.4 秒窗口规则](../1127-batch4-edge-navsim-posttraining/code/prepare.py#L31) · [旧索引汇总](../1127-batch4-edge-navsim-posttraining/work/index/summary.json)
- 完整 NAVSIM 样本沿用原 6.4 秒提取与插值。其余样本若从当前帧起仍有连续、完整的 4 秒观测，纳入 4 秒部分监督。位置沿用分段线性插值，航向沿用对齐符号并归一化的四元数线性插值，时间网格为 `0.1, …, 4.0` 秒。用实际记录包围插值目标，沿用原历史连续性门槛，禁止跨断点或靠插值器的端点钳位伪造 4 秒覆盖。[原插值和取样实现](../1127-batch4-edge-navsim-posttraining/code/navsim_data.py#L23)
- SimScale 从团队已解包的 PDM 和 recovery 两族候选读取。用合成清单、父 token 与原始日志索引交叉校验父日志和采集会话，以正式 NAVTEST 日志为排除集合。父源无法核实的样本留在排除清单，同时记录采集会话交集供隔离核对。用各合成样本自身的历史、相机、导航和连续 4 秒未来自车位姿构造监督。核对当前帧时间、历史相机路径和未来位姿连续性。两族可能共用派生 ID，样例已经看到同名但起点和未来不同。训练身份带上数据族和来源，对完全重复数据去重，保留不同的合成观测和轨迹。[团队资产索引](../../团队已有资产索引.md) · [SimScale 本地清单](/mnt/data/simscale/dataset/manifests/) · [NAVTEST 日志及会话清单](../1127-batch4-edge-navsim-posttraining/selection/index/TEST-scoring.json)
- NAVVAL 成绩只作为训练侧统计，正式对比使用独立 NAVTEST。全部合格样本进入各自训练池，按用户确认的 **NAVSIM∶SimScale-PDM∶SimScale-Recovery = 40∶40∶20** 混合。每轮按 PDM 真实候选数确定长度，记录各来源的有效采样数和有效监督步数。

### 4 秒部分监督

| 路径 | 4 秒样本 | 完整 6.4 秒样本 |
| --- | --- | --- |
| 动作标签 | 40 个真实插值位姿独立用 40 步版动作空间拟合加速度和曲率，沿用官方映射、尺度和正则参数。先拟合，后补齐到 64 步。 | 逐项沿用原有 64 步拟合及标签。 |
| Action Expert | 保持 64 步输入与输出。按每样本的有效掩码，仅用前 40 步算 Flow Matching Loss，分母取有效动作元素。有效动作在每层注意力都看不到后 24 步占位的 K/V。占位查询不进损失，保留可见提示 K/V 以避免全掩码行。 | 原 Flow Matching Loss、注意力与有效位置保持一致。 |
| VLM | 按原词表和顺序量化 40 步动作，共 80 个 token，再组装成 128 个位置。CE 只含前 80 个真实目标，后 48 个占位、`future_end` 和依赖未来结束的 EOS 不计损失。`future_start` 继续作为可见的预测上下文和专家 KV 截止位置。 | 128 个轨迹 token 和原配方中的边界监督保持一致。 |

动作专家和 VLM 使用同一段独立拟合的 40 步动作，避免 VLM tokenizer 内部再对补齐位姿做一次 64 步拟合。当前载入的配置中，两处动作空间均固定为 64 步，且专家使用非因果注意力，实施时在训练路径显式接入 40 步拟合与占位 K/V 掩码。每个样本的两支损失都按自身有效项归一化，再按样本并行归约，以延续原每卡单样本的权重语义。[当前模型配置](../public/models/Alpamayo2-Edge/config.json) · [原联合损失与专家掩码](../1127-batch4-edge-navsim-posttraining/vendor/alpamayo-recipes-622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2edge_sft/models/sft.py)

### 48 卡同步 DDP、验收与产出

1. 扩展本任务的 nCoC 启动器，继续调用 `alpamayo2edge_sft.train_hf`。暂定 rank 0、1、2 对应 `dlc1eyurd7t0qa1g`、`dlc1jonuvfsbuhmc`、`dlc19z22h7q4016k`，提交时核对实际 JobId 和 Pod，在公共池为每台绑定独占 16 PPU。三台都领取本次任务并核对 Pod、设备、数据挂载后，用本次实测可达的网卡、rank 0 地址和可用端口统一放行。启动参数为 `--nnodes=3 --nproc-per-node=16 --node-rank=… --master-addr=… --master-port=…`。现有节点上的在途任务由公共池正常跑完。三路约定同一启动身份和准备超时，任一路失败时对本次训练协调退出，供三路从同一已验收检查点恢复。后续新开正式作业可采用同一个三实例 DLC。AlpaGym 只作参考。[公共池](../../compute-pool/README.md) · [三节点提交](../1209-alpagym-async-grpo/submit_trial.py) · [Pod 校验及网卡设置](../1209-alpagym-async-grpo/async_node.sh#L1) · [torchrun 组网](../1209-alpagym-async-grpo/src/async_main.py#L400)
2. 每个 rank 读不同样本，48 张卡都跑 SFT。保留原 PPU DDP，集合通信经 PCCL，原 AlpaGym 代码使用 PPU 环境的 `nccl` 后端名。默认每卡 batch 1、累积 2，全局 batch **96**，在第二个微步完成梯度同步后全局裁剪并更新。按最终有效样本数和实际尾批计算每轮步数、总步数与 `4%` warmup，余弦调度和学习率倍率沿用旧配方。尾批协调所有 rank 的步数，完整覆盖样本并避免重复填充计入训练。CPFS 用于数据、协调和存档，梯度归约走节点网络。旧参数审计对应约 21.62 亿个可训练参数，FP32 梯度张量约 8.65 GB；跨机实际流量与暴露在训练关键路径上的耗时由本次实测。此前只验证了较少训练卡参与的三节点 GRPO 集合通信。[原 nCoC 参数审计](runs/train/training-audit-01.json) · [通信初始化](../1209-alpagym-async-grpo/src/async_trainer.py#L67) · [三节点动作和 VLM 更新样例](../1209-alpagym-async-grpo/evidence/)
3. 获执行授权后，在 DSW 单卡用真实的完整 NAVSIM、补回的 4 秒 NAVSIM、PDM 和 recovery 样本冒烟。固定输入和噪声比较完整样本的新旧 token、损失与梯度。部分样本核对 40/80 有效位置，并扰动占位内容，确认有效预测、标签和损失不变。复验专家独立反传、冻结权重、完整 64 步推理和检查点重载。随后在 48 卡做短测，核对 rank 覆盖、分片和尾批样本数、参数同步更新、48 份 RNG 和恢复续跑。记录样本/秒、每更新步耗时、输入等待、显存、PPU 利用率和跨机同步时间。按同口径与单节点短测比吞吐，明确区分样本吞吐和因新增数据带来的整轮耗时。
4. 正式每轮保存模型、优化器、调度器、训练进度与 48 份 RNG。检查点就绪即登记 NAVTEST 评测，沿用主种子 `20261121`、12,146 个场景、单轨迹导航直出、PDMS 和单阶段 ePDMS，以及现有单节点每卡 4 路推理和合计 32 路 CPU 打分。用空闲且已授权的节点评测，训练期间三台都被占用时按检查点顺序等待资源。正式报告与原 nCoC 同口径逐轮比较，标明两组的数据量、有效监督长度、全局 batch 和学习率步数差异。

### 数据规模与逐轮采样

PDM 与 Recovery 的候选来自各自历史清单，NAVSIM 完整样本沿用已验收的第 4 批索引。4 秒样本和 SimScale 合格数以本阶段筛选回执为准。

| 来源 | 候选 | 6.4 秒合格 | 4 秒合格 | 入训练池 | 剔除 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NAVTRAIN | 85,813 | 84,225 | 796 | 85,021 | 792 |
| NAVVAL | 17,475 | 17,168 | 139 | 17,307 | 168 |
| SimScale PDM | 237,372 | — | 237,372 | 237,372 | 0 |
| SimScale Recovery | 147,288 | — | 147,288 | 147,288 | 0 |

三池每轮分别重洗并无放回抽取，抽样归属也独立打乱。PDM 每轮完整遍历 237,372 条，最后一个 PDM 样本标记轮次结束。NAVSIM 每轮抽 237,372 次，完成两次独立重洗的完整遍历后，再重洗抽 32,716 条。Recovery 每轮从全部 147,288 条中无放回抽 118,686 条，下一轮重洗整个池。采样器用训练数据种子和轮编号确定顺序，恢复同轮时重现完整采样顺序。

训练池合计 **486,988 条**，每轮 **593,430 次有效采样**。全局 batch 96，按 **6,182 步/轮、8 轮 49,456 步** 配置，warmup 1,979 步。每轮尾批有 54 条有效样本，剩余 42 个填充位置对更新的权重为零。本地已复核两轮采样顺序、PDM 轮末边界、NAVSIM 重洗、Recovery 无放回和 48 个 rank 的数据加载分片，并从四类真实输入通过 collator。[正式训练清单回执](stage5/runs/40-40-20/roster-accepted.json) · [采样及加载验收](stage5/records/sampler-loader-accepted.json)

### 本地实施与节点等待

- 筛选统一通过 `screen.py`。NAVSIM 校验旧完整清单的哈希和原始场景身份，为旧窗口排除项重新读取真实日志。新合格 102,328 条，其中完整 6.4 秒 101,393 条、补回 4 秒 935 条，960 条仍排除。SimScale 合格 384,660 条，其中 PDM 237,372 条、Recovery 147,288 条。10 个分片逐条核对父日志、连续 4 秒未来与历史相机文件，合格集与 NAVTEST 父日志和采集会话交集均为零。两来源全量合计 486,988 条，SimScale 占 79.0%。[筛选脚本](stage5/code/screen.py) · [数据验收](stage5/records/data-accepted.json)
- 48 卡短测的三个池分别为 32 条 NAVSIM、42 条 PDM、25 条 Recovery，每轮抽 42∶42∶21 共 105 次，覆盖 NAVSIM 重洗、Recovery 部分抽样与尾批的 9 条有效样本。先跑第 1 轮，再从该检查点完成第 2 轮。配套公共池入口在选定三台已绑定主池节点后三路协调组网。正式分支读取 48 卡短测通过回执后启动，逐轮解除 NAVTEST 依赖。[多卡入口](stage5/code/submit.py) · [节点启动协调](stage5/code/node_entry.py)
- DSW 单卡用四类真样本更新 4 步，保存并重载完整检查点。完整 6.4 秒样本的输出、损失及对输出的梯度与原路径一致。原路径重复反传的语言参数探针也有数值波动，记录在回执。改变 4 秒样本的占位动作和 token 后，有效输出和两支损失保持一致。动作专家反传隔离通过，443 个冻结张量与发布权重相同。重载权重完成 3 个 NAVTEST 场景的单轨迹和双评分。三节点短测和正式训练均已生成离线队列预览。[DSW 验收](stage5/records/dsw-accepted.json) · [48 卡短测预览](stage5/runs/48card-mix-preflight/queue-preview.json) · [正式任务预览](stage5/runs/40-40-20/queue-preview.json)
- 现有三台主池节点实际领取 48 卡短测。前台监控读取公共池任务状态，短测的两轮、两次存档和恢复更新均验收后放行正式训练。正式训练额外保存第 128 步及每 2,048 个优化步的轮内恢复点，并按提交时读取的最早 DLC 到期时间提前 20 分钟存档交接。续训沿用原训练目录、样本顺序和逐轮评测依赖。[短测启动回执](stage5/runs/48card-mix-preflight/start.json) · [提交与接续](stage5/code/submit.py) · [监控日志](stage5/records/48card-promotion-watch.log)
- 48 卡短测完成两轮共 4 个优化步，核对了中间检查点的 48 份 RNG，并从该检查点恢复完成第 2 轮。正式组 `edge1210-mixed-40-40-20` 已在三台开始实训，首次参数更新验收通过，8 项 NAVTEST 各自等待同轮检查点。首批节点的存档交接时间为 2026-12-13 03:26:33 UTC。[短测验收](stage5/runs/48card-mix-preflight/accepted.json) · [正式更新审计](stage5/runs/40-40-20/train/training-audit-08.json) · [DLC 时限记录](stage5/runs/40-40-20/lease.json)
- 新增节点 `dlc1lm9slngzahc4`、`dlc1tdyfbfyzmun6` 由公共 DLC 等待器监控，运行后核对并绑定主池。`dlcz7g4y326tr9zc` 按其所属计算池接入，运行后读取 `/mnt/zhangt_workspace/dlc-infra/AGENTS.md`。阶段五的三路同步训练由同一个主池协调。[公共等待记录](stage5/records/dlc-wait-01/)

### 三节点吞吐诊断

- 单轮目标 4 小时，尽量控制在 4.5 小时以内。按 6,182 个优化步和每步 96 条有效样本估算，训练平均步时需分别达到 2.33 秒及 2.62 秒。以排除启动和存档的真实训练步时估算一轮，并单列保存检查点与评测耗时。
- 用同三台 DLC 的 48 个 rank，对原通信环境、配置四线程和每线程四连接的 PCCL Socket，以及显式 IB 分别测 FP32 归约。每次测量使用 330 个 25 MiB bucket，覆盖约 8.65 GB 的梯度体积。每种设置先检查归约结果，再比较最慢 rank 完成时间，并从 PCCL 日志核对实际传输路径。[归约测量](stage5/code/collective_probe.py) · [对照调度](stage5/code/network_trial.py)
- 归约短测的中位数为原 TCP 4.43 秒、调优 TCP 2.47 秒、经主机内存中转的 RDMA 0.57 秒。直接注册 PPU 显存的 RDMA 返回 `Invalid argument`。候选使用 GID 1、关闭 relaxed ordering、使用主机内存中转，同时保持 FP32 归约。[48 卡归约对照](stage5/records/performance/collective-comparison.json)
- 默认 DDP 桶在主机中转 RDMA 的真实首步未完成。三个节点的训练进程都在裁剪入口等待，PCCL 诊断记录了四条通信通道的进度分歧。退出这组短测后，从相同检查点测试将梯度归约分为至多 25 MiB 的块，保持按 48 个 rank 求平均。两进程 DDP 的 CPU 对照已覆盖超过 25 MiB 的梯度与两次梯度累积，分块和原实现梯度逐位相同。[真实卡住诊断](stage5/records/performance/rdma-real-stall.json) · [分块等价检查](stage5/records/performance/chunked-fp32-equivalence.json)
- 正式训练已在第 2,048 步轮内检查点后暂停。核对模型、优化器、学习率调度、步数和 48 份 RNG 后退出原三路任务并运行归约对照。退出前日志最后显示第 2,053 步，接续仍由第 2,048 步开始。三对节点的 verbs 短测在 GID 1 下通过，首轮测试的两对在 GID 0 下失败。原训练 `net0` 的平均发送速率为 15.7 Gb/s，接收约 16.4 Gb/s。[暂停与恢复点检查](stage5/records/performance/cutover.json) · [GID 验证](stage5/records/performance/verbs-gid-probe.json) · [原网卡流量](stage5/records/performance/old-interface-timing.json)
- 从同一恢复点隔离执行候选的 32 个真实更新，核对实际步速、取批等待、前向和同步微步反传。原配置的第 1,750 至 2,000 步有 250 步历史墙钟可作对照。候选关闭运行日志已确认多余的 DDP 未使用参数搜索，将每步的分项损失统计由四次小归约合并为一次。两边保留相同全局 batch 96、FP32 梯度归约、全局裁剪、训练数据、采样顺序、学习率及剩余训练预算。短测产出独立落盘，原逐轮存档和 NAVTEST 入口继续使用正式目录。[真实短测提交](stage5/code/submit_performance_trial.py) · [原日志计时](stage5/records/performance/previous-steps-1750-2000.json) · [日志数值核对](stage5/records/performance/logging-equivalence.json)
- 默认通信内核下，异步分块仍卡在首步。固定 PCCL Ring 和 Simple，把分块归约安排在反传计算结束后，32 步全部完成。稳定窗口为 2.90 秒/步，约 33.1 样本/秒，按 6,182 步外推为 4 小时 59 分。最慢 rank 的取批等待中位数为 62 ms，前向中位数 455 ms，两次反传中位数分别为 514 ms 和 1,403 ms。继续验证固定相同算法和协议时能否恢复计算与通信的重叠。[分段计时](stage5/records/performance/training-rdma-staged.json)
- Ring 和 Simple 保留重叠的方案仍卡在真实首步。用户批准使用最快稳定的 RDMA 配置单独短测全局 batch 192。每卡 batch 1，微步累积从 2 改为 4，每轮 3,091 步，8 轮总计 24,728 步，4% warmup 为 990 步。短测将原第 2,048 步检查点已消费的 196,608 条有效样本映射到第 1,024 步，沿用模型、Adam、已有学习率和 48 份 RNG，直接从同一采样位置计时。是否切换由用户看完短测决定。若正式切换，batch 192 从初始权重第 0 步重训，届时清理阶段五原 batch 96 的轮内检查点。当前保留暂停状态和旧检查点。[短测检查点映射](stage5/work/performance/real32-rdma-b192/checkpoint-rebase.json)
- Batch 192 的三路短测均完成。第 1,025 至 1,056 步的 32 次更新均有有限损失和梯度范数。23 个稳定步平均 4.955 秒，吞吐 38.75 样本/秒，按 3,091 步外推约 4 小时 15 分，启动和存档另计。同一 RDMA 配置的 batch 96 约 4 小时 59 分，预计每轮节省约 44 分钟。核对了原第 2,048 步的完整恢复回执以及原 Trainer 和调度器文件摘要。[批量对照](stage5/records/performance/training-batch192-comparison.json)
- 在相同三台节点的 48 卡上追加三组隔离短测。全局 batch 192 测每卡 2 条、累积 2 次。全局 batch 384 测每卡 1 条、累积 8 次，以及每卡 2 条、累积 4 次。统一使用已验收的主机中转 RDMA，从原检查点对应的第 196,608 条已处理样本之后开始计时。每卡 2 条共用一次 VLM 和动作专家前向，每条按自身有效 token 和动作步数求均值，再按样本权重合并。记录 32 个实际更新中 23 个稳定步的吞吐、48 卡峰值显存和单轮外推。直接在 48 卡调试，正式训练保留暂停。[短测入口](stage5/code/submit_performance_trial.py) · [双样本监督](stage5/code/batched_joint.py)
- 三组 48 卡短测均完成 32 个有限更新。全局 batch 192、每卡 2 条为 41.86 样本/秒，预计 3 小时 56 分每轮，单卡峰值已分配显存 76.5 GiB。全局 batch 384、每卡 1 条为 42.49 样本/秒、3 小时 53 分、61.4 GiB，每卡 2 条为 45.30 样本/秒、3 小时 38 分、79.6 GiB。相同全局 batch 384 下，每卡 2 条吞吐高 6.6%，峰值已分配显存增加 18.2 GiB。估算仅计稳定训练步，正式训练继续暂停，原检查点已复核。[48 卡布局对照](stage5/records/performance/training-batch-layout-comparison.json)
- 用户选择用全局 batch 384、每卡 2 条、累积 4 次在三台 48 卡从 Alpamayo 2 Edge 初始权重重训，先训练 5 轮。每轮 1,546 步，合计 7,730 步，4% 预热为 310 步。沿用冻结视觉编码和投影、轨迹监督、动作梯度隔离、全局裁剪、40:40:20 采样及主机中转 RDMA。每轮完整保存后放行该轮主种子 NAVTEST、PDMS 和单阶段 ePDMS。正式任务使用独立目录 `40-40-20-b384-m2-e05`。新任务开始更新后，将原 batch 96 任务标记为已替换，并按清单清理原第 128 步和第 2,048 步检查点。以短测 8.48 秒/步估算，5 轮训练约 18 小时 12 分，存档和评测另计。[正式启动器](stage5/code/submit.py) · [48 卡验收](stage5/records/performance/training-batch-layout-comparison.json)
- 第 5 轮的 `checkpoint-7730` 完整保留供后续续训。模型、优化器、调度器、Trainer 状态和 48 份 RNG 全部通过校验后写入 `train/final-checkpoint.json`，同时保留该轮 NAVTEST 入口。正式配置关闭自动轮转删除。[存档验收](stage5/code/formal_audit.py)
- 新正式任务的三路训练均在公共池运行，第 2 步核验 LLM 和动作专家参数更新，视觉层梯度为零。五项新 NAVTEST 已登记并等待对应检查点。原 batch 96 队列已通过项目状态标记停用，原第 128 步和第 2,048 步检查点共 116 个文件已清理，释放约 55.8 GB 分配空间。原训练日志、配方、回执和短测结论留档。[新训练审计](stage5/runs/40-40-20-b384-m2-e05/train/training-audit-05.json) · [清理回执](stage5/runs/40-40-20/checkpoint-cleanup.json)
- 前台监督读取本组公共池任务和节点回执、训练和评测进度及公共 DLC 排队等待记录。全池状态短时读取阻塞后改为按任务身份读取，训练持续推进。第 128 步轮内检查点 54 项文件已复核。监控在轮次检查点就绪、评测状态变化、节点启动或异常时发出事件。[实时监控](stage5/runs/40-40-20-b384-m2-e05/foreground-watch.json) · [监控入口](stage5/code/foreground_monitor.py)
- 第 4,096 步存档时，主 rank 在写验收回执前报告缺少文件，其他 rank 随后等待通信。待文件稳定后复核模型、优化器、调度器、训练状态和 48 份 RNG。存档验收加入共享盘可见性重试，并由各 rank 等待验收结果后再继续。[恢复校验回执](stage5/records/checkpoint-4096-recovery.json)
- 第一次续训在首步通信停滞。采样堆栈显示主节点已进入反向规约，两台从节点仍在首次前向的设备同步。增加恢复载入和首次反传后的跨节点同步，48 卡从第 4,096 步继续，已进入第 4,100 步。沿用同一训练数据顺序、优化器、调度器、梯度规约和逐轮评测入口。[续训排查](stage5/records/checkpoint-4096-resume-attempts.json) · [续训提交](stage5/runs/40-40-20-b384-e05-a3/start.json)
- 按最新安排，完成第 4 轮后在第 6,184 步暂停。保留完整模型、优化器、调度器、Trainer 状态及 48 份 RNG，保留原来按 7,730 步配置的学习率进度，供以后原样续训。检查点验收且三台训练进程退出后，公共主池可领取第 1–4 轮的 NAVTEST v1、v2 和 NAVHARD。八项全部使用优先级 1 和主种子 `20261121`。先登记四项 NAVTEST，再登记四项 NAVHARD。节点空出即按队列顺序领取，NAVHARD 无需等待其他已领取评测结束。NAVTEST 每轮覆盖 12,146 个场景，NAVHARD 每轮覆盖 5,912 个场景和 225 个配对。两个基准均沿用每卡 4 个推理进程和共 32 个评分进程。第 5 轮保留待续训。[暂停入口](stage5/code/pause_epoch4.py) · [评测入队](stage5/code/queue_epoch4_benchmarks.py)
- 第 6,184 步已暂停并验收。54 个续训必需文件均已检查，三台训练节点上的进程树已退出。公共主池随后领取前三轮 NAVTEST。[暂停回执](stage5/runs/40-40-20-b384-m2-e05/train/epoch-04-paused.json) · [正式评测队列](stage5/runs/40-40-20-b384-m2-e05/epoch04-primary-benchmark-queue.json)
- 四轮 NAVTEST 和四轮 NAVHARD 全部验收。第 4 轮 NAVHARD 首次运行的评分池异常退出，核对旧进程退出和 22 个预测分片有效后，以相同并发续跑并通过全量验收。[续跑回执](stage5/records/navhard-e04-retry.json) · [逐轮成绩](../doc/work-output/1210-edge-navsim-llm-only/report.html#mixed)
- 单机对四类各 12 条真实样本分段计时。PDM 和 Recovery 的原始轨迹文件读取中位数为 4.4–4.8 ms，四类端到端均为 0.94–0.98 s。通过 48 卡真实短测核实多机输入是否拖慢训练。[样本计时](stage5/records/performance/dsw-input-timing.json)

<a id="stage6"></a>

## 第六阶段 · 精选 65K SimScale PDM 的单阶段 nCoC 基线

**6.1–6.2.2 和单节点调试已完成，6.3–6.4 已获执行授权。** 目标是提高 NAVHARD 两阶段 ePDMS，同时守住 NAVTEST v1 PDMS 和 v2 单阶段 ePDMS。只训练一组。从 NVIDIA 原始 Alpamayo 2 Edge 权重出发，用一份固定清单训练 4 轮，交付可独立加载的 VLM 和配套原生动作专家，供后续冻结 VLM、更换动作头时复用。

| 决策 | 计划 |
| --- | --- |
| 真实数据 | NAVTRAIN 85,021 条与 NAVVAL 17,307 条全部参与训练，共 102,328 条。其中 101,393 条完整监督，935 条采用 4 秒监督。 |
| 合成数据 | 从 237,372 条 SimScale PDM 候选中静态精选约 65,000 条。Recovery 专家配额为零。偏离恢复是按驾驶行为定义的场景类型，可从 PDM 中选取。 |
| 数据与模型关系 | 旧 nCoC 第 4 轮的成功和失败案例用于归纳通用难点。筛选脚本只依赖训练侧的场景、地图、交通参与者和专家轨迹。新模型从发布权重初始化，优化器与调度器从第 0 步开始。 |
| 训练方式 | 每轮对合并清单重新打乱，无放回遍历一次。每条真实样本权重 1.0，合成样本权重 0.5。三节点 48 卡，每卡每次 1 条，累积 4 次，全局 batch 192。 |
| 预算 | 按选满 65,000 条计，每轮 167,328 条、872 步，4 轮共 3,488 步。按同布局短测外推，纯训练约 4 小时 48 分。 |

### 6.1 用五个基准的案例定义驾驶难度

以原冻结视觉 nCoC 第 4 轮 `checkpoint-5268` 为参照。先核对主种子 `20261121` 的逐场景记录，按基准、场景类型、速度和结果分层抽查。对同类场景同时查看失败、成功但困难、普通成功三种情况，复核失分前的状态、规划轨迹、实际行驶及终止原因。对闭环案例单列控制器跟踪、重建画面和评分异常，区分模型决策与环境因素。

| 基准 | 已有线索 | 需要转化成可计算条件的问题 |
| --- | --- | --- |
| [NAVTEST](stage5/records/mixed-vs-original.json) | 12,146 场中原版 v2 有 864 场零分，704 场可行驶区域合规为零。第五阶段混合版的净失分有 78.5% 来自起始车速超过 5 m/s 的场景。 | 车速升高后，道路曲率、横向余量和航向偏差的哪些组合容易导致越界？ |
| [NAVHARD](stage4/records/navhard-plain-20261121.json) | 原版第一阶段 75.01，第二阶段 41.63，总分 31.35。 | 偏移后何时需要回正、继续转弯或先减速？修正后能否稳定行驶？ |
| [NavSafe-∞](stage4/runs/navsafe/plain/20261121/) | 280 场中 107 场成功，101 场以驶出可行驶区域结束，53 场以责任接触结束。 | 复核路口横穿、让行、自行车、对向冲突与避让空间不足的案例。 |
| [HUGSIM](stage4/records/hugsim-plain-20261121.json) | 航向修正版 436 场中，210 场路线完成度低于 50%。 | 结合终止事件区分碰撞、路线偏离和无冲突时持续停滞，核对避让之后能否继续行驶。 |
| [AlpaSim 交接数据](stage4/alpasim-handoff/complete-final/paired-scores.json) | 原版 875 场中有 108 场责任事件，其中 73 场也记录到驶出道路，两类事件有重叠。 | 对照事件时序，检查持续横向漂移、前向与侧向冲突，以及首次修正后的二次偏离。 |

输出“场景现象、可观测条件、成功反例、适用范围”的对应表。测试集仅用于提出通用假设。筛选阈值、分位数和配额可行性由训练侧统计确定。旧模型预测、得分、测试场景 ID 和相似度均不参与候选排序。旧模型成功过的困难类型同样纳入，保留五个基准尚未暴露的难点。长时闭环现象只提取在 4 秒窗口内有证据的前兆。

### 6.2 用脚本离线精选 PDM

1. **核实候选身份。** 依据[第五阶段数据核验](stage5/data/simscale-summary.json)，从全部 PDM 分片取候选，核对父 token、父日志和采集会话。复查真实与合成训练源和 NAVTEST、NAVHARD 的日志隔离。检查历史图像可解码性、严重渲染异常、时间连续性、位姿、导航与未来 4 秒覆盖。去除重复记录，保留每条剔除原因。
2. **先验收专家轨迹。** 用合成场景自身的地图和交通状态给伪专家轨迹重新评分，核对缓存身份后复用[四秒观测范围评分实现](../../ReCogDrive/1021-simscale_rl_baseline/score4.py)。碰撞、可行驶区域、进度、舒适性覆盖 0–4 秒，TTC 评至 3.1 秒，最远前瞻 0.9 秒。分数只用于内部筛选。剔除责任碰撞、越界、严重逆行、位姿跳变及明显不可执行的轨迹。对起始已偏离的场景分别检查初始状态和专家后续行为。结合红灯、前车与让行需求判断停车是否合理。
3. **单独衡量难度。** 根据起始横向偏移、航向误差、道路曲率、左右余量、当前趋势下预计越界时间、最小碰撞时间、所需减速度、汇入及横穿冲突、行人和自行车交互等特征，在同速度和道路类型内分层。以简易运动外推衡量维持当前状态的风险。专家评分高只说明标签值得学习，场景难度由车辆和环境决定。
4. **核实恢复价值。** 沿导航允许的可行路线，比较起点及第 1、2、4 秒的横向偏差、航向偏差、安全余量和进度。优先保留起点确有风险、修正后风险下降且能持续行驶的样本。对路口、合法变道、避障分别处理。将相邻两个半秒转角相差超过 3° 作为复核信号，保留必要的反向纠偏，降低无故回正、过冲和来回摆动的优先级。用真实训练轨迹按车速和曲率统计动力学参考范围。
5. **分层选取并冻结清单。** 在质量合格的候选中按主要场景分组，兼顾难度与多样性。优先覆盖不同父场景，同一父 token 原则上最多保留两条扰动明显不同的样本。候选可带多个标签，主类只计一次。固定随机种子和同分排序规则，训练前一次性确定样本与权重。

下表是**初始配额**。跨类别再检查速度、左右转、道路类型、偏移幅度和父日志集中度。合成样本中起始车速超过 5 m/s 的目标占比为 40%–45%。

| 主要场景类型 | 目标比例 | 目标条数 |
| --- | ---: | ---: |
| 横向与航向偏离恢复 | 25% | 16,250 |
| 弯道控制及复杂道路恢复 | 20% | 13,000 |
| 动态交通交互、切入、汇入 | 15% | 9,750 |
| 路口冲突、转弯、让行 | 15% | 9,750 |
| 行人、自行车及障碍物避让 | 10% | 6,500 |
| 跟车、制动与速度控制 | 5% | 3,250 |
| 正常驾驶及轻微扰动 | 10% | 6,500 |
| **合计** | **100%** | **65,000** |

先统计各层候选、合格和入选数量，分层抽检入选、边界及剔除案例。类别不足时优先在其他合格类别中补足，记录调整依据。若总量不足，按实际合格数重算训练预算，质量门槛优先。保存数据来源、脚本版本、规则与阈值、候选特征及分数、去重与隔离结果、最终清单和哈希，复跑核对样本身份与顺序。

### 6.2.1 初版验收记录 · 历史对照

**交付边界。** 本次执行到选样验收。数据分析、特征提取、专家重评、图像检查、分层选择和复核均由脚本完成。训练与新权重评测属于后续工作。初版清单为 [simscale-pdm-65k.json](stage6/data/simscale-pdm-65k.json)，每条依次为 `simscale4`、分片、子场景 ID、原始 PKL 文件名、父日志、第 4 秒所在帧索引，与[单样本加载器](stage5/code/mixed_data.py)字段顺序一致。配套提供 [65K 明细](stage6/data/selected.csv)、[全部候选及判决](stage6/data/candidate-audit.csv.gz)、[五基准分析与筛选报告](../doc/work-output/1210-edge-navsim-llm-only/report.html#selected-pdm)及[验收回执](stage6/records/accepted.json)。

| 检查项 | 结果 |
| --- | --- |
| 五基准 | NAVTEST 12,146、NAVHARD 5,912、NavSafe 280、HUGSIM 436、AlpaSim 875。按轨迹、终止事件、场景类型与速度分层，保留成功反例、失败与中间状态。[统计](stage6/records/cases/summary.json) · [逐场景表](stage6/records/cases/) |
| 训练来源 | 102,328 条真实与 237,372 条 PDM 各自与 NAVTEST、NAVHARD 的日志和采集会话交集均为零。五个 PDM 分片的 65,026 个父 token 可追溯。[来源核对](stage6/records/sources.json) |
| 质量过滤 | 237,372 条全部重评。88,524 条未通过安全、动力学、衔接与导航等检查。148,848 条进入图像检查，剔除 231 条空白或极低对比度、735 条前视低细节或异常色块风险样本，147,882 条通过。各剔除原因按首次命中互斥统计，完整标记保存在全量明细。 |
| 场景选择 | 6,622 条缺少匹配主类，余下 141,260 条中按配额和多样性选择 65,000 条。七类主配额均足额。单条允许多标签，23,039 条符合恢复条件。避障主类采用短时静止车辆、锥桶和护栏，全量对象标注仅有车辆、通用物体、锥桶和护栏，行人及自行车交互覆盖无法核实。[对象普查](stage6/records/classes.json) |
| 覆盖与重复 | 1,132 个父日志，51,271 个父场景。37,542 个父场景各 1 条，13,729 个各 2 条。起始速度超过 5 m/s 的 26,000 条，占 40.00%。最终所有图像组、源文件哈希和轨迹指纹各自唯一。[分布](stage6/records/selection.json) |
| 稳定性 | 固定种子 42，重放质量合并与选择后，样本身份、顺序、主类及统计一致。分层回读原始数据抽检 33 条，含质量边界、转角较大、单次纠偏和剔除样本，全分辨率复核 560 张图。[重放](stage6/records/replay.json) · [抽检](stage6/records/spot-checks.json) |

**通用规则。** 旧模型仅用于归纳场景条件。历史最后半秒位移换算速度，按 2、5、10 m/s 分组，再按历史半秒转角绝对值是否达到 2° 分层，用 101,393 条真实完整训练样本估计各层动力学分位。四秒专家评分中责任碰撞、可行驶区域、行驶方向、TTC、舒适性各分项必须为 1，总分至少 0.85。风险包括保持当前速度及角速度时前角预计 2.5 秒内越界、道路余量小、路线偏差大、横向冲突和障碍物接近。路线偏差用横向距离绝对值（米）与航向误差绝对值（度）除以 10 后相加。恢复主类包含 12,817 条明确收敛样本和 3,433 条风险预防样本。转角突变门槛参考各层 P99，对必要修正保留余量。对疑似往返摆动的候选复核有效转向变号次数、轨迹收敛和安全余量，最后入选 1,224 条单次回正样本。

**排序与多样性。** 组内按速度、道路类型计算难度分位，排序基础权重为难度 40%、归一化质量 60%，再考虑衔接、回稳、稀有速度和父日志集中度。先在中高速组比较同父场景的可行组合，保持 26,000 条目标，再按类别填充剩余名额，优先覆盖新的父场景。同父场景两条样本只要历史窗口起点或当前点相差至少 1 米、横向偏移差达 0.4 米、航向偏差相差 3°、速度差达 0.8 m/s、历史半秒转角差达 2°，或一条预计两秒内越界且另一条三秒内持续在界内，即判为不同扰动。单日志实际最多 650 条。前视画面补充检查基于道路区域细节和局部色彩对比，属于启发式筛查。初选中的车辆渲染伪影触发全量复核，补充前视检查和扰动区分后重排，共替换 368 条初选记录。

**复核顺序。** 脚本均位于 [stage6/code](stage6/code/)，DSW 汇总用系统 Python 3.12，禁写字节码。AlpaSim 时序提取使用项目 `public/envs/alpasim-common` 的 Python。批处理经公共池使用 CPU，作业身份和代码哈希保存在[公共池回执](stage6/records/pool-receipts.json)。

1. `source_data.py` 校验第五阶段来源及测试隔离，`reference.py` 生成[真实训练参考](stage6/records/real-reference.json)。`alpa_events.py` 和 `cases.py` 独立分析五个基准。
2. `measure.py` 和 `actors.py` 分别按 3 个分片跑专家和对象特征，`initial_states.py` 单分片提取扰动位置，之后 `gather.py`、`filtering.py` 汇总。[专家评分](stage6/records/teacher.json) · [门槛与标签](stage6/code/filtering.py)
3. `check_views.py --prepare` 后，以 3 个分片运行图像检查，`merge_views.py` 合并。用 `resolve.py` 和单分片 `extra_views.py` 检查单次纠偏候选，再以 3 个分片运行 `front.py`。分片参数统一为 `--shards N --shard i`，编号从 0 开始。[图像核验](stage6/records/images.json) · [前视规则](stage6/code/qualify.py)
4. `qualify.py`、`choose.py` 生成定版结果。保留特征后，用 `qualify.py`、`choose.py --verify`、`audit.py` 重放选择和验证。[选择代码](stage6/code/choose.py) · [验收代码](stage6/code/audit.py)

清单 SHA-256 为 `e8a9ba69742ef86c6326f512c2b9222c09052cb6b9ba90894570c24b06478cc1`。

### 6.2.2 使用 v2 分项重新精选 65K

1. 对全部 147,882 条首轮质量合格记录核对来源哈希。从各自合成场景的 4 帧历史和 8 帧未来重建路线、红灯区域及交通回放，使用项目固定版 NAVSIM v2.2 规则和 4 秒时域。明确场景为合成，禁用真人轨迹免罚。以 0.1 秒间隔仿真，不外推缺失标注。
2. 四秒筛选分为 `NC × DAC × DDC × TLC × (5 EP + 5 TTC + 2 LK + 2 HC) / 14`。单条专家未来缺少相邻规划时刻的独立预测，不计 EC，也不以历史轨迹、平移标签或固定满分代替。此分数仅用于训练标签筛选。
3. 要求乘法项和 TTC 全通过。复核路线红灯、无相关灯态和受控区域状态缺失。区分历史、未来、拼接后的舒适性。优先保留 HC 通过的轨迹，排除专家引入的不连续。对 LK 失败检查初始偏移、回正过程及末段稳定性，只考虑确有恢复或短时合理避让证据的例外。
4. 同层结合专家质量、难度和 v2 分项排序。优先满足质量、七类场景覆盖与去重，不为凑足 40% 速度超过 5 m/s 的样本放松质量要求。比较新旧名单、分数和覆盖，重放核对顺序、隔离及哈希。仅更新清单和报告。

**验收结果。** [当前数据入口](stage6/current.json)指定[新版训练清单](stage6/v2/data/simscale-pdm-65k.json)。原清单保留作对照。重新评分全部 147,882 条，无漏项，126,607 条通过门槛且具备至少一个场景标签。保留原清单 57,525 条，替换 7,475 条。七个主类均达到初始配额。每个父场景不超过两条，成对样本满足不同扰动条件。与 NAVTEST、NAVHARD 的父日志及采集会话交集均为零。

| 同一套四秒规则 | 初版 65K | 新版 65K |
| --- | ---: | ---: |
| 四秒筛选分，满分 100 | 97.644 | 99.106 |
| LK 未通过 | 4,670 | 175 |
| HC 未通过 | 85 | 0 |
| TLC 未通过 | 300 | 0 |
| 进入受控连接道时对应灯态缺失 | 1,816 | 0 |
| 历史最后半秒与未来首半秒转角差超过 3° | 6,153 | 5,802 |
| 起始车速超过 5 m/s | 26,000（40.00%） | 24,224（37.27%） |
| 父场景数量 | 51,271 | 48,582 |
| 父日志数量 | 1,132 | 1,130 |

分项失败可以重叠。没有相关灯态时 TLC 默认通过，另核对实际触及受控连接道的对应信号。新版有 18,342 条在评估窗口内路线上出现过红灯。HC 失败候选共 199 条，分段单独通过但合并失败的有 137 条。候选充足，全数排除。诊断时对真实失败样本单独屏蔽历史或红灯标记，分数从 0 变为 1，恢复后回到 0。

**车道保持例外。** 以仿真车身中心衡量，连续 20 个非路口计分点偏离中心线超过 0.5 米触发 LK 失败，路口点按评分器规则跳过。保留 174 条有明确收敛证据的起始偏离和 1 条有近障间距改善证据的绕行。最后一秒须在路口外，距离始终不超过 0.5 米、均值不超过 0.35 米、极差不超过 0.30 米，末帧不超过 0.35 米，末帧航向误差不超过 5°。对 34 条可能绕行的候选保持时间和朝向固定，比较车身实际位置与平移到路线中心线时的最近障碍间距。要求至少三个偏离采样点的对照间距不超过 0.5 米且实际间距增加至少 0.3 米，只有 1 条通过。所有例外的 LK 保持 0。

**排序。** 沿用原条件难度、质量、衔接和扰动去重。把四秒筛选分在 0.80 至 1.00 区间线性映射为 0 至 0.20 的额外排序分，超出区间截断。连续偏离 12 至 20 步线性扣 0 至 0.04 分，20 步以上扣 0.04 分，LK 为零额外扣 0.10 分。满足约束的中高速样本上限为 24,224 条，全部纳入。其余按主类优先覆盖不同父场景。恢复主类 16,250 条中有 12,545 条明确收敛，所有主类中有 22,801 条具备恢复标签。当前统计只描述训练标签，模型成绩待训练后评估。

**复核顺序。** 在 `stage6/` 下依次运行 [v2_inputs.py](stage6/code/v2_inputs.py)、[rescore.py](stage6/code/rescore.py)（公共池 3 个 CPU 分片，`--shards 3 --shard i --workers 86`）、[v2_collect.py](stage6/code/v2_collect.py)、[v2_avoidance.py](stage6/code/v2_avoidance.py)、[reselect.py](stage6/code/reselect.py)、`reselect.py --verify` 和 [v2_audit.py](stage6/code/v2_audit.py)。复用首轮图像校验和候选特征。选样重放的身份、顺序、主类和统计一致。另抽查 29 条原始场景并复核 360 张图像。

[分项及评分回执](stage6/v2/records/scoring.json) · [全部补筛判决](stage6/v2/data/audit.csv.gz) · [入选明细](stage6/v2/data/selected.csv) · [替换清单](stage6/v2/data/changes.csv) · [LK 例外](stage6/v2/data/lk-exceptions.csv) · [选择统计](stage6/v2/records/selection.json) · [重放](stage6/v2/records/replay.json) · [验收](stage6/v2/records/accepted.json)

新版清单 SHA-256 为 `79ae4cfcb83afa9200b00e26db7bfb488ddf59f2b6af74214924a83853ae6144`。

### 6.3 一次联合 SFT

使用三台实际 Pod、每台 16 卡，合计 48 卡同步训练；评价不限定节点。48 卡 × 每卡 1 条 × 累积 4 次保持全局 batch 192。先训四轮，按 6.4 的成绩规则决定是否每次增加两轮。训练、评价保持最高优先级；节点交接期间以训练 -1100、评价 -1000 防止后续任务先领取预留节点，遵守不抢占。实际训练节点以 [当前组合](stage6/records/active-training-cluster.json) 为准。

**调试验收。** 公共任务 `edge1210-s6-smoke16-v1` 由 `dlcvy04jvbvkwf4k-master-0` 执行并成功退出。用 6 条真实完整、真实短轨迹及精选 PDM 样本重复构成 480 条调试输入，每个短轮补 96 个零权重位置，分两个短轮完成 6 次优化。第 3 步完整保存并退出训练进程，随后重新加载继续至第 6 步，两份检查点保留。

- [单卡目标核验](stage6/records/dsw-objectives.json)确认完整轨迹输出、损失和梯度沿用原路径，短轨迹的占位 token 和动作改变后有效结果不变，专家梯度不回传 LLM 及 LM head。
- [采样验收](stage6/records/sampling-accepted.json)确认四轮全量顺序各自重排、无放回遍历，真实 1.0、合成 0.5，按每次全局更新的有效权重和归一化。16 卡实际首批及两个短轮的尾批权重和均在 192 的 `1e-3` 误差内。
- [16 卡记录](stage6/runs/selected65k-v2-smoke16/accepted.json)确认 LLM、LM head 及专家发生更新、视觉骨干和投影权重不变。[优化器与采样状态核验](stage6/records/smoke16-state-audit.json)检查 464 个优化器状态及调度器步数从 3 到 6，每份检查点均含 16 份 RNG 和 16 份采样元数据。
- 用第 3 步检查点完成 [NAVTEST 三条样本的 v1/v2 评分](stage6/work/evaluator-smoke16/smoke-navtest/accepted.json)和 [NAVHARD 一个两阶段配对、12 个分支的评分](stage6/work/evaluator-smoke16/smoke-navhard/epoch-01/20261121/accepted.json)。推理与评分接口通过，分数仅作调试记录。此处推理使用 DSW 单卡单进程，尚未实测正式的每卡四进程布局。

单节点与三节点短测均已完成。各轮 NAVTEST 依赖本轮完整检查点自动放行；NAVHARD 暂不提交，确定停止续训后才逐轮补评。评价不绑定训练三节点，公共池任一兼容节点均可运行。使用已实测的 PCCL 主机缓冲 RDMA 梯度归约配置，跨节点参数探针须在首步及恢复后的首步一致。每轮完整检查点保留优化器、调度器、48 份 RNG 和 48 份采样状态。

**三节点启动记录。** 已通过[48 卡短测及恢复验收](stage6/records/smoke48-accepted.json)，正式任务组为 `edge1210-s6-selected65k-v2-r2`，运行目录为 [selected65k-v2-b192-e04-r2](stage6/runs/selected65k-v2-b192-e04-r2/)。[启动验收](stage6/records/formal-launch-accepted.json)核对 4 轮、3,488 步、原始发布权重初始化、空优化器起跑及全部任务优先级 -1000。这是原三节点的首次启动记录。此后按节点寿命迁移并保留完整恢复状态；原来预排的八项评价已用依赖状态关闭，替换为自适应 NAVTEST 队列，NAVHARD 延后。[任务清单](stage6/records/campaign.json) · [公共设施监控](stage6/records/campaign-live.json)。

首次三节点短测在新增的监控回调中因参数传递方式退出，已用 `campaign_audit_v2.py` 修正，并在独立任务与输出目录重新通过全部验收。[首次尝试留档](stage6/records/campaign-first-attempt.json)。正式任务的 `resume_from_checkpoint` 为空，未复用任何短测模型权重。

- **正式输入。** 按 [current.json](stage6/current.json) 核对[真实数据](stage6/data/navsim.json)及[补筛后的 PDM 清单](stage6/v2/data/simscale-pdm-65k.json)，合计 167,328 条。
- **监督与参数。** 沿用[原 nCoC 配方](configs/joint.yaml)，冻结 ViT 和视觉投影，训练 LLM、LM head 和动作专家。VLM 接受离散轨迹 token 的 CE 监督，动作专家做 Flow Matching，读取截至 `future_start` 的做过 `detach()` 的 KV。无 CoC，保留全局梯度裁剪 1.0。沿用原图相机、前长焦裁剪、历史和导航输入。
- **两种时长。** 使用[第五阶段单样本路径](stage5/code/partial_joint.py)。完整样本沿用原 6.4 秒插值及 64 步监督。短样本先在 40 步上独立拟合加速度、曲率，再补齐。动作专家仅用前 40 步计算损失，屏蔽后 24 步占位 K/V。VLM 仅监督前 80 个轨迹 token，屏蔽后 48 个位置及依赖完整未来的结束标记。推理统一输出 64 步、每场景单候选。
- **采样与加权。** 训练和数据种子均为 42。每轮对同一份合并清单按轮次重新打乱，48 个 rank 分片，每条有效样本恰好出现一次。先按每条样本自身的有效位置求两支损失，再按真实 1.0、合成 0.5 加权。每次更新以全部 rank 和 4 次累积的有效权重总和归一化，填充权重为零。按目标清单合成样本占约 38.85%，全轮名义权重占约 24.1%。
- **优化器与步数。** FP32 参数、BF16 混合计算、AdamW，LLM 峰值学习率 `3.5e-6`，动作专家 `1.4e-5`，4% 预热，余弦衰减至峰值的 1%。每轮前 871 步各 192 条，尾步 96 条有效样本。共 3,488 步，预热 140 步。按[此前 48 卡每卡 1 条、累积 4 次的实测](stage5/records/performance/training-batch-layout-comparison.json)约 4.95 秒/步，估算每轮约 72 分钟。筛选、排队、存档和评测耗时另计。

### 6.4 执行授权后的验收与选模

1. **训练前复核。** 在 DSW 单卡用真实完整、真实短轨迹、合成短轨迹三类样本核对标签与梯度，检查占位扰动、专家梯度隔离、冻结权重及单候选推理。通过公共主池绑定三台实际 Pod，沿用 48 卡同步 DDP、PCCL 和已验证的 RDMA 配置。短测核对全局加权、尾批、分片、参数同步、吞吐与断点恢复。正式训练从原始权重单独启动，公共设施前台监控。
2. **逐轮评测。** 每轮保存完整模型、优化器、调度器、训练步数、采样进度和 48 份 RNG，验证重载。除节点临近到期需保护外，不再保存轮内检查点。轮末检查点就绪后仅自动提交 NAVTEST 的 v1 PDMS 和 v2 单阶段 ePDMS；确定不再续训后，补交全部轮次的 NAVHARD。主种子 `20261121`，每卡 4 个推理进程，每节点 32 个 CPU 评分进程。NAVTEST 的 12,146 场复用单条预测，v1 与 v2 各 16 个评分进程。NAVHARD 按 5,912 场、225 对和反应式 IDM 汇总两个阶段与总分。
3. **确定基线。** 全部已训练轮末权重与旧 nCoC 第 4 轮比同一主种子。优先在 NAVTEST 两项均达到原版的候选中选 NAVHARD 最高者，补齐 `20261122`、`20261123`。对照原版三种子等权均值，NAVTEST PDMS 87.57、单阶段 ePDMS 87.45，NAVHARD 两阶段 ePDMS 34.29。用未舍入值判断，目标是前两项持平或提升且 NAVHARD 提升，37–40 分为期望区间。若没有达标权重，保留原基线，列出实际差距。报告注明使用测试成绩选模的口径。
4. **交付。** 第六阶段的代码、清单、记录、训练和评测结果拟归入 `stage6/`。核验选定模型的 VLM 与原生动作头可以分别加载，记录权重映射、输入约定及重载一致性。将逐轮成绩、三种子对照、失败类型变化与实际成本整合到[原任务报告](../doc/work-output/1210-edge-navsim-llm-only/report.html)。NavSafe、HUGSIM、AlpaSim 在本阶段用于回看已有案例，新模型的闭环复评另行安排。

### 6.5 成绩驱动续训与节点调度（仅适用于第六阶段）

1. **首批与续训判定。** 首批四轮及其主种子 NAVTEST 成绩齐后，第 4 轮的 PDMS 或单阶段 ePDMS 任意一项严格高于第 3 轮，即新增两轮；并列不触发。后续每两轮作为一批，任一轮的任一指标严格高于该批开始前对应指标的历史最佳，即再增加两轮。判断使用未舍入值，不以末轮单独代替整批。
2. **六轮停止条件。** 若训练到第 6 轮，前六轮评价齐后，只要六轮中两项指标都没有任何一个值严格超过 86，就停止续训并进入 NAVHARD。等于 86 不通过，此条件优先于相对增分条件。第 4 轮原判定仍保留，不强制训练到六轮；前六轮已有任意一项超过 86 时，之后继续按每两轮相对历史最佳判断。
3. **学习率与恢复。** 初始四轮保持原四轮余弦调度，换节点恢复模型、优化器、调度器及全部 48 卡 RNG 和采样状态。每个新增两轮从前一批末轮完整状态继续，保留优化器矩，重设两轮低峰值余弦：LLM `1e-6`、动作专家 `4e-6`、100 步预热，末尾至峰值 1%，两轮为 1,744 步。恢复时使用末轮权重，不切换到历史最佳权重。
4. **检查点与评价。** 每个 epoch 保存完整检查点；只有节点时限保护需要时才保存轮内状态。NAVTEST 依赖各轮完整回执自动放行，主种子 `20261121`、每卡 4 个推理进程、每节点共 32 个 CPU 评分进程，报告 v1 PDMS 与 v2 单阶段 ePDMS。确定不再续训后，提交所有已训练轮次的主种子 NAVHARD。
5. **当前节点安排。** 用户已重新授权训练，当前恢复和续训使用 `dlc1lm9slngzahc4`、`dlcm5crnvab9d4pd`、`dlc1tdyfbfyzmun6` 三台、合计 48 卡。`dlc1cnpg5nenooj4` 已核验并绑定公共主池，可承接评价等公共任务；另外两台运行其他任务的节点保持公共调度。训练 -1100、评价 -1000，遵守不抢占。节点正常保留使用，取消「每接入一台就释放最旧一台」，旧轮换脚本也已禁用自动停止云作业。
6. **执行与验收入口。** [训练授权](stage6/records/training-authorization.json)为 RUN；[当前组合](stage6/records/active-training-cluster.json)记录具体恢复身份；[新节点恢复验收](stage6/records/resumed-new-nodes-accepted.json)确认从第 872 步恢复后，48 卡首步参数探针差异为零；[运行测量](stage6/records/resumed-runtime-profile.json)保留窗口及吞吐。暂停、节点释放和用户取消等待的历史回执保存在 [node-rotation](stage6/records/node-rotation/)，不作为当前调度规则。公共节点监控、自动续训控制器与前台监督继续运行。
7. **自动控制核验。** [续训策略](stage6/records/adaptive-policy-v2.json)、[判定代码](stage6/code/continuation_policy.py)、[六轮门槛测试](stage6/records/first-six-threshold-tests.json)覆盖严格大于、并列、任一指标、早期达标和缺项等待；[优化器及包装调度器恢复检查](stage6/records/extension-optimizer-restore-v3-test.json)核对新增两轮的状态和曲线。
8. **汇总与选模。** 使用 [collect_adaptive_campaign.py](stage6/code/collect_adaptive_campaign.py)，按实际轮数核对 48 卡检查点、采样状态、主种子覆盖及旧基线，生成 [动态主种子结果](stage6/records/adaptive-primary-results.json)和 CSV。NAVHARD 未齐时只标记 PARTIAL，不提前选定新基线；完整后仍要求 NAVTEST 两项不退化且 NAVHARD 提升。结果整合入原 HTML 正式报告。

**临时 8 卡补评。** 用户单独授权 `dlc16bhki3gai6gb` 只跑第 3 轮 NAVTEST，验收后释放。该节点已有公共 worker，补充一组覆盖全部八卡的标准 GPU 卡组后重新核对绑定；使用主公共池明确申请 8 卡、80 CPU、760 GiB、优先级 -1200。推理每卡四进程，总 32 路；v1/v2 各 16 CPU 评分进程。先以同检查点三场烟测，再跑全部 12,146 场并回放核对前三场。预测端每场重置主种子，因此工作分片数量改变不改变种子和输入。旧的未领取第 3/4 轮评价票通过旧依赖状态关闭，后续评价使用 v2 门控，避免同一结果目录被重复写入。临时节点的释放有单独明确授权，不恢复已经取消的按新换旧规则。

续训入口使用隔离的 v3 管理脚本：新两轮批次的正常曲线保持不变，批内中断恢复保留检查点对应的学习率步数；CPU 上以真实 Adam 状态及 AcceleratedScheduler 核对两种恢复情形。当前初始四轮仍使用已固定的 v2 训练入口，代码与配方均未改变。轮末评分判定期间保留训练三节点组合，只有对应的续训或 NAVHARD 已入队后才解除预留；不会中断其他项目的在途任务。

**保留期间的填充。** 用户要求保留节点没有科研任务时保持公共 GPU 填充。公共 `node drain` 会同时停填充，因此等待评分判定改用公共队列中的轻量 CPU 资源预留，GPU 仍由通用 worker 的填充服务管理；不另起填充进程或专用 worker。对应训练或 NAVHARD 入队后预留自动退出，worker 在领取 GPU 任务前停止并核验填充进程退出。当前入口为 [hold_batch_node_v2.py](stage6/code/hold_batch_node_v2.py)，任务和实际填充状态保存在 [node-holds](stage6/records/node-holds/)。

### 6.6 本轮执行结果

精选 65K 组完成四轮训练，以及四轮主种子 NAVTEST、NAVHARD，共八项正式评价，见 [验收汇总](stage6/records/adaptive-primary-results.json)与 [CSV](stage6/records/adaptive-primary-results.csv)。每轮 NAVTEST 覆盖 12,146 场，NAVHARD 覆盖 5,912 分支和 225 对。第 4 轮 PDMS / ePDMS 均未严格超过第 3 轮，自动判定在四轮停止，未启动第 5/6 轮；前六轮的 86 分停止门槛不替代首批判定。

本轮 NAVTEST 最佳为第 2 轮，85.1408 / 85.0464，较旧 nCoC 第 4 轮同主种子低 1.7929 / 1.7408 分。NAVHARD 最佳为第 1 轮 26.0585，较旧基线低 5.2943 分。四轮均未达到替换旧基线的条件，不另补两个种子选取新的正式基线。完整四轮模型、优化器、调度器、48 卡 RNG 及采样状态均保留。

第 2 轮 NAVHARD 两次发生 CPU 进程池异常退出，保留已提交分片后补跑完成；未剔除或替代场景，官方评分公式及聚合不变。增加原生崩溃与逐场诊断，32 场 DSW 单进程回放与正式 32 CPU 并发评分最大差异为 0；根因未确定，未发现 cgroup OOM 计数。详见 [异常处理与验收](stage6/records/navhard-e02-recovery-v2.json)。临时八卡节点已按独立授权释放，三台正式节点正常保留、公共填充开启。

### 6.7 精选组失分复盘

采用主种子逐场对齐，主要比较精选组 NAVTEST 最佳的第 2 轮和纯 nCoC 第 4 轮，同时核对之前的全量混训、相近更新步数的旧权重及精选其他轮次。分析覆盖零分转换、横纵向偏差、NAVHARD 官方两阶段乘积与分支权重、标签转向衔接、优化步数和实际学习率。按任务包内原始记录复核，不改训练或评分口径。详见[正式报告的失分复盘](../doc/work-output/1210-edge-navsim-llm-only/report.html#selected-diagnosis)。

在任务包根目录用系统 Python 分别运行 [diagnose_selected_inputs.py](stage6/code/diagnose_selected_inputs.py) 的 `real`、`short`、`truth` 和 `eval` 四个参数，得到任务内临时表。再运行 [diagnose_selected.py](stage6/code/diagnose_selected.py) 复算[配对统计](stage6/records/selected-diagnosis.json)。加载 `stage6/code/environment.sh`，使用项目解释器 `"$PY" -B stage6/code/replay_selected_actions.py` 复核 [499 对动作标签](stage6/records/selected-action-replay.json)。该回放比较同父场景条件相近的转向样本，未控制全部交通状态，也不衡量模型参数更新的因果效应。

<a id="stage7"></a>

## 第七阶段 · 全量真实 NAVTRAIN 的 nCoC 基线

目标是得到一份训练过程可复现、VLM 可单独复用的 Alpamayo 2 Edge 基线。只训练一组。相对第一阶段纯真实 nCoC，扩大真实训练范围并预先固定六轮训练日程。每轮验收完整检查点后立即提交对应的 NAVTEST，训练继续执行同一条学习率曲线。

### 7.1 训练集与筛选依据

全量 NAVTRAIN 指项目内 TRAIN 和 TUNE（NAVVAL）的并集。两个子集都用于更新权重，TUNE 不再作为独立验证集。采用[原 nCoC 数据索引生成程序](../1127-batch4-edge-navsim-posttraining/code/prepare.py)对两个子集执行同一个 `one_log` 函数得到的完整窗口清单。

| 来源 | 原始候选 | 完整窗口入选 | 剔除 |
| --- | ---: | ---: | ---: |
| [TRAIN](../1127-batch4-edge-navsim-posttraining/work/index/TRAIN.json) | 85,813 | 84,225 | 1,588 |
| [TUNE](../1127-batch4-edge-navsim-posttraining/work/index/TUNE.json) | 17,475 | 17,168 | 307 |
| **合计** | **103,288** | **101,393** | **1,895** |

原规则要求当前帧及前三帧历史可用，未来第 13 帧的时间戳与当前帧相差至少 6.4 秒。从历史第 1 帧到未来第 13 帧，相邻帧必须双向相接，时间差严格介于 0.4 和 0.6 秒之间。沿用历史相机图像存在性和导航指令合法性检查。按原始时间戳对位置做线性插值，对旋转四元数做符号对齐、插值和归一化，得到 0.1 至 6.4 秒的 64 步轨迹。[插值与观测实现](../1127-batch4-edge-navsim-posttraining/code/navsim_data.py)

**计划阶段已只读核对。** 原候选文件及两份清单的 SHA-256 与[原始索引摘要](../1127-batch4-edge-navsim-posttraining/work/index/summary.json)和[第五阶段复核记录](stage5/data/navsim-summary.json)一致。逐条核对 token、日志名、帧索引及子集归属。入选清单无重复，与[剔除清单](../1127-batch4-edge-navsim-posttraining/work/index/exclusions.json)互斥且完整覆盖全部候选。与 NAVTEST 的 token、日志、采集会话交集均为零。原始剔除原因均归入窗口检查，包括历史不连续等情形。此前按四秒规则救回的 935 条也留在本阶段剔除集内。

执行时用脚本合并两份清单，再核对合并前后成员完全一致、总数与唯一数均为 101,393，并保存合并清单及哈希。全体样本等权，按原 nCoC 方式逐轮打乱。训练只使用真实驾驶示范，无 SimScale、CoC、伪标签或根据测试成绩筛选的样本。

### 7.2 单节点训练与检查点

| 项目 | 第七阶段配置 |
| --- | --- |
| 初始化 | NVIDIA 发布的 Alpamayo 2 Edge，首次启动从第 0 步开始，优化器全新初始化。训练种子和数据种子均为 42。 |
| 可训练范围 | 冻结 ViT 和视觉投影层。训练 LLM 骨干、LM head 和原生动作专家，含动作输入输出投影。沿用原图、前长焦裁剪、历史与导航输入。 |
| 监督 | 复用[第一阶段联合前向](code/joint.py)和[原始配置](configs/joint.yaml)。VLM 使用完整的 128 个未来轨迹 token 及原结束标记监督。动作专家对 64 步计算 Flow Matching，读取截至 `future_start` 的已分离 KV，专家梯度不回传 VLM。 |
| 并行与优化 | 单节点 16 PPU 同步 DDP，每卡每次 1 条，累积 4 次，全局 batch 64。FP32 参数、BF16 混合计算、AdamW，所有可训练参数共同做梯度裁剪，阈值 1.0。 |
| 学习率 | LLM 峰值 `3.5e-6`，动作专家峰值 `1.4e-5`。启动前固定完整六轮预算，前 4% 预热一次，随后按一条余弦曲线衰减至各自峰值的 1%。 |
| 存档 | 仅在各轮结束时保存完整检查点，共六份。包括模型、配置、优化器、调度器、训练进度和 16 个 rank 的随机状态。关闭轮内存档及自动清理。 |

按原训练器保留尾批的口径，每轮预计 `ceil(101393 / 64) = 1,585` 次更新，六轮共 **9,510 步**，预热 **381 步**。六个轮末步数依次为 **1,585、3,170、4,755、6,340、7,925、9,510**。启动前用实际分布式加载器核实尾批、分片补齐和总步数，单列补齐数，不计为新增样本。

独立配置 `num_train_epochs=6`、`callbacks.audit.stop_after_epoch=6`、`save_strategy=epoch`、`eval_strategy=no`。原[启动器](code/train.sh)固定了历史 Pod，[旧调度入口](code/campaign.py)固定了每轮 1,317 步且会逐轮停训评测。执行时在第七阶段单独适配启动和调度，使用实际领取任务的已绑定节点，一次启动连续跑完六轮。核对第 3 轮到第 4 轮的实际学习率，预热后不得上调或重置。异常中断仅从本组最近完整轮末检查点恢复，沿用原六轮调度进度，未完成的一轮重跑。第一轮存档前中断则从发布权重重启。

### 7.3 逐轮入队与交付

1. **执行前检查。** 获得执行指令后，在任务包 `stage7/` 下保存独立配置、代码、合并索引、运行记录和产出。DSW 单卡用 TRAIN、TUNE 各自的真实样本核对原版输入和监督一致性、冻结范围、梯度隔离和检查点重载。公共主池单节点 16 卡短测核对采样、尾批、轮末恢复和学习率连续性，调试权重与正式训练隔离。
2. **训练与监控。** 按公共池流程核对节点身份和剩余时限，以最高优先级提交单节点独占 16 卡任务，使用公共监控设施前台监督，检查起步更新、各轮完成回执和六份检查点的可恢复性。六轮训练与学习率曲线在启动前固定。[公共池流程](../../compute-pool/README.md)
3. **逐轮入队。** 每轮结束后，确认完整检查点已保存，再自动以最高优先级提交该轮独立 NAVTEST 任务。空闲兼容节点领取后可与训练并行。各轮主种子 `20261121`，使用相同的 12,146 个场景，按原 nCoC 导航直接预测单条轨迹，复用预测同时算 v1 PDMS 和 v2 单阶段 ePDMS。每个 16 卡评测节点每卡 4 个推理进程，v1、v2 各 16 个 CPU 评分进程，共 32 路流水线评分。
4. **验收与汇报。** 逐轮核对检查点、种子、清单指纹及两版分数，要求每版完整覆盖 12,146 个唯一场景。汇报六轮全部成绩和相对[原 nCoC 第 4 轮同种子基线](records/navtest-epoch-04.json)的差值，整合到[正式报告](../doc/work-output/1210-edge-navsim-llm-only/report.html)。预先将第 6 轮作为默认交付权重，另列各指标最高轮次供参考，不根据 NAVTEST 自动换权重或续训。保留六轮检查点，并核对第 6 轮 VLM 可独立加载，供后续动作头研究使用。

### 7.4 执行记录

- 合并清单已经按原始候选、完整窗口索引和剔除记录复核。DSW 训练使用两个子集各一个样本完成两步，检查点重载后跑通 3 场 NAVTEST 双评分。动作专家损失单独反传时只有专家收到梯度。视觉骨干和投影层共 443 个张量保持发布权重。[清单验收](stage7/records/data.json) · [单卡回执](stage7/records/dsw.json)
- 短测、正式训练及逐轮 NAVTEST 使用同一个公共池任务组 `edge1210-s7-navtrain-b64-v2` 和最高优先级 `-1200`。16 卡短测使用 81 条样本，按 2 轮完整日程从第一轮存档恢复到第二轮。正式训练依赖短测进程成功退出和验收通过，从 NVIDIA 发布权重初始化。训练任务的父进程持续检查已写完的轮末回执，每个轮次以固定任务 ID 自动入队，空闲兼容节点可领取。[短测队列](stage7/records/queue-v2-smoke16.json) · [正式训练队列](stage7/records/queue-v2-train-a1.json) · [当前进度](stage7/records/live.json)
- 首次 16 卡短测在首步前遇到共享盘不支持数据加载器的 Unix 套接字。已按任务进程组核查并结束本组故障短测，保留失败回执。新入口沿用原 nCoC 的节点本地 `/dev/shm` 放置进程临时文件，权重、索引和训练产出仍在共享盘。[修复入口](stage7/code/entry_v2.sh)
- 修正后的短测在 `dlc1lm9slngzahc4` 从第 2 步完整检查点恢复，确认参数继续更新并完成第 4 步。正式训练在同一节点从第 0 步启动。实际加载器每 rank 每轮 6,338 个微批，轮尾剩两次累积，分布式采样补齐 15 个位置。唯一训练样本仍为 101,393 条。实跑配置确认 1,585 步每轮、9,510 步总计，预热 381 步。[恢复短测](stage7/records/smoke16-v2.json) · [正式训练配置回执](stage7/runs/navtrain-b64-e06/train/layout.json)
- 正式训练连续完成六轮。逐轮保留完整检查点，实测第 3 轮末至第 4 轮首步的 LLM 学习率从 `1.88159e-6` 降到 `1.88100e-6`，第 6 轮末为 `3.50001e-8`。第 6 轮权重关闭动作专家后通过 VLM 独立加载和有限输出检查。[训练回执](stage7/records/train-complete.json) · [第 6 轮检查点](stage7/runs/navtrain-b64-e06/train/checkpoint-9510/) · [VLM 重载回执](stage7/records/vlm-reload-e06.json)
- 六轮 NAVTEST 均在对应检查点就绪后自动入队并完成。逐轮核对两版评分表的 12,146 个唯一场景及主种子，确认推理每卡 4 进程与 32 路 CPU 评分有并行重叠。第 6 轮两项均为本阶段最高，PDMS 为 86.7057，单阶段 ePDMS 为 86.6369。较同种子旧 nCoC 第 4 轮分别低 0.2280 和 0.1503 分。[逐轮正式成绩](../doc/work-output/1210-edge-navsim-llm-only/report.html#full-navtrain)

#### 六轮训练与测试损失复核

本次另行授权对六份已完成的检查点做前向评测。原训练关闭了在线验证，配置中的验证入口指向 NAVTRAIN。复用原 6.4 秒完整窗口筛选和联合 SFT 损失，对 NAVTEST 合格的 11,989 个场景以及从 NAVTRAIN 固定抽取的 4,096 个样本重算每轮轨迹 CE 和动作专家 Flow Matching 损失。NAVTEST 另有 157 个场景未通过完整时间窗口检查，驾驶评分仍使用全部 12,146 场。[筛选程序](stage7/loss/prepare_loss.py) · [清单回执](stage7/loss/data.json)

六轮使用相同的图像、轨迹标签、每场景独立且跨轮固定的噪声与采样时刻。逐场景复用冻结视觉特征，抽查与原生前向的两支损失一致性。DSW 冒烟后以最高优先级 `-1200` 提交公共主池单节点 16 卡评测，按场景分片。比较同一批样本上的训练与测试损失趋势，按采集会话配对重采样估计变化范围，与驾驶评分一起判断过拟合迹象。[计算入口](stage7/loss/measure.py)

复核已完成。16 卡合计计算 96,510 个样本与检查点组合，单卡冒烟与正式复算的 8 个重合样本两支损失完全一致。第 6 轮测试轨迹 CE 为 1.48224，动作头损失为 0.26133。两者逐轮下降，后期降幅收窄。第 5 至第 6 轮有 43/44 个采集会话的轨迹 CE 下降，32/44 个的动作头损失下降。[损失曲线与结果](../doc/work-output/1210-edge-navsim-llm-only/report.html#navtrain-loss) · [统计回执](stage7/loss/summary.json) · [公共池回执](stage7/loss/live.json)

<a id="stage7-extension"></a>

### 7.5 从第 6 轮低学习率续训两轮

保留第 6 轮作为可独立复用 VLM 的六轮基线。另开一个续训分支，检验小幅提高学习率后，能否保住行驶进度的收益并减少越界、责任碰撞导致的零分。第 7、8 轮连续训练，**第 8 轮结束即停止**。评测结果用于比较，基线选择由用户决定。

#### 恢复与训练配置

- 从[第 6 轮完整检查点](stage7/runs/navtrain-b64-e06/train/checkpoint-9510/)恢复模型、AdamW 一二阶矩和步数、Trainer 进度及 16 个 rank 的随机状态。沿用种子 42，从第 7 轮的数据顺序开始。原六轮目录作为只读输入，新配置、训练日志、检查点、评测结果和回执归 `stage7/extension/`。
- 沿用[原六轮配置](stage7/runs/navtrain-b64-e06/config.yaml)与[101,393 条完整真实轨迹](stage7/records/data.json)。单节点 16 卡，每卡 1 条，累积 4 次，全局 batch 64。冻结 ViT 和视觉投影层，训练 LLM、LM head 和动作专家。仅用轨迹监督，动作头梯度与 VLM 隔离，全局裁剪阈值 1.0。
- 每轮 1,585 步，新增 3,170 步。仅在第 11,095 和 12,680 步保存两份完整轮末检查点。按[前六轮实测](stage7/records/live.json)约 3.32 秒/步估算，新增训练约 2 小时 56 分钟，排队、启动、存档和评测耗时另计。

#### 学习率与恢复检查

读取原调度器末值，从第 9,511 步启用独立的两轮曲线。前 100 次更新从原末值线性升到峰值，随后连续余弦衰减至原末值。动作专家学习率始终为 LLM 的 4 倍。LLM 峰值接近第 6 轮开始时的 `2.87e-7`。[六轮训练回执](stage7/records/train-complete.json)

| 实际更新位置 | 累计步数 | LLM 与 LM head | 动作专家 |
| --- | ---: | ---: | ---: |
| 续训首步 | 9,511 | `3.5e-8` | `1.4e-7` |
| 预热第 100 步 | 9,610 | `3.0e-7` | `1.2e-6` |
| 第 7 轮末 | 11,095 | 约 `1.743e-7` | 约 `6.971e-7` |
| 第 8 轮末 | 12,680 | `3.5e-8` | `1.4e-7` |

调度按实际更新前的参数组学习率验收。令续训步号 `t = 全局更新步号 - 9510`，线性段进度为 `(t - 1) / 99`，余弦段进度为 `(t - 100) / 3070`。第 7 轮末若发生中断，从完整检查点恢复后直接执行第 11,096 步，沿用同一曲线的剩余部分。参考[已有优化器恢复实现](stage6/code/adaptive_train_v3.py)，按本次起点和末值适配。

#### 调度、评测与交付

1. **执行前验证。** 获得执行指令后，先用 DSW 验证学习率边界与恢复逻辑，再用公共池 16 卡短测核对优化器恢复、轮末保存和跨轮续接。短测单独落盘。正式训练与评测沿用公共主池最高优先级 `-1200`，使用公共监控设施前台等待，启动 7 分钟后复查训练步速、学习率、损失与梯度。
2. **每轮自动入队。** 第 7、8 轮完整检查点各自就绪后，立即提交主种子 `20261121` 的 NAVTEST。生成单条轨迹并评分，同时用同一个进程加载的权重和视觉特征，在 11,989 个 6.4 秒标签完整场景上补算轨迹 CE 和动作头 Flow Matching 损失。噪声与采样时刻复用六轮损失复核口径。第 7 轮评价可与第 8 轮训练并行。第 6 轮复用[已有主种子回执](stage7/records/navtest-e06.json)，补评种子仅产出驾驶评分。
3. **三种子比较。** 以 NAVSIM v2 为主要目标，按第 7、8 轮主种子单阶段 ePDMS 选择续训候选。同分时比较 v1 PDMS，两项都相同则选第 8 轮。用未舍入值判断。第 6 轮及续训候选均按三个种子等权平均，与旧 nCoC 第 4 轮的 **87.5687 PDMS / 87.4518 ePDMS** 比较。[旧主种子](records/navtest-epoch-04.json) · [第二种子](stage4/records/navtest-plain-20261122.json) · [第三种子](stage4/records/navtest-plain-20261123.json)
4. **验收与报告。** 沿用第 7.3 节的单轨迹直出、每卡 4 个推理进程及共 32 路 CPU 评分。每项任务核对权重、清单指纹、种子、双评分及 12,146 个唯一场景。按检查点与种子去重，失败后仅补缺项。报告列第 7、8 轮主种子成绩，三组权重的三种子均值和差值，并复核零分场景数、可行驶区域合规、责任碰撞与行驶进度。逐种子明细归回执，注明续训候选的选择依据。
5. **第二种子八轮曲线。** `20261122` 双评分覆盖第 1 至 8 轮，复用已验收的第 6 轮。新增 7 项用次高优先级 `-1199` 入队，仅执行驾驶评分。第 8 轮完整检查点写好后解除队列依赖。续训候选复用这条曲线对应轮次的第二种子，再补第三种子 `20261123`。[第 6 轮既有回执](stage7/extension/records/navtest-e06-s20261122.json) · [第二种子调度](stage7/extension/seed22.py)

DSW 单卡和 DLC 16 卡恢复检查均通过。16 卡在第一轮新增存档后重启，继续使用原定的剩余曲线。正式续训已在 `dlcw7ybd7pcjmbu1` 从第 9,510 步恢复，语言骨干、LM head、动作头的 AdamW 步数均为 9,510。早期复查确认全局 batch 64、损失与梯度有限，并在第 9,610 步达到峰值。原通用布局回执的 `warmup_steps` 来自 HF 默认参数，实际续训预热以恢复回执中的 100 步与逐步日志为准。[单卡验收](stage7/extension/records/smoke-1.json) · [16 卡验收](stage7/extension/records/smoke-16.json) · [早期复查](stage7/extension/records/early-check.json) · [正式训练队列](stage7/extension/records/queue-train-a1.json) · [公共池状态](stage7/extension/records/live.json)

主种子同进程评价在 DSW 用第 6 轮权重完成 3 场真实 NAVTEST 冒烟。生成轨迹逐值等于原全量评测存档，逐场两项损失也等于先前独立复算的结果。[联合评价回执](stage7/extension/records/smoke-eval.json)

续训到第 12,680 步结束。两份新检查点均含优化器、调度器和 16 份随机状态。学习率逐步复核通过，首步 `3.5e-8`，第 100 步达到 `3e-7`，末步回到 `3.5e-8`。主种子及 `20261122` 的两项分数均以第 7 轮最高。第 8 轮主种子两项测试损失更低，ePDMS 零分场景由第 7 轮的 902 增至 954。第 7 轮三种子均值比第 6 轮高 0.1646 PDMS 和 0.1377 ePDMS。公共池已验收全部任务。[训练回执](stage7/extension/records/train-complete.json) · [双评分和测试损失汇总](stage7/extension/summary.json) · [正式报告](../doc/work-output/1210-edge-navsim-llm-only/report.html#navtrain-extension)

### 7.6 新 nCoC 第 7 轮跨基准补评

使用 `checkpoint-11095` 和主种子 `20261122`，11 个分片以普通优先级 `100` 提交公共主池，每片申请一台 16 卡节点。20261122 已验收的 NAVTEST 分数复用。三个基准分别由同权重和同种子的 DSW 实跑回执放行。[清单](stage7/benchmarks/e07-s20261122/plan.json) · [队列回执](stage7/benchmarks/e07-s20261122/records/)

| 基准 | 全量覆盖 | 节点分片 | 评测口径 |
| --- | ---: | --- | --- |
| NAVHARD | 5,912 场、225 对 | 1 | 反应式 IDM，评两阶段及总 ePDMS。每卡 4 个预测进程，32 路 CPU 流水线评分。先查复用，仅在缺少同权重同种子回执时补跑。 |
| HUGSIM | 436 场 | 88、87、87、87、87 | 团队航向修正版 `corrected_heading_v1` 的单路历史对照入口，每卡一场并发，iLQR 保留 50 毫秒时限。按全量场景等权汇总 HD-Score。 |
| AlpaSim eval875 | 875 个起点 | 175、175、175、175、175 | 团队 0.197.0-ppu22 官方评估器，录制导航、单候选和 199 步上限。沿用已验收的 nCoC 导航直接规划策略及团队单模型多路入口。汇总全量 Scene Score 与 At-fault Incident Distance。 |

HUGSIM 与历史 436 场清单逐项匹配。AlpaSim 复用已交接的 875 起点清单，逐条核对团队 eval875 CSV。两种五分片方案均核对无重复漏项。队列依可用节点动态领取，每个分片独立存档。正式汇报附权重、种子、清单及各分片回执。

**补评已完成。** 缺少同权重同种子的 NAVHARD 回执，补跑全量后得到两阶段 ePDMS **37.0286**，第一阶段 80.9064，第二阶段 46.0180。HUGSIM 航向修正版 HD-Score **0.4785**。AlpaSim 875 场经官方评估器全量合并，Scene Score **0.6548**，平均责任事故间距 **1.2849 km**，106 场发生责任事件，875 场均有距离指标。此前选模和损失诊断使用 `20261121`，本批及后续主种子为 `20261122`。[NAVHARD 回执](stage7/benchmarks/e07-s20261122/records/navhard-00.json) · [HUGSIM 回执](stage7/benchmarks/e07-s20261122/records/hugsim-accepted.json) · [AlpaSim 回执](stage7/benchmarks/e07-s20261122/records/alpasim-accepted.json) · [公共池回执](stage7/benchmarks/e07-s20261122/records/live.json) · [正式报告](../doc/work-output/1210-edge-navsim-llm-only/report.html#navtrain-cross-benchmark)

NAVHARD 单卡冒烟修复了启动模块同名冲突，原未领取队列项归档后以原优先级补交。AlpaSim 全量聚合启用团队 CPU 库初始化后通过，沿用各分片的原始评分明细。[NAVHARD 重验日志](stage7/benchmarks/e07-s20261122/smoke-navhard-v2.log) · [AlpaSim 聚合入口](stage7/benchmarks/e07-s20261122/aggregate_alpa.py)

### 7.7 新 nCoC 第 7 轮三种子补评记录

`checkpoint-11095` 当时使用 `20261122`、`20261123`、`20261124` 三个评测种子，主种子为 `20261122`。

| 基准 | 同权重历史成绩复用 | 本次补跑 | 每种子覆盖 |
| --- | --- | --- | ---: |
| NAVTEST v1 PDMS、v2 单阶段 ePDMS | 20261122、20261123 | 20261124 共用一次推理 | 12,146 场 |
| NAVHARD 两阶段 ePDMS | 20261122 | 20261123、20261124 各一个分片 | 5,912 场、225 个配对 |

三个新增分片使用公共主池普通优先级 `100`，每片一台 16 卡节点。沿用轨迹直出，每卡 4 个推理进程和 32 路 CPU 流水线评分。NAVTEST v1 与 v2 共用预测，分别用 16 路 CPU 评分。NAVHARD 沿用反应式 IDM 及官方配对聚合。新分片通过同权重、同种子单卡冒烟后放行。核对完整覆盖、分数及输入清单后，按种子等权汇总，保留逐种子成绩和选模时的历史口径。

**三种子已补齐。** NAVTEST v1 PDMS 均值 **87.6145**、v2 单阶段 ePDMS 均值 **87.4130**，NAVHARD 两阶段 ePDMS 均值 **34.0011**。逐种子的 NAVTEST 均核对了两版场景清单及场景分数，NAVHARD 均核对了 225 个配对的官方聚合回执。[逐种子成绩](stage7/benchmarks/e07-three-seeds/records/accepted.json) · [公共池回执](stage7/benchmarks/e07-three-seeds/records/live.json) · [正式报告](../doc/work-output/1210-edge-navsim-llm-only/report.html#navtrain-three-seeds)

### 7.8 新 nCoC 第 7 轮 20261125 补评

`checkpoint-11095` 增补种子 `20261125` 的单独成绩。两个分片均用共享主池普通优先级 `100`。NAVTEST 分片复用同一批 12,146 条预测计算 v1 PDMS 和 v2 单阶段 ePDMS。NAVHARD 分片计划覆盖 5,912 场和 225 个官方配对，评两阶段 ePDMS。沿用每卡 4 个推理进程和 32 路 CPU 流水线评分。

**调整后验收。** `20261125` 的 NAVTEST v1 PDMS 为 **83.1768**，v2 单阶段 ePDMS 为 **82.1396**，覆盖 12,146 场。NAVHARD 按指令停止，远端核验该分片进程组已清空。[NAVTEST 回执](stage7/benchmarks/e07-s20261125/records/navtest.json) · [撤下回执](stage7/benchmarks/e07-s20261125/records/navhard-withdraw-remote.json)

### 7.9 新 nCoC 第 7 轮补测种子

从 `20261126` 起依次新增 NAVTEST 种子。每个种子执行一份全量 NAVTEST 双评分，按未舍入的结果判断。首个 PDMS 和单阶段 ePDMS 均达到 **87.0** 的种子停止搜索并追加一份同种子的全量 NAVHARD。两个基准沿用 §7.7 的评测口径、16 卡资源及普通优先级 `100`。记录所有试过的种子、双评分及晋级依据。

**已验收。** 首个新增种子 `20261126` 达标。NAVTEST v1 PDMS **87.3112**、v2 单阶段 ePDMS **87.5939**。同种子 NAVHARD 两阶段 ePDMS **39.0606**，第一阶段 79.4885，第二阶段 49.9362。NAVTEST 核验 12,146 个场景，NAVHARD 核验 5,912 个场景和 225 个配对。[成绩与阈值回执](stage7/benchmarks/e07-seed-search/records/accepted.json) · [公共池回执](stage7/benchmarks/e07-seed-search/records/live.json) · [正式报告](../doc/work-output/1210-edge-navsim-llm-only/report.html#navtrain-seed-search)

### 7.10 新 nCoC 第 7 轮 NavSafe-∞

使用 `checkpoint-11095` 和主种子 `20261122`。沿用第 4 轮 NavSafe-∞ 的 280 个场景、团队 NuRec 26.10 渲染、LQR 闭环、官方评分器和每卡一路的并发配置。两场单卡冒烟通过后放行一个 16 卡全量任务，优先级为普通 `100`。

本次允许 `dlc1kgae4r1bi2iq`、`dlc1tbxednwlxv82`、`dlcvy04jvbvkwf4k`、`dlcw7ybd7pcjmbu1` 四台领取。共享队列检查本次任务的节点本地标记，启动时复核绑定的 JobId 和容器名。

两场单卡冒烟均完成评分。全量任务 `edge1210-s7-e07-s20261122-navsafe` 已提交公共主池。[冒烟回执](stage7/benchmarks/e07-s20261122-navsafe/records/smoke.json) · [任务单](stage7/benchmarks/e07-s20261122-navsafe/records/queue.json) · [提交验收](stage7/benchmarks/e07-s20261122-navsafe/records/queue-state.json)

### 7.11 原始 Alpamayo 2 Edge 的 NavSafe-∞ 主种子复评

用 NVIDIA 发布权重和主种子 `20261122` 复评。沿用原始模型种子 `0` 正式运行的 TRACE 官方模型适配、280 场景、NuRec 渲染、LQR 闭环和评分器。全量评测用一个 16 卡分片，普通优先级 `100`，复用 §7.10 四台获准节点的领取标记。用一个已编辑场景完成同种子单卡冒烟，再放行全量任务。[种子 0 验收](../../TRACE/1210-batch1-pufferdrive_teacher/output/navsafe-edge/dlc-full280/ACCEPTANCE.json)

主种子的编辑场景冒烟已通过官方评分，原始权重路径、适配器和评测配置均已核对。四台获准节点都可读取原始权重和领取标记。全量任务 `edge1210-original-edge-navsafe-s20261122` 已入队。[冒烟回执](stage7/benchmarks/original-edge-s20261122-navsafe/records/smoke.json) · [任务单](stage7/benchmarks/original-edge-s20261122-navsafe/records/queue.json) · [提交验收](stage7/benchmarks/original-edge-s20261122-navsafe/records/queue-state.json)

全量任务按用户指示从队列撤下，撤下时尚未被领取。单卡冒烟记录留档。[撤下回执](stage7/benchmarks/original-edge-s20261122-navsafe/records/withdrawn.json)
