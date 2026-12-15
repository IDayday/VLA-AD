# 全量拟合 G2 学生的动作采集和 FIT 原生标注

仅采集在 72,075 个 A 场景拟合的 G2 winner 生成器。使用固定种子 271011 和 271012，复用小面板的已签名因果视觉特征、查询和过去状态，每批 32 场，以单线程 CPU FP32 重放冻结前向。动作、打分器输入和原始 logits 分别为 `[N,64,8,3]`、`[N,64,224]` 和 `[N,64,2]`。每个权重文件、训练回执、特征回执、面板名单和三个输出逐项绑定 SHA-256。数据依原 token 顺序写入 `runtime/edge-full-support/{fit,design,confirm}/sft-g2/winner-{271011,271012}`，接受回执最后发布。

覆盖 FIT 5,120、DESIGN 1,536 和 CONFIRM 1,536。CONFIRM 在研究决策回执 `runtime/edge-full-support/design/freeze.json` 写好后才访问观测，并在自身回执记录冻结文件 SHA-256。FIT 按种子、槽位顺序构造 128 候选的原生菜单，列名为 `sft-g2.{seed}.{slot}`。两节点分别执行 v1、v2，每个协议由正式评分器重放 655,360 条实际动作，并逐场选一个固定槽与原生单轨入口对照。接受回执为 `runtime/edge-full-support/fit/native-{v1,v2}/complete.json`。 [DSW 真实工程门](../runtime/edge-full-support/engineering-dsw/complete.json) · [入口](../src/edge_proposals/full_support_capture.py)

DSW 首先在小面板已有两份 G2 权重上重放 32 个真实 FIT 输入，以校验同一个全量加载和采集入口。单线程两次重放均逐位一致，原部署各协议和平均首选均一致。旧采集中种子 271012 已在单线程完成，三个数组完全逐位相同。另一种子曾用四线程，轨迹、latent、原 logits 的最大差分别为 3.81e-6、2.38e-6、2.92e-6。两版实机重放各覆盖四场共 512 条动作，抽查槽的所有原生指标误差为零。该工程门用于校验接口，正式结果依赖两份全量权重各自的验收回执。

## 72,075 场同权重 G2 winner 的动作与冻结 World4Scorer 输出

全部 A 先按原始录制、帧号与 token 分为 16 个固定且互不重叠的分片，仅用全 A 拟合的 G2 winner-271011。分片产出 `actions.npz`（含 `tokens`、`poses`）、`latent.npy`（学生打分器的 224 维输入）、`original-logits.npy` 和验收回执。5,120 个同权重的优先场景沿用已验收的动作、latent、原始 logits。正式绑定从中抽取四个完整的32场批次，由全量观察入口重放后逐位复验。 [固定行动分片清单](../runtime/edge-scale-support/plan/complete.json) · [行动分片入口](../src/edge_full_support/scale_capture.py)

冻结 World4Scorer 按完整 64 个候选动作读取候选条件状态，保存两个归一化分值、评分层之前 256 维 FP32 状态和六项 FP32 logits。候选状态对应 `future_predictor(position_embedding, scene)+ego`，即原生 `scorer` 第二个实参。重放仍输入相同动作与候选状态。每个正式作业在 16 个物理 PPU 对八场样本重复保存、回读并复算，在六项原始 logits、全排序和首选逐位复验后继续。每分片的 `teacher-values.npz`、`teacher-latent.npy`、`teacher-logits.npy` 原子提交并由 `teacher-complete.json` 签名。 [World4Scorer 评分与状态采集入口](../src/edge_full_support/scale_capture_teacher.py)

工程样本来自八个不同录制的真实 FIT 场景，使用此前小面板训练的固定 G2 winner-271011 动作检验接口。实测六项 logits 全部逐位重现，两个口径全排序与首选相同，软分也逐位复现其正式小面板存档。工程样本的生成器与此处全 A 生成器分别绑定各自的已训练权重。 [DSW 已签名样本](../runtime/edge-scale-support/engineering-dsw/complete.json)

两个节点的独立 CPU 槽均在执行已开始的正式 NavHard 评分时，发布版首窗用真实 16 PPU 复评分片 00、01，并使用其单独分配的 48 核完成小面板输出与前 8 个动作分片。16 卡状态回放和两版完整排序均逐位通过，随后正式接受 9,010 场。下一窗在同一节点实算 02–07 的 27,030 场，分别划 48 核用于 16 个复评进程和冻结 World 学生的原生评估。 [真实首窗回执](../runtime/edge-scale-support/work/c4-edge-1204-scale-pipeline-first-v1/complete.json) · [混合提交定义](../records/edge-cluster/tasks/c4-edge-1204-scale-teacher-release-cowindow-v2.json)

前半 36,040 个场景全部通过，CPU 侧的 World 学生原生开发与冻结后 NAVTEST 流水线在同一计算窗正常退出。G2 节点继续正式 HUGSIM 和 World NavHard，未领取的 08–15 动作采集与首对 W4S 重标迁往发布版节点。5,120 场的两版原生重放仍分别绑定原节点，CPU 菜单优先级提高至 −17，两版重放提高至 −16。保留旧任务定义及其 SHA，并从原定标准输出目录核验结果。 [混合工作释放回执](../runtime/edge-proposal-transfer/full/evaluation-v1/priority-cpu-window-released.json) · [后半迁移及小面板优先级回执](../runtime/edge-scale-support/tail-redispatch.json)

16 个动作分片和 16 个 W4S 分片均覆盖同一 72,075 场 A 组。全量拟合的 5,120 个重复场景在动作、学生 latent 和原 logits 上逐 token 逐位相同。5k 的两个原生 FIT 回执接受后，发布版节点先计算固定的八个校准评分头，再让余下 W4S 继续。全量原生重放保留已经领取的两份单分片任务，其余 30 个分片×协议任务归入 7 条正常释放的纯 CPU 队列，均按原菜单和正式单轨对照规则产出。 [全量原生分组](../runtime/edge-scale-support/native-batch-dispatch.json) · [两版原生分组入口](../src/edge_full_support/scale_native_batch.py)

发布版首组在 108 核、三路下对 1,153,280 个候选动作完成原生重放，耗时 249.74 秒。每场单轨抽查的最大误差为零。正式 96 核 HUGSIM 领取后，发布版的两个未领组改为 72 核两路，与 G2 的并行度一致，继续沿用原有分片和协议归属。 [首组正式回执](../runtime/edge-scale-support/work/c4-edge-1204-scale-native-release-batch-00/complete.json) · [发布版资源调整](../runtime/edge-scale-support/native-release-reflow.json)

G2 的首个两路组也接受 1,153,280 个候选动作，耗时 360.51 秒，逐场单轨对照最大误差为零。每路在其各自的 CPU 亲和性内使用 34 个原生重放工作进程，可与同节点的正式 HUGSIM 持续并行。全量动作与冻结 World4Scorer 标签的总回执均证实相同的 72,075 个唯一 A 场景。 [G2 实机回执](../runtime/edge-scale-support/work/c4-edge-1204-scale-native-sft-g2-batch-00/complete.json) · [全量动作验收](../runtime/edge-scale-support/actions-complete.json) · [全量 W4S 验收](../runtime/edge-scale-support/teacher-complete.json)

07:36 UTC 两协议全量原生重放补齐。独立读回每版 72,075 个唯一 A 场景、4,612,800 个有序候选及逐文件 SHA，单轨抽查的最大误差均为零。随后在 G2 完成全量训练数据包及候选状态包，发布版节点保留实际评分头拟合工作。 [末组分流](../runtime/edge-scale-support/native-tail-reflow.json) · [两版监督打包验收](../runtime/edge-scale-support/packed/complete.json) · [候选状态打包验收](../runtime/edge-scale-support/context/complete.json) · [聚合与训练优先级调整](../runtime/edge-scale-support/critics-priority-redispatch.json)

发布版的 Base 五臂全量实际拟合用 48.54 秒，Aux 三臂用 83.25 秒。已复核八份权重的 SHA，各臂均使用 72,075 个场景与 12 个 epoch。同一 G2 CPU 节点先分配两路各 34 个原生工作进程对每组 B 做双协议评分，输出后才冻结方法与每臂的风险混合系数。正式 NAVTEST 两个协议均重读同份已冻结预测文件。 [Base 权重验收](../runtime/edge-scale-support/trained/base-complete.json) · [Aux 权重验收](../runtime/edge-scale-support/trained/aux-complete.json) · [B 成对评分调度](../runtime/edge-scale-support/scale-b-native-redispatch.json) · [正式两协议成对入口](../src/edge_full_support/scale_test_pair.py)

两组的 B 提名均通过预先规定的 NAVTEST 双门。Base 的 `nativeS-softS-l0` 取得 PDMS 93.72356 与含跨帧舒适度的 ePDMS 91.30251。Aux 的 `six-components-l0` 取得 93.82224 与 91.49278。每组的双协议都重放同一个冻结模型的同一份预测，覆盖全部 12,146 场，其中 v2 的跨帧舒适度有 10,040 个有效场景。 [Base 官方成对回执](../runtime/edge-scale-support/evaluation/base/TEST/pair-complete.json) · [Aux 官方成对回执](../runtime/edge-scale-support/evaluation/aux/TEST/pair-complete.json)

5k 新策略导出首次在官方观测前向完成后因缺少 JSON 导入退出。修复从独立入口为原函数提供 JSON 序列化，不修改原源码或已签的权重、评审指标、冻结回执。冻结后分别在 TEST 和 NavHard 各取一批 32 个真实场景，六个已锁策略生成完整的动作 JSON 后回读，token 和 FP32 轨迹都逐项一致。 [修复入口](../src/edge_full_support/calibration_export.py) · [TEST 工程回执](../runtime/edge-full-support/engineering/full-evaluation-json/TEST/complete.json) · [NavHard 工程回执](../runtime/edge-full-support/engineering/full-evaluation-json/NAVHARD/complete.json)
