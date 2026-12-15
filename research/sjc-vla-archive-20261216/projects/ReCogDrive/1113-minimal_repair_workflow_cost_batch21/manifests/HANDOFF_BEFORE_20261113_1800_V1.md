# 第21批当前接续

用户已授权执行。两组正式配置：G1初始三档＋A64_WARM、G2仅初始三档，均D48/K32/λ1，种子20261027，A原生初始化DIRECT3四轮固定E4、F原生Nav1四轮以完整TUNE E0—E4选模。不能读TEST选epoch，也不能沿用历史A/F权重。两组自身反馈，最终全三集合五噪声精确混合EC。成本区分冷启动完整构建、旧资产后增量、实际去重支出，终评另账，Profiler只短探针，统计开关DSW及真实16卡≤2%。

调度：原四组长训继续0/1/10/11；本批CPU准备25、就绪GPU30，优先于80的推理真16工程和150+的常规完整验证。新实例dlc11xxbm3ynxl7w、dlc1n1uk23b5iyuu仍由公共等待器监控，接入后空闲资源先本批，不永久绑定节点。用户已停止dlc1b3jx8r6ih2eb，不得恢复。四组长训及两组新增资源观察由B16/CPT协调，见该目录CURRENT_HANDOFF和最新工具快照。

用户已明确：第19批七条工作流全部完成不重跑；不为当前四组充分预算长训额外再加四条修复工作流。

## 已做

- 完整阅读本批PLAN，原文备份manifests/PLAN_BEFORE_EXECUTION_V1.md，追加执行授权与调度澄清；resources/EXECUTION_AUTHORIZATION_V1.json及USER_REMAINING_SCOPE_CLARIFICATION_V1.json。
- 原方法及数据身份DSW CPU核验通过；正式公共CPU任务b21_asset_inventory_v1已完成，manifests/ASSET_INVENTORY_V1.json存在。不是方法成本／模型重建完成。
- 从实际主K32目录完整复制125个冻结训练依赖至frozen/main_train_v1，记录manifests/FROZEN_MAIN_TRAIN_SOURCE_V1.json；不使用E1或另建对照库。
- b21_common_v1已提交且冻结；其setup最初指向B16辅助冻结目录，生产不要调用它。新b21_native_setup_v1专用入口精确导入本批冻结主方法源，只在进程内重设TASKROOT及运行缓存位置。
- code/b21_auxiliary_probe_v1.py在DSW单卡执行：原生A、两场景33候选、真实目标、前后向＋优化器短FLOPs探针；三次交错开／关计数块，默认每块32更新，固定完整状态和RNG。终端session71431；结果engineering/A_DSW_PROFILE_V1.json。该探针绝不是正式A训练，权重不用于G1/G2。
- code/b21_flop_counter_v1.py是短探针原型：记录PyTorch2.4已注册算子FLOPs、输出元素级估计及未知算子。**估计项尚未算最终完整FLOPs，特别是reduction/norm等需要根据输入元素数完善，不可直接把registered/elementwise相加称全量精确FLOPs。** Formal统计只用CPU整数计数／阶段边界，不开Dispatch/Profiler。

## 仍待准备／执行

1. 完成A/GT/F/原图前缀的真实DSW梯度、FLOPs覆盖、统计开关吞吐及原方法数值一致性；完成真实16卡工程门，再正式任务。
2. 必要的公共前置P0原图特征与Base；S0失败3926原集合核验、初始三档共用，G1再A64。旧数据可精确复用，但缺失可拆成本不能按历史混合318GPUh硬分；需要最小范围独立计量。
3. P1只保留真正参与选点的S0评分和必要端点；源码旧optimize会额外生成每cap选中端点的S1—S4及GT_reference，并另做transfer。经静态核实它们不影响cap/step选取与配对资格，可在新版本省去，必须保留核心Adam/clip/采样/选择目标。G1初始是r002，A64是r006，冻结完整来源在reproduction_v1/source/00与02/03。G2绝不可读A64端点。
4. 独立重拟两套库并取得各自TRAIN全部33×5真反馈与teacher32；正式A各四轮，冻结A E4，TRAIN/TUNE摘要，F保存E0—4选择与训练，按需生成TUNE实际选中分支5噪声并重算EC，避免全TUNE×33反馈。最终补TRAIN/TEST，完整科学／FLOPs／成本／报告验收。

本批正式报告doc/work-output/1113-minimal_repair_workflow_cost_batch21/minimal_workflow_cost.html尚未生成；不要伪称已有完整成本。资源释放额外依赖acceptance/FINAL_DELIVERY_V1.json，已加入B19动态关闭依赖及CPT最终关闭前置记录。当前四组长训不得受本批代码准备／入队影响。


## 2026-11-13 13:40 UTC 进展
- 用户已明确“只接续既有未完成任务，七条已完成的不重跑”；第19批七条均不重跑，不为四组长训增加新修复重建。
- A及GT/F三次交错统计开关检查已通过；A实际33,742,467、F实际5,800,966更新参数。GT三个24步幅度档参数、S0轨迹、真实评分及选点与旧源逐位一致；A64暖启动三档40步亦完成DSW逐位一致。相关engineering/GT_S0_EQUIVALENCE_DSW_V1.json、WARM_S0_DSW_EQUIVALENCE_V1.json。
- 原图前缀从前视JPEG及原始历史／车辆状态出发，原生IL接口、mask、aux和五噪声原G轨迹完全一致；单前视DrivoR视觉与四相机批处理缓存的最大误差约5e-5，未更新权重。两进程DSW包装已通过。生产不为TUNE提前生成Base轨迹，仅计算必要冻结特征；TRAIN的Base五噪声用于后续候选监督复用。TUNE轨迹空槽显式NaN，不得误用。
- 已提交GT真实16卡、原图前缀真实16卡及A/F分布式统计门。正式raw_v2八分片→合并→初始GT八分片→G2独立配对与拟合；未合格者A64四分片→G1独立配对与拟合，均已入队且依赖明确。生产使用b21_prefix_pool_v2.py、b21_raw_prefix_v3.py、b21_pair_pool_v2.py；旧九个未领取raw_v1任务原字节封存至resources/withdrawn_unclaimed_prefix_v1/，未取消在途。
- G1构库CPU数学检查与正式D48/K32/λ1的簇、基、canonical编号、实际物理偏置逐位一致，D0=0.2133620776740851。工程引用不是正式新配对。正式两组均等待自身重新计量的GT结果，不以旧2386替代G2。
- 原图短FLOPs探针已产出，标量估计／未覆盖项尚需完整审计；无完整训练Profiler。A短探针第三版修复foreach优化器计数，正在准备／执行。
- B16四组继续连续训练，未被本批抢占。两个新增节点仍排队。私有监督升级cpt_monitor_supervisor_v4.py，增补两排队节点接入／利用率／释放观察器及健康检查的有界自动恢复；公共设施与科研进程未改动。
- 下一步：完成A生产包装DSW及正式配置准备；实现两组TRAIN-only候选真实反馈、全量A四轮、TRAIN/TUNE摘要与F四轮、按需选中分支TUNE评价，最终全三集合；补齐完整成本、FLOPs覆盖和独立报告。所有未完成状态仍保留，不能宣称成本已完整测得。


## 2026-11-13 14:20 UTC 当前必须优先读取的接续

### 最新用户要求
- 第19批七条已完成，不重跑；不为四组长训额外追加修复工作流。
- **新增两节点先第21批，之后第16批A5 K2/K3，优先于四组长训的常规完整TUNE；原四节点仍连续训练优先。** K2/K3对齐正式2386对、D48/K32主方法的λ1与初始化，不用本批G2精简配方。代码／DSW资产可提前准备，正式入队等本批FINAL_DELIVERY。K2/K3独立工作目录B16/a5_k2_k3_extension_v1，PLAN A5已追加顺序，准备库CPU脚本仍需验收。
- 六个活跃节点都在没有可运行科研GPU任务时允许填充，每节点占卡平均目标80%、最低75%再主动释放；**第21批工作流成本计量节点严禁填充，CPU阶段也禁用。** 其他节点照常填充。
- 新增11项指标已逐项补到PLAN第12节，resources/TRAINING_METRIC_SCHEMA_V1.json。训练卡时／墙钟、训练FLOPs、单卡峰值、实际更新与总驻留参数、更新步数、epoch、独立场景与曝光、吞吐、平均步时，A/F与GT分别报，和完整构建成本分开。

### 实际可用六节点
原四：dlc1w6i1ajtowkel、dlc3t5n2jigvd2dv、dlcs6ix3fc8s2qd8、dlcyu96a3b10d9qe。新增两者**都已绑定**：dlc11xxbm3ynxl7w、dlc1n1uk23b5iyuu，新增接入证据CPT/resources/additional_node_admissions/COMPLETE_V3.json。原两公共排队等待器正常返回jobs_started，已无待接入实例；用户主动停止的dlc1b3jx8r6ih2eb仍不得使用。

### 已通过与有效工程产出
- GT16：engineering/GT_REAL16_V1.json，16个真实卡，每卡1例，三档参数／轨迹／官方选点与归档逐位一致；实际约50秒。
- 原图16：engineering/PREFIX_REAL16_V1.json，16卡32进程，原生接口及五噪声动作一致；前视DrivoR与旧四视角批处理缓存误差<2e-4。训练数据P0重新生成，TUNE只生成冻结特征，不生成未需要的原G轨迹；TUNE轨迹槽NaN。
- A生产包装单卡已验证：A_PRODUCTION_WRAPPER_DSW_V1.json；新11维指标版A_ELEVEN_METRIC_DSW_V2.json也通过，同四轮各1步DSW与归档原源权重逐位一致。实际A总驻留34,332,676，更新33,742,467，冻结590,209。
- A短FLOPs engineering/A_DSW_FLOPS_V3.json已补foreach优化器，矩阵／attention注册公式＋标量估计分别列，未覆盖为空；仍需完整算子审计，不称硬件实测。
- 原图分阶段FLOPs RAW_FLOPS_DSW_V1.json已有，未覆盖审计未完。
- G1库CPU数学门与正式K32固定物理向量逐位一致。

### 已知工程失败与已修复准备（不能当成功隐藏）
1. 最早B21任务误加accelerator=ppu标签，新HELLO只有mode=production，全部未领取GPU任务已原字节封存并新ID重提；不改公共节点标签。资源/dispatch_label_correction_v1/COMPLETE.json。
2. CPT推理真实16卡v1在p2→p4时沿用同一progress phase导致回退错误。S248 p2有效计时已保留；64个p4子进程等待GO，已核查全部ready后放行，全部正常落盘，原父任务FAILED留存。新cpt_eval_parallel_v2.py及true16_v2.py已提交b16_cpt_eval_parallel_true16_v2，优先80，复用有效p2，只重跑其余3个计时；旧p4仅作数值资料，不冒称有效完整计时。待新门完成后再使用已准备的controller/finish3与迁移3，**需要同步保留当前新版私有supervisor和fill15，不可回退旧fill13**。
3. B21 A/F16卡开关v1：A16所有记录成功；F因DDP空参数forward接口在PPU不兼容失败，工程任务FAILED保留。新b21_training_counter16_v2.py将真实q/scene/ego作为DDP参数，world1单卡已通过；已提交b21_training_counter_true16_F_v2，仅补F、复用完整A16，不重复A。最终门engineering/TRAINING_COUNTER_REAL16_V1.json尚待其写出。
4. 多子进程不得直接以相同phase／不同total写同一公共progress。B21未领取formal任务已换父进程汇总版本；在途前两个raw prefix v3的父进度路径少workers层，只影响公共进度为0，**实际rank LIVE与数组仍正常，不能中断或重复运行**。后续raw prefix v4＋parent_progress_v2已修正路径。GT父汇总使用正确workers路径。

### 当前任务ID与代码以这些为准
- 最新完整别名：resources/no_fill_dispatch_v4/COMPLETE.json，接续此前parent_progress_dispatch_v3和dispatch_label_correction_v1；原先三份任务清单ID已被别名取代，不按旧ID重复提交。
- 当前原图头两个在途ID b21_raw_prefix_s00_v2_dispatch2_progress3、s01同格式；pending其余ID多带_fence4。raw真实输出shared_prefix/raw_v2。merge→初始GT8分片→G2拟合；初始未合格→G1 A64四分片→G1拟合，全部已提交依赖图。
- 计量CPU任务由b21_no_fill_cpu_job_v1.py包装，写resources/no_fill_measurements_v1/<node>/<task>.json，在填充退净后才启动原程序，等待和实际子进程计量分列。DSW CPU保护门已通过；不在GPU16任务叠加填充。
- 私有填充当前fill_controller_v15_cost_fence.py／fill_kernel_v9_cost_fence.py，属于B19 AUX目录；GPU计算原封不动，只增加B21 guard。私有监视当前cpt_monitor_supervisor_v6.py，健康v8；仅私有进程升级，公共worker／全局队列未改。
- A正式训练代码b21_A_train_v2.py、b21_A_job_v2.py已写并单卡验证，**尚未提交正式A**。A1与原源结果保留。F正式训练／按需TUNE／预测的新实现尚未完成。
- 新只读紧凑观察器code/b21_campaign_observe_v1.py使用公共pool snapshot监控CPT＋B21，保留两个已解释旧失败但不反复唤醒；新失败／填充重叠立即返回。原public watch因已存工程失败会正常返回ATTENTION，不能只重启原CLI然后认为它一直在监控。

### 尚待大块工作（不可宣称任务已完成）
1. 跟进原图8分片，5—10分钟实际内容检查；为在途旧父进度为0的raw以其rank LIVE验收，不重跑。汇总TRAIN/TUNE输入，再初始GT与A64、两套独立构库。
2. 实现并验收P3两组TRAIN-only五噪声真实候选反馈和32768 A教师；可以改造原B16冻结feedback_v1 worker，但不得混用G1/G2候选，不生成全TEST/TUNE候选。生产需接本批新输入、自己物理库。
3. 正式A各4轮，固定E4；准备TRAIN/TUNE摘要；从原Nav1初始化正式F四轮，完整TUNE E0—4按需生成所选原G五噪声并重算EC，通过相对旧完整缓存的等价门。最终冻结后补完整TRAIN/TEST。
4. 完成F／GT的11维字段、原图／GT／A／F计量开关与FLOPs覆盖、Base失败筛选／评分成本边界，完整三本账、完整报告与独立验收。
5. 第21批全部验收后，才正式提交第16批K2/K3（次高，GPU90，高于常规验证150+），再消化四组长训全部规定TUNE并选模TRAIN/TEST；长训本身继续，不因初期成绩低停训。
6. 资源主动释放前均需各自75%全生命周期均值；全科研最终标记要等待本批与K2/K3，不提前写CPT ALL_FOUR...最终关闭门。保留节点及任务进度，用户未撤回授权。


## 2026-11-13 15:18 UTC 最新更新（此前状态保留但以本节为准）
- 用户新增11维成本项已全部逐项写入PLAN第12节，统一schema及USER_ELEVEN_METRIC_PLAN_AUDIT_V1.json已核验11/11；适用G1/G2，不改变科学预算。
- 四组完整评价并发真实16卡恢复门已通过：CPT工程evaluation_parallel_true16_v2/COMPLETE.json（兼容入口v1/COMPLETE指向它），两类均选每卡4进程。仅未领取的常规评价三元组原字节封存，别名转train_first_schedule_v3，私有controller3/finish3已运行；supervisor8保留fill15/成本保护/新增两节点监视，未退回旧填充版本。旧FAILED仍保留，未中断科研。
- B21 A/F真实16统计门已通过engineering/TRAINING_COUNTER_REAL16_V1.json，A/F开关权重相同、额外开销<=2%。GT正式初始8片进行中；raw全部TRAIN/TUNE输入已合并，场景特征也已在shared_prefix/scenes_v1打包，TEST保持NaN。
- B21实际反馈DSW每卡2/3/4完整G5+官方CPU评分链已过，6例33候选5噪声所有轨迹、六分项、评分、teacher与主方法逐位相同。真实16反馈门b21_feedback_actual16_v1已入队，比较2/4进程128例。未通过前不启动正式反馈。
- 新formal反馈worker2使用本批raw_v2的Base轨迹，单例自身输入DSW已逐位通过；TRAIN-only真实反馈32片（每组16）及各组merge2已入队，详情resources/OWN_TRAIN_FEEDBACK_DAG_V1.json。各片需本组库＋独立Base评分＋反馈16卡门；两组不互相阻塞。所有GPU任务申请16卡160CPU512GiB，无同卡训练。merge2缓存库SHA，避免每例重复哈希。
- Base筛选评分此前复用了旧记录；已增独立CPU正式重计量b21_independent_Base_official_score_cost_v2（64CPU，no-fill包装），自身P0五噪声轨迹重新评分，并逐例核对旧Base世界状态、权重、评分。DSW4例已通过。实际可与GT重放并行，但完整冷启动逻辑DAG需要把Base评分排在GT前；不得把复用筛选标签当零成本。新基准位于shared_prefix/Base_scoring_v1。
- 短探针engineering/CACHED_G_FLOPS_DSW_V1.json已取得，原G5缓存前后输出逐位相同，注册矩阵运算从68.8503GF降至16.0021GF，每G5内64命中；P3按缓存版计，不误用P0非缓存版。
- A正式仍未提交。code/b21_F_train_v1.py与F_job_v1.py已准备：原Nav1初始化、TRAIN局部标签、全局64、4epoch、存E0—E4，完整TUNE评价后置不影响训练RNG，DDP尾批不复制样本；11维字段采集。工程fixture仅复用旧反馈/A预测以测新实现，绝不能给两组正式训练用。DSW F四轮各1步正在运行。
- 接下来：验收F单卡及必要真实16包装；提交两组A正式（各4096步）并准备TRAIN/TUNE预测；实现按需TUNE所选原G分支的精确混合EC评价、与旧全候选缓存等价门；全部五epoch完整TUNE后冻结F，才补TEST与完整TRAIN。需继续完善FLOPs覆盖、11维总表、冷启动/增量/去重三账及正式报告。第21批后才K2/K3，再完成四长训各检查点全部TUNE与TRAIN/TEST。


## 2026-11-13 17:23 UTC 接续（优先于前文旧状态）

- 当前6节点：dlc1w6i1ajtowkel、dlc3t5n2jigvd2dv、dlcs6ix3fc8s2qd8、dlcyu96a3b10d9qe、dlc11xxbm3ynxl7w、dlc1n1uk23b5iyuu。16卡临时loan dlc1thuozvqgzcyv已按用户最新指令drain，空载后StopJob并退休；8卡dlcsll4i3gopzrpb由用户释放，云端Stopped，私有fill队列claim已resolve且退休。证据resources/temporary_nodes_close_v1/COMPLETE.json。两者均不再恢复/提交任务。不要为其再补均值，结束测量仍如实保留，不声称75%达标。
- Base CPU原任务b21_independent_Base_official_score_cost_v2在520例停滞；exact-owner恢复任务已在原GPU分段自然结束后，严格核验原84744任务组身份、4秒零CPU且长时间无产出，SIGTERM该组，无GPU训练信号。STOPPED.json保留520及失败。新有界调度v4由1024例DSW门支持，参考容差仍1e-10（实际最大1.1e-15），复用520例，正式在Base_scoring_v3继续，17:22已超过2万例。
- G1 warm merge曾FAILED，原因仅2369初始＋17加强的行拼接次序不同。所有base/teacher/delta逐场景数值完全相同。新b21_G1_ordered_collect_v4恢复原声明paired_data_manifest顺序，从自身端点重建，全部数组内容哈希匹配。旧PAIRS.npz保留，PAIRS.json指向pairs/v4/PAIRS.npz。新G1库bit exact正式核心，D0=.2133620776740851；G2库也完成，2369对，D0=.21303255515348152。
- 只对未领取受影响任务做45秒claim grace后封存原定义，资源/科学预算不变，映射resources/preprocessing_recovery_v4/COMPLETE.json。旧FAILED不改COMPLETE；旧Base活着时未resolve。现在所有生产反馈改worker3/pool3读取Base_scoring_v3，仍原feedback/v1路径（正式此前未写）；下游合并、A等新ID通过别名接续。不要再用旧OWN_TRAIN_FEEDBACK_DAG里的旧ID直接依赖。
- 两组A已入队，名称原v3_recover4；A与F包装真实16门已通过，F正式v2尾批masked padding，与原global64 loss完全一致。追加两组A E4的TRAIN_TUNE预测和两组原Nav1 F四轮训练，见resources/A_PREDICTION_AND_F_FORMAL_DAG_V1.json。A固定E4，无TEST选模；F必须E0—E4完整TUNE后选，不能遗漏候选。正式预测只自己本组A；DSW工程weights override不能用于生产。
- 当前私有supervisor10（保留controller3/finish3/health9/fill15及全部6节点均值观察），新b21_campaign_observe_v2保持异常在线、仅在有证明时审阅原Base/汇总的FAILED；成本保护只把实际MEASURING+fill当冲突，WAITING_FILL_QUIESCENCE是正常排空。原supervisor9已核验并只停止其DSW进程，无科研/worker停止。
- 前台事件桥code/b21_foreground_events_v1.py通过既有公共snapshot观察receipt变化，保留工具session；无手动反复轮询。loan/dedicated云端终态利用率观察会自动最终记录后退出。fill15不包括已释放临时节点，不需要升级16。
- 新b21_F_choices_v1.py准备TUNE E0—E4仅latent联合评分，不跑G；DSW384例fixture冒烟session97934进行中，后续需输出/选择一致性和实际16门。下一步仍是TUNE按需执行所选G5分支、逐(scene,k)去重、完整混合EC、冻结F后才TEST原图prefix/预测/最终TRAIN-TUNE-TEST。完整TRAIN复用本组P3各候选raw states进行selected-policy重聚合；不得误用旧Base邻接的conditional分数当混合策略分数。

- 17:26 UTC补充：临时loan在StopJob后GetJob返回OperationForbidden，原观察器退出；已有Stop成功及Stopped回读是实证。末端利用率未完整取回，只保留最后有效测量并明确不称为最终完整75%验收，resources/loan_node_v1/COMPLETE.json使用诚实的新状态。禁止恢复该节点。8卡节点最终测量已写FINAL.json。
