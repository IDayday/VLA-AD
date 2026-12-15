# 当前监控与讨论边界（2026-11-14 17:42 UTC）

用户讨论将空闲填充和从占卡累计利用率纳入公共设施，明确“先规划，不动手”。已只读核查compute-pool，提出worker管理常驻填充、科研启动前退出屏障、默认开关、异步平台统计合入心跳的规划；没有改公共代码/配置或启动器。用户澄清允许少量控制文件/日志，只禁止矩阵结果等无意义大规模读写。未经后续明确执行指令，不实施此公共改造。

原私有补单器v2 session32524/PID870058收到SIGTERM退出143，原因未确定；两GPU节点的既有填充和主控制器v15一直正常。只恢复同一个已授权私有v2补单器：新工具session57267/PID2088358，代码不变，未停止在途GPU任务。当前前台会话32772/21063/57267，functions cpt_sessions_v1/wait block v8已更新。cell1014已正常返回，后续可重新eval wait block。资源仍仅剩dlc1w6i1ajtowkel/dlc3t5n2jigvd2dv待各自75%验收，其他4已释放；科研及正式报告全部完成。

---

# 补充：科研内部利用率已核查（2026-11-14 17:18 UTC）

用户追问利用率。已有分钟遥测对齐证明：S248/S250 SFT约92.82/92.31%，S249/S251 GRPO约35.18/35.44%；4进程正式推理SFT87.38%、GRPO68.47%。细节和限界在`resources/utilization_explanation_v1/COMPLETE.json`、`INTERPRETATION.md`。已向用户说明此前内部性能诊断不足，不能以填充证明科研高效；CPU奖励明确阻塞但各项占比未profile，不能归因所有空耗。未提交新GPU任务或改既有科学结果/公共设施，仍只收尾两节点至各自75%。当前JS前台cell1014仍运行，持续wait；工具会话32772/21063/32524不重启或停止。

---

# 最新：科研已交付，剩两个节点填充（2026-11-14 15:02 UTC）

四课程、K2/K3、视觉消融、B21三阶段及报告全部通过；不再追加研究/优化。dlcs6ix3fc8s2qd8、dlcyu96a3b10d9qe、dlc11xxbm3ynxl7w、dlc1n1uk23b5iyuu已各自达75%且退休。仅dlc1w6i1ajtowkel（最新约71.46%）、dlc3t5n2jigvd2dv（约67.28%）继续原生16卡填充，直至自身生命周期75%及保守停机余量门通过；不得提前主动释放。

当前工具前台：supervisor32772、资源阶段桥21063、填充缓冲v2 32524。functions `cpt_sessions_v1`和`cpt_event_wait_block_v8`可直接继续；每次eval后如出现Script running cell，持续wait该cell，不再并行eval。此前1002只编排层终止做900秒长段准备，实际公共任务/资源监控未停。v2工具32524已替代旧59739/v1，勿重启旧helper。

900秒长段三节点已独立读回，16个子worker均退出0，稳态原生core约99.7%，actual分配约906–917秒；完整证明在B19 stage2/auxiliary_gpu_fill_v1/ready_topup_v2/LONG_SEGMENTS_ACCEPTED_V1.json。原kernel每秒CONTROL/退休/禁填充检查不变，新科研就绪仍快速让路，所有填充不计科研成本。

全部资源释放完成后，核验三组RESOURCE_RELEASE_V1与逐节点最终平均、公共绑定状态及无在途任务，汇总资源收尾JSON、更新本交接，再给最终答复；此前保持前台静默等待脚本事件。当前没有待接入的排队节点。

---

# 填充尾段效率调整（2026-11-14 13:39 UTC）

科研全部完成，只有3节点尚未达到75%。近期原170秒填充实际墙钟约174–190秒，稳态约155秒，重复Torch/worker启动降低了实际占卡平均。因此仅停止本任务旧就绪缓冲PID133600（身份核实，session59739），换`fill_ready_topup_v2.py`/session32524；只有CPT与B21S3全部科学FINAL通过后，后续新填充任务最长900秒，沿用原已验收kernel_v9，每秒仍检查CONTROL/禁填充/退休信号，科研就绪仍由controller_v15动态令其退出。任务保持低优先级10000，无在途任务/公共设施/科学代码修改，旧170秒队列与记录保留。原fill_controller_v15仍运行不变。

当前前台32772、21063、32524；functions cpt_event_wait_block_v8。此前JS等待cell1002仅编排层终止以做本次准备，实际监控进程与GPU任务未停止。最新工具索引resources/TOOL_MONITOR_SESSIONS_V15.json。恢复时不能再启动旧59739/v1缓冲。

---

# 资源尾段前台入口（2026-11-14 11:32 UTC）

科研全部已交付。当前supervisor32772、fill_buffer59739、新只读资源阶段桥21063（`cpt_resource_tail_observe_v1.py`，PID218258）持续由工具托管，functions wait block v7。只在释放阶段/异常变化唤醒，正常填充补单静默。六实例中dlcs6ix3fc8s2qd8、dlcyu96a3b10d9qe、dlc11xxbm3ynxl7w均按自身75%门释放；另外3个仍在填充。资源全完成后只读桥自动结束；勿提前结束会话、停止填充或主动释放低于75%的实例。正式科学/成本/报告不再变动。

---

# 科研全部交付，仅剩资源尾段（2026-11-14T11:31:04.679305+00:00，本段优先）

- `acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json`于11:27:57Z通过，四课程完整TRAIN/TUNE/TEST、所有规定TUNE检查点、课程/前缀/验证成本、科学身份及报告独立验收齐全；最终公共CPU任务已退出0。SFT完整20轮，不触发30；两RL完整10轮。没有新增修复工作流。
- 完整TUNE选出的代表：S248 H50 SFT E16/U21456，TEST88.800855；S250 NAT SFT E20/U26820，TEST88.304153；S249 H50 GRPO U670，83.318302；S251 NAT GRPO E3/U4023，85.043772。原IL86.300310、正式修复91.036499。不以训练或测试重新挑权重。
- SFT两组全课程408.8736/403.9679 GPUh；所选前缀327.5035/403.9679 GPUh。RL196.0176/202.6788全课程，前缀10.90995/62.38235 GPUh。验证/最终评价/工程/填充分账；缺失FLOPs与实际CPU忙时明确缺失，不用预留CPU核时冒充。
- B16综合报告已保留此前所有章节并加入本轮，SHA9e0ff9c9519e9ab9faf52a0aee862edfc1dbfae00036bec05057f5eca4babac0。B21三阶段亦完成，详见其FINAL和总索引，图主方法500.701ms/纯官方517.758ms，全TEST精确等价；已停止工程搜索。
- 原公共前台事件20947正常退出0（ALL_B21_AND_FOUR_COURSES_ACCEPTED），不要重启。剩长期前台私有supervisor32772及填充就绪缓冲59739。后者持续最多2个待领取填充，已核查六节点16卡任务全有，steady PPU core一般约99.6–100%，实际平台生命周期均值另算。
- 资源仍按用户要求：科学已完成，逐节点实际占卡均值75%+及保守停机尾段门后允许释放；不达者继续填充，不能因为科学完成提前释放。已达的三节点由既有释放守护自行处理；另三节点最近约68.98/64.41/73.04。所有fill与科研成本分开。前台静默等待监控/异常/释放事件，不结束会话。无新研究任务。

---

# 填充接续补充（2026-11-14T11:16 UTC）

用户要求六节点不得空跑。已确认96卡都有填充；纯CPU评分/汇总同节点并行。原fill_controller_v15不变，新增轻量公共队列就绪缓冲`fill_ready_topup_v1.py`（tool session59739/PID133600），最多维持2个待领取填充任务，priority10000、原已验收kernel_v9/32768/170秒/8CPU，仍由原CONTROL/禁填充/退休标记决定是否执行，不叠训练、不改公共设施。该前台会话已加入functions cpt_sessions_v1；正常日志可静默，异常/退出需处理，IDLE_CONTROLLER_COMPLETE_V15后自动结束。证据resources/FILL_READY_BUFFER_TOPUP_TOOL_V1.json。

---

# 最新接续（2026-11-14T10:58:42.303602+00:00，本段优先）

- S248/S250均完成20轮SFT和全部规定TUNE；冻结续训判据不触发30轮。分别选E16/U21456和E20/U26820。最终TEST已完成，最终TRAIN CPU评分进行中；S249/S25110轮与所有人口已齐。不要重训或新增修复工作流。
- 最终CPU总验收报告任务`b16_cpt_final_science_costs_and_report_v1`已提交且等待四条终评ready；继续controller_v4/finish_v4/supervisor_v13/health_v10/fill_v15，不改已提交代码。
- B21第三阶段已完全验收并合并原部署报告，FINAL路径`../../1113-minimal_repair_workflow_cost_batch21/stage3_official_base_optimization_v1/acceptance/FINAL_DELIVERY_V1.json`（以W绝对路径定位），原S1/S2均保留。图主方法500.701ms，纯官方517.758ms，全TEST精确等价，停止进一步优化。S3资源守护已满足，不能绕过CPT及每节点实际占卡均值75%的释放门。
- functions store `cpt_sessions_v1`当前32772/20947/66731，后者S3完成后会正常退出；`cpt_event_wait_block_v5`保持前台事件等待，不手动轮询或结束会话。无新排队实例/临时实例需要接入。

---

# 最新接续（2026-11-14T08:51:32.517544+00:00，本段优先）

- B21两阶段、K2/K3、两视觉消融均正式交付；第二阶段原图部署报告inference_cost.html已接受，第一阶段未修改。无待补GPU测速。
- S249/S251原生DiffGRPO各10轮、全曲线及全三集合已齐，TEST83.3183/85.0438，现有分析与成本接受；不重复训练。
- S248/S250完整20轮SFT仍在进行，完整TUNE18点，E19即将齐。按冻结规则决定是否延至30，不能省略任何规定TUNE；用户未授权自动再做这些新Base的修复工作流。
- 当前私有监控supervisor_v13、controller_v4、finish_v4、health_v10、fill_v15；functions store cpt_sessions_v1仅32772/20947为当前长期前台事件入口。B21 S2 observer正常结束，公池watch因已存档CPU报告渲染失败退出2，已人工核实V2修正完成，不应恢复反复历史失败告警。
- 新增公共CPU任务b16_cpt_final_science_costs_and_report_v1，等finish_watch/COMPLETE与B21 S2 FINAL双门；依次补SFT分析/成本/训练指标、完整科学审计、B16报告保留原文合并及QA。代码已冻结，不直接改。其状态等待不占任何节点。
- 资源只在所有科研/报告完成且每节点实际占卡均值75%+后释放，未达者持续非科研填充；测量结束后正常常规评价优先。不能把填充卡时算进任何模型成本。

---

# 当前接续摘要（2026-11-13；后附历史记录保留）

- **仍在执行**：S248／S250全语言＋接口＋头SFT20轮，按冻结完整TUNE规则可延至30；S249／S251接口＋头DiffGRPO10轮。四组真实16卡训练正常推进，尚未完成整套课程。用户要求训练优先，常规验证可积压，不得漏完整曲线或提前选模。
- **当前控制版本**：controller_v2、finish_watch_v2、private_supervisor_v2、health_v5。训练任务／科学配置未修改；165个自身尚未领取的常规评价三段已原样归档、新ID重提为`sched2`，GPU常规评价150+偏移，CPU评分20+偏移。来源／依赖复核通过，见resources/train_first_schedule_v2/。
- **新推理工程**：DSW仅比较每卡2／3／4进程，两类各128场景×S0—S4均逐位轨迹一致；SFT吞吐2.100／2.744／2.888，GRPO3.240／4.541／4.746场景每秒。真实16卡任务b16_cpt_eval_parallel_true16_v1优先级80，等待空闲资源；在此门通过前正式推理仍是原实现。文件观察器会话57222。controller_v3与验证后dispatcher、重排脚本已提前准备，**尚未启用**，不得直接改已提交文件。
- **资源**：4个已绑定运行节点dlc1w6i1ajtowkel／dlc3t5n2jigvd2dv／dlcs6ix3fc8s2qd8／dlcyu96a3b10d9qe。仅等待dlc11xxbm3ynxl7w；用户停止dlc1b3jx8r6ih2eb，不得接入或恢复。剩余单实例观察器v2及AUTHORIZATION_V2已生效；公共等待器会话21703，事件目录resources/additional_single_node_queue_watch_v2。
- **监控**：最新可恢复入口resources/TOOL_MONITOR_SESSIONS_V8.json、tool_event_bridge_v4.js。公共池watch已在原私有进程TERM143后核验缺失并恢复到工具会话56770，科学训练未受影响。填充私有控制器由supervisor_v2重新启动并持有，PID1681636，不另重复启动；健康检查正常。无需手动高频查询，前台等待事件，不能结束会话。
- **已交付**：第19批七路线正式报告及独立验收完成。S2-52主库随机选择三seed全三集合已验收并写入第16批正式报告；TEST最差84.1635（20261027），另两次84.1933／84.2936，均值84.2168；主方法91.0365，Base86.3003。
- **禁止提前收尾**：ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json尚不可写；必须等全部10／20／必要30轮、完整TUNE曲线、选定模型全TRAIN／TEST、独立科学／成本／报告验收。资源逐节点实际占卡均值达到75%后方可主动释放；不以科研完成直接释放低于75%的节点，不伪造利用率或把填充算入科研成本。

---

# S2-48—51 long-budget direct posttraining

2026-11-13. New user-authorized B16 experiments; not the old short courses. H50 S248 joint full-language/projector/head native GT diffusion SFT20 epochs (TUNE-gated30) and S249 native DiffGRPO projector/head10 epochs highest; NAT S250/S251 next. All original IL, seed20261027, real TRAIN85813, hard3926, global64,1341 updates/epoch. Exact current PLAN snapshot and four frozen configurations in resources/configs. No repair teacher/Oracle/synthetic reads or automatic new repair workflow.

Data audit PASS in acceptance/ASSET_DATA_IDENTITY_V1.json. Frozen pre-language cache is identity-checked and reused only before trainable language layers. RL may use frozen finalpre1536. Official upstream commit5831ee83c7a6a40bf6919715b96b0e9ba2b48335, pinned source_audit files. Native methods AST identical; necessary v2 conditional reward differences explicitly audited. Final validation and evaluation require complete actual-policy joint EC.

DSW S248 smoke passed raw image/cache equality, original IL E0, gradients/updates and real complete optimizer/master/scaler/RNG recovery. S249 smoke being checked. New trainer not yet submitted at handoff creation; train/gate code remains editable only until actual submission, thereafter freeze and version changes.

Only authorized current replacement nodes dlc1w6i1ajtowkel and dlc3t5n2jigvd2dv are bound/active. Six previous expired naturally, all below75% means recorded; do not fake release/averages. New2 release dynamically blocked by B19 stage2/resources/ADDITIONAL_RELEASE_DEPENDENCY_batch16_s248_s251_v1.json requiring this root acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json. Do not release just because B19 now all7 science complete. No completion marker until all four new full courses, complete TUNE curves, selection, final TRAIN/TUNE/TEST, source/cost/report acceptance done.

B19 all7 science now complete. Costs V2 generated. Its report needs decoupling from shared resource final shutdown because these new experiments continue. B19 report work during compute; never delay preparing new ready GPU science. Existing private fill_v11 only real gaps, release/utilization/public/health monitors still active; foreground bridge retained in functions store b16_vlm_wait_bridge_v1. New CPT monitor needs own group scope; old observer does not include b16_cpt prefix.

## 2026-11-13T08:22 UTC update

Both H50 real16 gates passed16updates/global64/HARDsource50%, all probed modules updated consistently across16ranks, full optimizer/RNG/sampler/scheduler verified. Formal S248 freshIL E1 and S249 freshIL Q1 running; native LR1e-4 no warmup forGRPO, full-language SFT warmup continuous. Early formal substantive checks passed. All initial20/10epoch training chunks plus complete five-noise TUNE for every required point (RLQ1/Q2 included) submitted via cpt_controller_v1.py;271 own scientific tasks at initial graph. NAT lower priority gate/tasks ready when resources permit, no fixednode.

Active tool sessions: controller63829 PID642506, early-content35422, finish-watch57118, publicgroupwatch88353, new-node-admission94108, public queue waiter31454 (dlcyu96a3b10d9qe only; firstwaiter15057 emitted dlcs6ix3fc8s2qd8 EnvPreparing). dlcs6ix3fc8s2qd8 is now bound after exactHELLO andcloud4320min check; proof resources/new_node_admissions/<ID>/BOUND_V1.json. Other newnode stillwaiting. Originaltwo resource guards remain valid; newnodes need lifecycle accounting and later release/fill scope extension, but backlog now preventsidle.

Frozen submitted native model/trainerV1 mustnotedit. Future chunks use cpt_train_v2.py with only attempt-scoped recovery metadata changed; model/DDP/sampler/LR call AST unchanged, proof acceptance/RESUME_METADATA_V2_SCOPE_V1.json. Initial H50 chunksV1 remain inprogress unchanged. Evaluation cpt_evaluate_v1.py has DSWreal2scene five-noise generation/officialraw/ECmerge proof; small engineering population clearlynotformal. FullTUNE/TEST E0GRPO queued, no forced equality. Native GRPO initial trajectory difference fromoriginalIL was0 inDSW, fullscorestillmeasured.

Finish-watch applies frozenTUNE extension rule, queues21—30 onlyifneeded, selects onlycompleteTUNE curves, then queuesfullTRAIN/TEST. It doesnotwrite finalscientificacceptance. Finalindependentaudit,costaccounting,cohorts/fullreportmerge stillneeded. No automaticallyadditionalexpert workflows,seeds,navhard,HUGSIM.

B19 all7 scientific workflows ANDformalreport nowaccepted, STAGE2_COMPLETE exists, modelindexFINAL_MODELS_V8. SharedresourcescontinuingCPT; dynamicADDITIONAL_RELEASE_DEPENDENCY stillblocksrelease untilCPT ALL_FOUR... actualPASS. B19public/critical monitors mayexitnormalnow; removecompletedtoolhandlesafterreceivingexit0, donotrestartcompletedwork. Oldtwo release/utilization/fill/health stillmustlive. B19sourcecosts reportincludesactualFworld1 despite16reserved, not misleadingnewCPTreal16.

## Event supervision / resume / resource update

Use functions store `cpt_sessions_v1` and `cpt_event_bridge_v1` for foreground parallel waits (main wait50s); durable copies `resources/TOOL_MONITOR_SESSIONS_V1.json`, `resources/tool_event_bridge_v1.js`. Do not end conversation while compute/queue pending. DSW/RL numerical restore recheck session4153; SFT V2 passed with exactly equal loss/RNG and checkpoint immutable. PPU native backward also varies at unchanged state (gradientrelative~1.4%), and restored-gradientvariation~1.37%, not a restore-specific defect; FP32actorrelative~5.46e-6, max7.63e-6. Do not claim bitwise training reproducibility; initial strict replay failure retained. GRPO bound must scale with its10x higherLR, V3 recheck ongoing.

B19 report fully delivered and own public/critical/health ended normally. B19 oldhealth had namespace false alerts when CPTscripts were registered; it assumed its own scriptfolder. CPT own `cpt_monitor_health_v4.py` now checks correct absolute/relative argv, actualPID and freshLIVE for training/controller/finish/admission and resource/fill monitors; healthy. Session10773. Old checker versions retained, only exact own checker PIDs stopped; science/worker/globalcontrol unaffected.

Unified idlefill extended fromv11 to `B19/stage2/auxiliary_gpu_fill_v1/code/fill_controller_v13_ten_nodes.py`, session87992, numericalkernelv7 math and public CPU admission rule AST identical to provenreal16v6. Only explicitnew2 whitelist, freshper-node metrics and newCPT scienceclosure added; genuine queuedscience alwaysfirst; noGPUfill beside activeGPUscience. v11 privatecontroller137076 terminatednormally, no duplicatefillcontroller. Old pendingfillkernel tasks immutable, may exitinertonnewnode; allfillcostsnonresearch. Actualnewtwo lifecyclewatch `cpt_new_nodes_utilization_v1.py`,session41222, resources/new_nodes_lifecycle_v1. It excludesqueue, includespreparation/retention, no crossnode compensation. Need later prepare/manage their final75% release (old2 already guarded) and keepnewfilltail untilownmeanspass or naturalexpiry withhonestrecord.

NativeGRPO E0 fullTUNE measured90.685698270067, matchingILreference; E0TEST stillpendingasoflastcheck. Fourcoursevalidation includesfullTUNE eachpoint andquarter/halfearlyRL; no score fromsmallDSWpanel used asformalresult. Controller graph271tasks initially. Fullcourse selection/optionalextension/finalTRAINTEST autoqueued byfinishwatch, but fullscientific/cost/reportindependentaudit andmerge into B16 originalreport stillneeded.

## 2026-11-13T09:10 UTC checkpoint

No active goal object (get_goal returnednull), but continue authorizedcompute andforegroundwait; do not markworkcomplete orendturnwhilepending. Correct wait bridge is `cpt_event_bridge_v2` (asyncwrapper); v1rawawait evalwasinvalid and isretainedhistorically. Durable v2JS present. MainDSW toolcoordinator keepwait≤55s.

Formal nativeGRPO E0 complete: TUNE90.685698270067 andTEST86.30030967784087, equals originalIL. FirstH50RL fullTUNE Q1(335updates)84.533905296034, Q2(670)86.337804261457; earlydegradation notinitializationchange. OriginalECmean.87357→.38540→.44905, historycomfort.9834→.9053→.9029; DACimproved. RecordconditionalfixedILneighbortrainingproxy limitation, donotclaimgeneralRLfailure. Complete10epochsasplanned; no earlyLRorbudgetchange. Early fullTUNE review analysis/S249/EARLY_TUNE_THROUGH_Q2_V1.json.

S248/S249/S250earlyformalcontentPASS; S251waitsresource. Current3admittedcompute nodes, fourth dlcyu96a3b10d9qe still publicqueuewatch31454. NewS250real16gatepassed, naturallysampledSFTformalrunning. Allqueuedtasksfrozen, donoteditv1/v2training/configorqueuejobs. Fullcurves/finalevaluationqueued; noextraengineeringoptimization that rewritespendingtasks. CurrentRLCPUreward2workers/rank reserved80CPU, actualGPUutilcanbelower; prioruserallows onlygaps/finalfill toreachownlifecycle75, notalteringgroup8/scientificbudget toinflateutilization.

BothDSWrestorechecks passed numerically withactualnextupdates. SFTproof *_NUMERICAL_V2,GRPO *_NUMERICAL_V3. LossandRNGexact; native backward atsameparametershasPPUvariation; restored gradientvariationsameorder. GRPOactorrelative~2.7e-6,max~4.9e-5, thresholdscaledto2×declaredpeakLR(1e-4 vsSFT1e-5); no bitwiseactorclaim. Originalstrictproof failandalllogsretained, sourcecheckpointbytesunchanged.

New node release monitor prepared/running `cpt_new_nodes_release_v1.py`, tool16649, requiresactual ALL_FOUR...PASS ANDfreshownmean≥75.05plusconservativeclosurelagmargin; new2only, exactbindingforeigntaskguard. It uses process-local adapter to unchanged B19 releasehelper, writesCPT ownrecords plus exactnewnode retiringmarkers inunifiedfillAUX. No currentcloudstops. Addtool16649 tobridge (storedalready). New2utilwatch41222 tracksallactualoccupationincludingpreparation; queuedtimeexcluded. Unifiedfillv13tool87992 onlygaps andcurrentrootCPTcompletionguard. CPT monitorhealthv4tool10773 healthy; earliermonitorv1/v2/v3namespace/checkererrorswereprivatecheckeronly, scientifictasksnotaffected. B19monitorsremaining: old2release6578 andold2util27293.

Preparednotyetexecuted finalCPUanalysis: cpt_outcomes_v1.py (origILcohorts,components,sessionCI), cpt_costs_v1.py (prefix/fullcourse/eval/engineering/referenceE0costs). Don'tnamequeuedcosttaskprefix `b16_cpt_s248_...` because collectorwouldtrytocostitselfbeforeitends; use `b16_cpt_cost_s248_...`. CPUprocessbusytimeisnotmeasuredbyfrozentrainer; costreportmustcallCPUh reservation, notinventmeasuredCPUtime. Finalfourindependentaudit andB16reportmerge stillpending. Needfinalresourceaccountingafteractualrelease separately, nofakepass.

## 2026-11-13T09:48 UTC all four underway

Bothnewnodesnowbound, publicqueue/admission sessions31454/94108 exitednormally, all4 earlyformalchecks complete(35422normalexit). Do notrestart them. All4 useactual16GPUtraining, nowparallel4nodes. Durablecurrenttool list resources/TOOL_MONITOR_SESSIONS_V2.json; storecpt_sessions_v1 containsonlycontinuinghandles. Bridgecpt_event_bridge_v2 correct. HighestpriorityH50trainingneverpreempted; NAT bothnowformalrunning. Completeepochs/validationstillpending; nofinalALL_FOURmarker.

ObservedfullTUNE only: S248H50jointSFT E1=87.422954712309; S249H50nativeGRPO Q1=84.533905296034,Q2=86.337804261457,E1=85.972595019461; nativeE0=90.685698270067. Do notcutbudget/adjustLRfromearlydrops. No newTESTontrainedmodelsuntilcompleteTUNEcoursechoosesrepresentative; E0TEST86.300309677841equalsILBase. FormalTRAIN/TUNE/TEST, cohorts,costs,independentauditandB16reportmergeremainmandatory.

PreparedCPU-only code, notexecuted: cpt_outcomes_v1.py, cpt_costs_v1.py, cpt_science_audit_v1.py, cpt_report_stage_v1.py. NonewritesactualALL_FOURfinalrelease marker. Fullscienceaudit requiresallcompletecurves, exposures,actualworld16,freshinitialidentities andfinalscores. Reportstagebacksupold2MBformalB16HTML, preservesoldcontentbytewise, insertscoherentchapterbeforecostandnewnav; stagingonly, futureindependentnumeric/link/visualQAandpromotionneeded. Costscriptseparatesprefix/course/eval/engineering/E0, actualCPUbusytimeunknown(notreservation), actualpeak/updates/exposure/uniqueIDs. Needafterresultsrunanalyse/costs/audit/report, thenfinalmarkeronlyafteractualacceptance.

New2releasemonitor16649 remainsactive withfull4scienceguard+own75projection; combinedfill87992 +old2release6578/old2util27293/new2util41222/currenthealth10773 allongoing. Resourceold6naturalunder75truthpreserved; nooffsets. Methodcostexcludesfill.

## Daemon recovery 2026-11-13T10:00 UTC

Serverrestart killedallDSWprivateobservers/controllers, notDLCscience. Freshpublicsnapshot:31COMPLETE,4RUNNING,236WAITING,0scientificFAIL. ActualGPUfourtrainjobscontinueprogress/checkpoints. Restoredonlymissing8privatePythonmonitors pluspublicgroupwatch, completedearly/admission/queuewaitersNOTrestarted. No new/repeatedsciencejobs or globalworker/queuecontrolchanges. ExactverifiedPID/argv/cwdproof resources/daemon_recovery_20261113T1000/RECOVERY_V1.json. functionsstorelostduringdaemonrestart; reloadbridgefromresources/tool_event_bridge_v2.js andcurrenttoolmonitorlistV3 below oncewritten. Initialhealthmay brieflyreadoldutil/fillLIVEwhiletheirfirstAPIqueryfinishes; expecthealthyatnextminute, inspectifnot. B19reportremainsfullydelivered; new4budget/reportworkstillopen.

## 2026-11-13T10:33 UTC private monitoring strengthened

At10:25 onlyDSWcontroller externallyexited143(sourceunknown,noPythonexception); fourDLCsciencescontinuedandalltasksalreadyqueued. Verifieddead/noothermatchingproc thenrestoredcontroller, nowtool13333. Allothermonitorsstilllive. Added `cpt_monitor_supervisor_v1.py`, foregroundtool76319, boundedmax3restarts/role/hour. It onlyrestoresmissingprivateDSWmonitor scripts afterexact/proc identityscan; neverrelaunchesscience/retriesmodels/restartsworkers/changesglobalqueue/killsaliveproc. Existingaliveobserversreused. Newchildobserversstaywithinforegroundsupervisorprocessgroupandareawaitednormally, logsunderresources/private_monitor_supervision_v1. It relaysblock/TUNEprogressfromcontrollerLIVEsofuturecontrollerreplacementneednotrecreateaToolsession. Bothmaincontrollerandprivate-supervisor nowdrainedbybridge; supervisorwait50s,others1s. DurablecurrenthandlesTOOL_MONITOR_SESSIONS_V4.json. Oldhealthv4tool38482 live (duplicateshealthonly,samescope); superviseitselfcoversactualprivateobserversondeath.

At10:18NAT jointSFT E1 fullTUNE87.737595323148 (H50E1=87.422954712309); NAT nativeGRPO Q1=86.556016334025 (H50Q1=84.533905296034). Recordedanalysis/FIRST_MATCHED_TUNE_OBSERVATIONS_V1.json; all10/20budgetsstillrequired, nohyperparam/budgetchanges, noTESTselect. Bothqueuednodesfullyadmitted, noqueuewaitersremaining. B19reportdeliveredunchanged. FinalCPTcosts/scienceaudit/reportbuilderpreparedbutnotexecuted, finalALL_FOURmarkerabsent. Fourcurrentnodestrain/evaluateparallel, ownlifecycleguardsstillblockprematurerelease.

### 2026-11-13 10:59 UTC：新增最高优先级随机选择对照
S2-52已追加本批PLAN：固定正式IL/v2 D48/K32/λ1主库，Base+32候选均匀随机、场景固定S0—S4，20261026/27/28三个选择seed。用户指定最低TEST种子主汇报，全部三次和均值波动保留。现有原生轨迹与真实EC边缓存完整，可纯CPU复用；DSW小面板与既有精确compose逐例误差0。公共任务b16_rselect_eval_three_s52_v1，优先级-10、4CPU/8GiB、0GPU，不抢占在途训练。独立根stage2_random_expert_selection_v1，协议已先于评价冻结。**本目录ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json不得在该新增对照独立验收并写入正式报告前生成**；见resources/ADDITIONAL_SCIENCE_BEFORE_FINAL_MARKER_random_selection_v1.json。旧2节点动态释放依赖也已加入该实验。
新增排队dlc11xxbm3ynxl7w、dlc1b3jx8r6ih2eb：公共等待器工具会话87640，事件目录resources/additional_nodes_queue_watch_v1。

### S2-52已交付（2026-11-13 11:03 UTC）
三种子随机选择已全量独立验收并合并B16正式报告；主行为s20261027 TEST84.1635079，另两次84.1932733／84.2936445。验收路径`../stage2_random_expert_selection_v1/acceptance/COMPLETE_V1.json`。整库缓存复用，0新增GPU推理，未停止在途四组训练。新的最终ALL4标记仍须等四组完整课程、终评、成本与正式报告验收之后生成。

### 最新两个排队实例的接续准备
`dlc11xxbm3ynxl7w`／`dlc1b3jx8r6ih2eb`继续由公共等待器监控；另已准备同身份校验的私有HELLO接入观察器与逐节点占卡利用率／释放观察器，使用全新additional命名，未修改公共队列、worker或旧观察器。只有新鲜HELLO、环境一致、16卡、4320分钟及绑定核查通过后才会加入计算。新增授权路径`resources/additional_nodes_lifecycle_v1/AUTHORIZATION_V1.json`。填充控制器尚未扩展到新增两实例；实际BOUND事件后再按新版本扩展，不向未核验实例投递进程。

### 2026-11-13：用户调整为训练优先与2／3／4推理进程对照
已启动私有controller_v2／finish_v2／supervisor_v2／health_v5；只对165个尚未领取的本组常规评价任务留档并新ID重提，训练任务定义与在途计算完全保留。常规GPU评价降至150+原实验偏移，CPU评分20+偏移并行；训练仍0／1／10／11，不覆盖其他用户最高优先级。留档后45秒检测claim竞争，无重复执行；归档映射见resources/train_first_schedule_v2/EVALUATION_TASK_ALIASES_V1.json。全部epoch检查点和规定的完整TUNE保持，SFT20→30判据、RL10及最终三集合均不变。推理仅比较每卡2／3／4进程，准备DSW与独立16卡验证后才更换评价实现。
用户已停止dlc1b3jx8r6ih2eb，不接入或重启；之前针对该双实例的私有额外接入／利用率／释放观察器已精确停止（未绑定节点、未停止科学任务）。现在仅公共等待dlc11xxbm3ynxl7w，工具session21703，目录resources/additional_single_node_queue_watch_v2。

### 推理2／3／4进程工程对照在DSW进行
脚本`code/cpt_eval_parallel_v1.py benchmark`，DSW终端session7853。固定S248／S249的U1341权重、同128个TUNE场景和S0—S4，直接调用既有生成kernel；仅改多进程启动与计时／内存／输入统计。SFT的2／3／4进程已逐位轨迹对齐，稳态吞吐约2.100／2.744／2.888场景每秒，峰值观察显存22.64／33.97／45.30GiB。RL仍在测，全部通过后才生成DSW门。真实16卡任务`b16_cpt_eval_parallel_true16_v1`已提交，优先级80、16卡80CPU／1024GiB，依赖DSW门，测试DSW胜者与2进程参照、每组1024实际TUNE场景；不能在16卡通过前把新并发用于正式评价。该任务不影响训练0／1／10／11或用户另行最高优先级。新旧提交计算代码均冻结。
完整epoch的训练段外部墙钟占比约1.1—1.3%（含加载／启动／收尾上界，非纯加载时间）；GRPO早期335步段约4%，后续已经是完整epoch。因此暂不复杂合并训练分段，预算和恢复轨迹完全保留。证据resources/train_first_schedule_v2/TRAIN_SEGMENT_OVERHEAD_V1.json。
仅剩dlc11xxbm3ynxl7w排队。单实例私有接入／利用率／释放观察器已改用新v2，AUTHORIZATION_V2.json只含该ID；被用户停止的dlc1b3jx8r6ih2eb不再查询接入、不自动恢复。

DSW每卡2／3／4进程六条件均已完成，全部128场景×五噪声逐位对齐原已验收轨迹；相同正式评分输入及评分器，不改变分数。SFT吞吐2.100／2.744／2.888场景每秒，GRPO3.240／4.541／4.746；DSW两类胜者均4进程。显存分别约22.64／33.97／45.30GiB与1.06／1.60／2.14GiB。完整墙钟与CPU／Reader等待代理／缺页统计见resources/train_first_schedule_v2/DSW_EVAL_PARALLEL_SUMMARY_V1.json及CSV；进程累计时间存在重叠，不能相加称关键路径。真实16卡工程任务仍等空闲资源，不抢占四组训练；在其通过前，所有已排常规评价仍用原2进程kernel。

### 真实16卡通过后的接续实现已提前准备，尚未启用
`cpt_parallel_gate_watch_v1.py`前台会话57222，观察真实16卡任务开始／阶段／失败／最终门。通过后才切换；若仍有空闲科研准备可先做。预备版本controller_v3／finish_v3／supervisor_v3／health_v6和`cpt_requeue_validated_parallel_v3.py`尚未运行。后者只在真实16卡门通过后对尚未领取的sched2评价三段留档、新ID重新连接，保留在途／完成结果；再由controller_v3使用`cpt_eval_validated_dispatch_v1.py`，按已通过真实16卡的SFT／GRPO各自并发值执行完整人口。训练文件、课程、初始化、RNG不改；CPU评分仍原实现。切换时仅精确停止旧私有controller／finish／supervisor／health，不动科学任务与公共worker；先核查准备脚本的源映射与运行状态，再执行，不要提前运行或直接改已提交任务。

### 用户确认的剩余范围（2026-11-13）
第21批两组成本最简工作流按新授权执行。第19批原七条修复工作流全部完成，不重复；用户已明确本轮不为当前四组长训再新增四条修复工作流。剩余即B21＋原四组充分预算课程及完整评价／独立验收／报告／资源收尾。新增队列ID为dlc1n1uk23b5iyuu，与dlc11xxbm3ynxl7w分别由公共等待器托管；原已停止dlc1b3jx8r6ih2eb不恢复。B21优先级25CPU／30GPU高于自身常规验证与推理工程，但低于四组连续训练0／1／10／11，实现闲置资源优先B21且不打断四组训练，不固定绑定实例。B21源资产DSW核验已通过，纯CPU正式资产任务b21_asset_inventory_v1已提交。详见B21/resources/EXECUTION_AUTHORIZATION_V1.json与USER_REMAINING_SCOPE_CLARIFICATION_V1.json。
