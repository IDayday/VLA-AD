# 当前全部科研已验收（2026-11-14T11:31:04.679305+00:00）

B21三阶段与CPT四长训、K2/K3、视觉消融均交付。只剩逐节点利用率≥75%后的授权资源释放；未达者填充，维持前台supervisor32772和就绪缓冲59739，正式结果不再变更。详情见CPT/CURRENT_HANDOFF.md。

---

# 第21批三阶段已完成（2026-11-14T10:58:42.303602+00:00，本段优先）

三阶段科学与报告均验收。总入口`resources/PHASE_DELIVERY_INDEX_V2.json`；第三阶段详情`stage3_official_base_optimization_v1/CURRENT_HANDOFF.md`。正式部署报告`doc/work-output/1113-minimal_repair_workflow_cost_batch21/inference_cost.html`已合并S2/S3，第一阶段成本报告不改。纯官方Base517.758/526.273ms，等价图主方法500.701/506.203ms，达到25ms停止门；全TEST选择与五噪声最终轨迹逐位相同。图replay allocated5.301GiB不代表完整工作集，reserved9.125GiB明确列出。不再新增优化。原四长训均完成规定课程/全部TUNE，剩所选SFT最终TRAIN评分和整批报告；公共监控与逐节点75%后释放继续，不能因本批完成提前释放。

---

# 当前状态（2026-11-14T08:51:32.517544+00:00）

第二阶段已全部完成并验收，正式独立报告：`/mnt/workspace/ReCogDrive/doc/work-output/1113-minimal_repair_workflow_cost_batch21/inference_cost.html`。第一阶段HTML与FINAL SHA均未变化。两份报告由`resources/PHASE_DELIVERY_INDEX_V1.json`统一索引。

- 三路线相同PPU-ZW810E、原128图、32暖机、5重复、16独立单卡副本，card0事前固定。P50/P95/allocated GiB：Base 490.0683/499.6403/5.1032；正式K32 585.6766/598.2862/6.8696；Base33+匹配F 548.4238/555.3290/5.1274。主方法三历史值落入事前5%工程复现范围，未再测速选版本。
- 每请求已审核模型算法FLOPs：15.313364705/15.859034933/15.881519544 TF；标量估算、bicubic268435456 FLOPs上界、实际图缓存与计数关闭编译的限制单列。计时未挂计数器。
- 全128x五噪声x16选择相同；Base33所有33候选核对；最大真实ePDMS误差0.000133831，NC/DAC等约束通过；不冒充新全TEST成绩。
- timing_v2、profiles_v4、startup/formal、acceptance/FINAL_DELIVERY_V1.json，统计为analysis/SUMMARY_V2.json。报告图例V1渲染失败仅CPU，V2修正后通过独立数字/链接/图像/SHA核查，原代码/日志/成本保留。
- 已检查866条公共fill claim，无任何成功测量任务与同节点填充重叠。测量均exclusive+私有禁填充门，当前已回常规SFT评价/空档填充。不再补部署优化或新模型。
- 剩余是原S248/S250完整20轮及按冻结TUNE规则可能续30轮，补齐所有TUNE后选模、全TRAIN/TEST；其他RL两组已完整验收。CPT总报告任务已依赖排队，不占节点等待；仍须全部完成及逐节点真实占卡均值75%方可主动释放。

---

## 2026-11-14T08:15:58.703895+00:00：用户新增第21批第二阶段，正在独占四个非训练资源完成（最新）

- 新增部署复测／每请求FLOPs是必做任务，单独报告inference_cost.html。第一阶段FINAL/报告冻结不动，不能旧FINAL代表第二阶段完成。新范围完整见stage2_inference_cost_v1/CURRENT_HANDOFF.md及原PLAN第二阶段。
- 两SFT照常E18→E19；新任务priority30/exclusive，不抢占在途，不固定实例。S2同机三路线IL_BASE/K32_MAIN/BASE33_F来自原历史正式模型（非G1/G2），固定历史batch_kv_overlap/affine/fast_cached；三DSW五噪声门已PASS，真实16卡门已PASS，正式128×5三路线同机计时在途。
- 三路各自的128例逐请求真实优化图FLOPs任务已排，ic_profile_v4，DSW三路独立计数及capture已覆盖复核PASS后放行。总计与模块分解另跑，DINO线程独立Counter；仅计数eager，计时编译不改；每请求缓存/affine实图保留。不把16卡或5计时重复乘入每请求FLOPs。
- 插值32→32是唯一极小未精确项，以本地ATen三次插值公式每输出256运算保守上界另列；RNG、mask写入和常量初始化另记非浮点MAC。其余矩阵/卷积/注意力＋声明标量估算覆盖。真实128仍须后验独立复核，不把短DSW数当最终分布。
- 计时与profile任务均16GPU/128CPU/384GiB/exclusive，用b21_no_fill_cpu_job_v1守护和现有fill15对b21_的禁填充规则。测量节点实际无fill，其他节点训练照常；结束后自动接SFT验证/空档fill。
- S2公共CLI15729、阶段事件76416已工具托管，主manager13=32772、B21/CPT事件20947保持。functions.store(cpt_sessions_v1)当前为准，新增cpt_event_wait_block_v4在S2阶段变化时也返回。DSW旧67520/68438已结束并从session列表移除，不恢复。
- 待执行/准备：独立真实ePDMS和Base33所有候选QA、全128profile覆盖/统计、禁填充独占证据、历史复现三数比较、独立HTML和FINAL。不要新训练或优化选版本。Base33任一噪声选已生成轨迹；主方法S0固定专家且A3非原G前缀。
- 已给B19添加ADDITIONAL_RELEASE_DEPENDENCY_batch21_inference_stage2_v1，CPT未提交closeout也添加新FINAL门。第21批第一阶段／K23／VIS已全部交付，两RL已齐；两SFT和本次S2未齐，不能先写CPT_ALL_FOUR。

---

## 2026-11-14T02:59:52.543981+00:00：第21批已全部交付；仅两SFT长课程及资源收尾尚待完成（最新）

- 第21批最新acceptance/FINAL_DELIVERY_V2.json，原V1完整保留。G1/G2 TEST91.030186083/90.985573903，G2−G1−0.04461218，区间[−0.16258025,+0.06404821]。完整构建分配GPU-h199.940077/184.825028，增量161.116722/146.001673，成本边界/CPU下界/非连续冷墙钟/估算FLOPs均明确，报告已正式。
- G2原严格原图评分门失败（0.000206947>0.0002）保留，没有放宽epsilon假称通过。额外b21_deployment_semantic_gate_v4.py通过：同四例原图×五噪声20条原G轨迹逐位一致；全TUNE17475缓存候选单例F与正式batchF选择0差异（分数最大差0.000442505）。新semantic receipt在G2/deployment/v2，canonical deployment/v1接受明确标识原严格score门未通过。Runtime/权重/协议未改。
- 补充检查v2的数组维度错误及v3逐例读NPZ低效均留档。只精确停止DSW v3自身PID1773770，新v4一次预载同数组，旧科学不动。private old DSW watch因旧log存在重启退出，bounded后人工在新接受已齐时运行同watch原版，只写FINAL_MODELS正常退出；manager13已恢复HEALTHY，不需再重启。
- VIS最新FINAL_DELIVERY_V2，K23 FINAL_DELIVERY_V1均已正式交付；它们所有私有观察器正常结束，不恢复。当前工具监控只manager13=32772与B21/CPT公共事件20947，functions.store(cpt_sessions_v1)为准。
- 两RL S249/S251均outcomes/costs/training_metrics齐：TEST83.318301506/85.043771837（以各自OUTCOMES为准），全课程10轮、各12完整TUNE点，选U670/U4023。原IL Base86.300309678。SFT S248/S250仍在20轮课程，当前E15左右，不缩短，不因RL结果加新分支；20→30仍按冻结TUNE判据。
- 全四组真正齐后，每个SFT执行cpt_outcomes_v1.py、cpt_costs_v1.py、cpt_training_metrics_v1.py。然后cpt_science_audit_v1.py→cpt_report_stage_v1.py→人工数字/图表审查→cpt_report_closeout_v1.py。三个新报告脚本已准备，尚未执行最终阶段。closeout依赖B21/VIS最新FINAL V2与K23 V1。仍不能提前写ALL_FOUR，写后才释放门可评估；每节点75%实际生命周期门不变。

---

## 2026-11-14T02:24:41.905510+00:00：VIS已全部正式交付；两组RL三集合齐全（最新）

- VIS两组完整科学／成本／原图／报告均已交付，FINAL_DELIVERY_V2.json是最新，V1原接受保留。V2仅纠正“启动器窗口估算GPU-h”标签并另列实际循环时间，不改科学数字。NO_DINO／REUSE_RCD TEST87.857513576／88.594798509；128JPEG card0 P50 588.735903／590.278472ms，最大真实分差均0。已更新PLAN与研究导航。
- VIS公共观察21446与raw等待72986均正常退出0，不恢复。当前工具会话仅manager13=32772、B21/CPT公共事件20947、首次内容37339，另有临时S251本地验收会话，functions.store(cpt_sessions_v1)为准。
- S249完整三集合已完成outcomes/costs/training_metrics：TRAIN87.252925/TUNE86.337804/TEST83.318302，TUNE选U670；完整RL课程196.017594分配GPU-h，所选训练前缀另列。S251三集合刚齐，outcomes/costs正在独立核查，随后运行cpt_training_metrics_v1.py --experiment S251。
- 两组SFT仍在20轮课程，不改预算，不提前封口。四组全齐后按上文science_audit→report_stage→人工表格/来源核对→report_closeout；CPT最终marker仍必须等B21/K23/VIS全部真正完成。cpt_report_stage_v1.py已加入统一参数/吞吐/步时指标，未测总参数/FLOPs明确留空。其余科学代码冻结。
- B21 G2 A4已结束，正在自己的TRAIN/TUNE A摘要，后续F4／全TUNE／终评／成本闭环自动排队。G1已齐；第21批最终未完成，不触发释放。

---

## 2026-11-14T01:43:18.447828+00:00：两组视觉科学结果与当前收尾准备（最新）

- 前台工具监控仍正常：manager13 session32772、公共B21/CPT事件20947、首次内容37339、VIS公共事件21446、VIS原图等待72986；以functions.store(cpt_sessions_v1)实时内容为准。不恢复旧manager或已结束K23观察器。
- VIS两组完整E0—E4 TUNE与TRAIN/TEST科学验收均PASS，均由TUNE选E4。NO_DINO TEST87.857513576（主方法91.036499，差−3.178985）；REUSE_RCD TEST88.594798509（差−2.441701）。不称完全无视觉，也不把复用侧差距唯一解释为缺信息。
- NO_DINO 128原JPEG、16单卡副本、五计时重复和五噪声真实分差核查已PASS：预声明card0 P50 588.735903ms、P95 598.856553ms、峰值6.926356GiB、真实最大分差0。未因其不比主方法更快而挑卡或改协议。
- REUSE_RCD最终F DSW原图与真实16卡工程门已PASS，formal原图计时在途，之后CPU真实评分验收。VIS报告尚未最终交付，不能触发完成门。
- VIS短程F FLOPs已离线复核：NO/RCD分别0.427944936/0.925127278PFLOPs，含16rank各自冻结候选位置编码准备。仅模型逻辑估算，MAC2／标量声明估算；sign为配对标签比较，通信/I/O等不计，原计数和科学验收未改。入口costs/F_LOGICAL_FLOPS_REVIEW_V1.json。
- VIS未提交报告准备代码vis_costs_and_report_stage_v1.py已加入该复核、两种Base质量分组与相应解释，vis_closeout_report_v1.py加入独立数值/SHA/旧文保留核查。等REUSE_RCD原图真实验收后再运行stage→人工检查→closeout，不能提前写FINAL。
- CPT S249/S251各12规定完整TUNE已独立通过：S249选U670（TUNE86.337804）、S251选U4023（87.940554）；原IL TUNE90.685698。正式TRAIN/TEST仍在计算，不先下测试结论。S248/S250继续20轮，按事前规则判断是否30轮。
- 新增仅离线报告准备cpt_training_metrics_v1.py与cpt_report_closeout_v1.py，尚未运行。逐模型先outcomes、costs、training_metrics；全部四组齐后science_audit→report_stage→独立QA/closeout。closeout明确还需B21/K23/VIS全部FINAL，之后才写CPT ALL_FOUR，释放仍需每节点75%门。报告代码未提交，冻结科学计算未动。
- B21 G2 A四轮仍在途；G1已完整接受。其后继预测/F/完整评价及成本报告DAG保持原状。K23已正式交付，不再重跑。

---



## 2026-11-14T00:58:53.092375+00:00：VIS完整评价进度器纠错（最新）
- 无DINO正式F四轮已完成：5364步／343252有效曝光，墙钟110.3309s、launcher0.490359GPU-h、峰值8.045667GB；早期内容自动检查在131.58s完成。训练权重不重训。
- 第一次完整TUNE v1失败，原因16进程共享同一公共progress phase、完整分片8/9批不同造成倒退/总数变化；原2048例门每rank仅1批，未暴露。不是模型/数据损坏。原失败任务/日志/部分输出与分配成本保留。
- 新vis_evaluate_v2.py仅改进度：子rank写本地累计scene-epoch，parent单写公共进度。科学模型/权重/输入/噪声/256位置编码及128评分batch全部不变，完整差分与原因在VIS/resources/evaluation_progress_recovery_v2/。
- DSW复用原2048例，只额外计算128例，生成2176例/E0E1参照，两组都PASS。新公共真实16卡门采用17个数据chunk，让rank0两批、其余一批，明确覆盖不等分片；gate后才放开完整评价。
- 保留旧FAILED定义，15个尚未领取后继定义原样归档并通过45秒竞争检查；新20任务GPU40/CPU39已入队，resources/FULL_EVALUATION_DAG_V2.json，独立DAG/source审计确认无失败/已撤任务依赖。新choices输出scope=formal_progress_v2，原F/formal权重/训练预算原样复用。V1 graph仅历史，不再接续其后继。
- VIS常驻public事件桥换成vis_campaign_observe_v2.py，精确停止旧observer1自身，不动manager13/公共worker/其他监控。前台新session21446，functions.sessions已替换；只将上述一个已审查FAILED列为reviewed_alerts，其他新异常仍唤回。旧CLI watch58536已因真实失败退出，不恢复。
- VIS成本/报告未提交的准备代码已补保留真实失败工程卡时，最后QA只认可REVIEWED_FAILURES_V1.json明列的旧失败，绝不把它改COMPLETE。待新两模型与最终raw完成后再stage/closeout。
# 当前接续摘要（2026-11-13T23:48:30.284686+00:00，覆盖下方旧版本）

- **不结束会话。** 计算中用工具前台监控，禁止反复手动云查询；DSW单卡调试，DLC正式16卡，公共池动态领取，不改全局设施。旧两临时节点已退休，不再恢复。
- 当前六节点：dlc1w6i1ajtowkel、dlc3t5n2jigvd2dv、dlcs6ix3fc8s2qd8、dlcyu96a3b10d9qe、dlc11xxbm3ynxl7w、dlc1n1uk23b5iyuu。
- **监控最新：manager13／controller4／finish4／health10。** manager12/controller3/finish3/health9已按精确PID只停自身；所有公共worker/在途科学不动。manager13 PTY32772，前台公共B21事件20947，VIS公共58536，首次课程内容37339，VIS raw准备97176；functions.store(cpt_sessions_v1)当前五条为准。K23专属watch已正常结束，其旧tail已仅停止自有PID，不再恢复。
- 当前优先：K23最高（现已全部完成）；B21关键链CPU25/GPU28或30；VIS GPU40/CPU39；长训训练0/1/10/11继续；常规评价GPU150+、**CPU151/152+**。59项未领取CPU常规任务保留原定义，45秒竞争检查后以新ID替换，完整科学参数、代码、资源和输出逐项一致；CPT/resources/visual_priority_schedule_v4/INDEPENDENT_METADATA_PARITY_AUDIT_V1.json。公共worker未改。
- K2／K3全量及原图已完成并独立合并第16批报告，K23/acceptance/FINAL_DELIVERY_V1.json。TEST89.57166988／89.85702590，K32正式91.03649903；card0 P50 547.985／545.976ms，真值分差0。仅本范围完成，不代替其余任务。
- B21 G1已三集合和11维成本独立接受：TRAIN93.96786739/TUNE93.54501418/TEST91.03018608，选E4；原图DSW也PASS。FLOPs标量复核V2已生成并更新明确“计算中草稿”报告。G2当前独立TRAIN反馈，s00—05已齐，s06—09四节点并行、其余排队，后接A/F/完整评价和本批成本最终验收，均已排DAG。
- CPT两RL S249/S251已完成10轮独立课程验收，完整TUNE曲线及最终选模还未齐；S248/S250两SFT仍按20／条件30轮训练。四组常规验证不能减少，末尾全TRAIN/TEST仍须完成，不追加新修复工作流。
- VIS两组是正式K32 F-only，无DINO／复用原驾驶视觉，A/库/真实反馈固定。DSW真实训练、共同F重放、完整选择链检查均PASS；实际16训练/推理门、F四轮、E0—E4全TUNE、冻结及完整TRAIN/TEST和独立科学验收均入队，共31项，不依赖B21最终完成，仅受优先级控制。
- VIS原图早期两TUNE fixture V2两组均PASS，所有接口/场景/ego/分数/选择/所选G轨迹误差0，每请求原vision1次、DINO0次。仅2更新F夹具，不称正式成绩/性能。V1缺私有affine_kv导入失败完整保留；已从B21同SHA复制VIS/code/affine_kv.py，不改环境。正式raw wrapper vis_deployment_v1.py在prepare/每worker固定并核验helper SHA，科学runtime未改。
- VIS raw_watch_v1已被manager13收养，等本组独立science→DSW最终F原图→公共实际16/正式16副本128原图/CPU真值。后续准备vis_costs_and_report_stage_v1.py与vis_closeout_report_v1.py均在VIS/code，等两组所有任务接受后运行，source SHA防覆盖K23/CPT报告，最后写VIS FINAL。尚未完成，不能触发释放。
- 原图两组未来正式gate仍不可因fixture通过而省略。VIS科学接受代码vis_accept_model_v1.py已随CPU任务冻结；其余尚未提交的部署/报告准备代码可继续工程核查，已提交科学源不改。
- 所有真实任务结束且各节点生命周期均值≥75%后才可主动释放；空档/最后可fill，B21成本测量同节点含纯CPU阶段禁fill。旧最终标记不覆盖B21/K23/VIS/CPT新增范围。**CPT ALL_FOUR最终门须等四长训、B21、K23、VIS及所有报告真正齐全。**

---

# 第21批、K2／K3、两组视觉消融与四组长训：当前接续

## 2026-11-13 21:59 UTC最新范围追加

第16批S2-53两正式臂VIS-NO-DINO／VIS-REUSE-RCD必做；只换F场景输入，冻结主库与原A E4，不重训A／构库，完整TRAIN/TUNE/TEST及原图性能。当前代码/资产准备，目录B16/stage2_k32_visual_ablation_v1。优先级GPU40／CPU39：低于K23−20/−21及B21既有25/28/30，高于常规CPT GPU150+。不新增跨批完成硬门，依赖缺失可低优先填空。已给B19动态释放门增加ADDITIONAL_RELEASE_DEPENDENCY_batch16_visual_v1.json；CPT全完成标记必须等本项独立验收和报告，禁止因此前范围完成提前释放。


## 2026-11-13 21:34 UTC最新用户调度（覆盖下方所有旧B21→K23顺序）

K2／K3不依赖B21最终验收，最高优先级立即并行。dispatch_k23_v2.py使用GPU−20／CPU−21、新task ID及TASK_GRAPH_V2。watch_k23_complete_workflows_v2.py已由新私有manager12启动，原manager11和等待B21的watch1仅精确PID停自身，其他监控收养，科研与公共worker不动。当前PTY manager12 session86245，公共事件session20947。后续只恢复manager12／watch2，禁止恢复旧B21等待逻辑。证据B16/a5_k2_k3_extension_v1/resources/USER_PARALLEL_HIGHEST_ORDER_V2.json及PRIVATE_MONITOR_HANDOVER_V2.json。B21／K23各自完整科学/成本/报告门仍各自验收；不得用一批完成代替另一批。


## 2026-11-13 20:50 UTC 接续要点（优先于下方旧快照）

- S249 的10轮训练已结束，独立CPU验收 `CPT/acceptance/S249_TRAINING_10E_COMPLETE_V1.json`：13,410次有效更新、858,240次曝光、困难来源429,120次、无AMP跳过，最终Adam步数／16份RNG／采样游标与恢复状态齐全。仅为训练结束，不是完整TUNE选模或最终模型交付；仍需补全规定检查点。
- 第21批G1已完成12/16反馈分片，12／13／14继续计算；S249腾出的节点已自动接第14片，无需改公共调度。其余三组训练仍在进行。
- 私有manager11与部署等待器再次以143退出，已核实精确旧PID不存在后，仅重启同一manager11并收养其他既有监控；原因未建立。恢复证明 `CPT/resources/private_monitor_supervision_v11/RECOVERY_AFTER_SECOND_FRONTEND_EXIT_V1.json`。目前manager前台session6519；原公共事件17263、首片内容72474保留。functions.store(cpt_sessions_v1)为准，仍用事件桥v6；不要恢复已退出的独立critical_wait长终端。
- K2／K3报告扩展代码 `B16/code/report_k23_stage_v1.py` 已准备且语法通过，尚未运行：须等RESULTS_READY，读取两组正式普通验收、三阶段实测与128原图真16性能，插入既有K曲线和紧邻说明；逐字保留旧章节，先备份并生成待独立QA的草稿，不自动覆盖正式报告／不写FINAL。最终仍要人工核验数字、链接、口径并合并后写K23正式交付门。
- 两临时节点仍关闭／退休，不恢复；主六节点继续。上述准备未改科学配置或已提交代码。

更新：2026-11-13 18:33 UTC。此前细节保留在 `manifests/HANDOFF_BEFORE_20261113_1800_V1.md`；本页优先。

## 范围与资源

- 继续两组第21批完整工作流／11维成本验收、随后第16批A5 K2／K3、四组既有充分预算长训及所有规定完整TUNE／最终TRAIN-TEST。第19批七条已验收工作流不重跑，不再为四长训追加修复工作流。
- 当前主池6节点：dlc1w6i1ajtowkel、dlc3t5n2jigvd2dv、dlcs6ix3fc8s2qd8、dlcyu96a3b10d9qe、dlc11xxbm3ynxl7w、dlc1n1uk23b5iyuu。原四组训练优先级0/1/10/11，B21准备CPU25、正式GPU28/30，工程门29，K2/K3在B21最终接受后90，常规TUNE150+。动态领取，不永久绑实验；单卡冒烟仅DSW。
- 两临时节点均已关闭并退休：用户释放8卡dlcsll4i3gopzrpb；16卡dlc1thuozvqgzcyv按最新指令drain空载后主动StopJob。证据 `resources/temporary_nodes_close_v1/COMPLETE.json`。禁止恢复。8卡终态利用率已记录；16卡Stop后GetJob返回OperationForbidden，保留末次有效测量，不冒称最终75%达标。
- 主6节点科学优先，空档填充，逐节点占卡全生命周期均值最低75目标80；自然到期例外保进度如实报告。B21所有方法成本测量（含纯CPU阶段）同节点禁止填充；no_fill_cpu_job_v1及fill15/内核9已部署，不能退回无保护版本。

## 固定科学配置

两组均IL/v2、真实TRAIN、D48/K32/λ1、centroid_D0、原生α2／cap2D0、无CEM/合成/MLP/OT网格。种子20261027。

- G1：3926失败初始三cap各24更新，未合格1557例三cap各40更新A64_WARM，最终2386对。
- G2：仅初始2369对，独立空间／分组／库，不读加强端点。
- A：原生G＋零噪声适配，DIRECT3四轮，32768 TRAIN，全局32，4096更新，固定E4；33742467更新参数。
- F：原生Nav1初始化，六头BCE＋分差加权排序，只更新attention/heads，四轮85813 TRAIN，全局64，5364更新，5800966更新参数。尾批53有效填充64执行，曝光343252/343296分开。
- F必须E0—E4完整TUNE真实混合EC后选最高（平局早epoch）；之后才本组TEST预测及评价。S0信息固定场景选择用于S0—S4，禁止逐噪声择优。辅助三步不能当原G前缀。

## 已接受与恢复

- raw_v2全部TRAIN/TUNE原图输入及scene/ego已测量并打包；TEST映射-1／特征NaN，TUNE Base轨迹NaN，未无用执行G。原始TT前缀是两组共享一次。
- 初始3926全部完成，2369合格；全部A64加强完成，新增17。
- G1旧merge仅行顺序不同，所有逐场景值相同。新ordered_collect_v4按冻结清单恢复顺序，全部数组内容哈希一致，库与原核心逐位一致，D0=.2133620776740851。G2库也完成，D0=.21303255515348152。
- Base旧CPU在520例停滞；专属短任务在原GPU分段结束后验证精确84744任务组身份、4秒零CPU和长时间无输出后只SIGTERM该组。520有效缓存保留，FAILED不抹去。有界v4已完成全部85813×5评分，参考最大误差2.5e-15，原阈值1e-10不变；CPU有效与全部旧失败/新恢复成本分开。
- 本次预处理依赖映射 `resources/preprocessing_recovery_v4/COMPLETE.json`。旧未领取定义保留并45秒claim观察后换新ID；所有冻结源不改。不要依赖旧Base v2/旧warm merge FAILED。
- A/F统计DSW与真16更新权重相同，额外计数≤2%。A_job3/train2、F_job2/train2真实16包装通过；A/F正式尚等自身候选反馈。
- P3实际2/3/4 DSWW与真16 2/4门通过，选每卡4推理；正式worker3/pool3读取独立Base_scoring_v3，TRAIN-only，每组16片；同场顺便保存32768个A目标。G1前两片计算中，首片5分钟后已通过样本、维度、library/五噪声/teacher/float64真实内容核查。
- A-only预测2/3/4 DSWW、真16门通过，按既有实际16选择进程数。
- 新F_choices1对同2048场景E0—E4联合33候选，DSW与真16分数/logit/选择逐位一致。
- 新selected_G_policy2只执行各轮选中原G分支，按(scene,k)跨epoch去重。no_grad与CrossKV兼容；v1 inference_mode失败保留。DSW包括相邻帧样本：轨迹、世界状态、权重、分项、terms与原全候选缓存逐位一致；官方混合EC与完整候选compose逐位一致。新真16门已入队，完成后核查 `engineering/SELECTED_G_REAL16_V1.json`。
- TEST布局final_raw_prefix1已在DSW仅用TUNE4图验证z/mask/aux/scene/ego逐位一致；真16仅32张TUNE图门已入队。F_choices2只增加物理scene源覆盖参数，DSW选择一致；批形变化分数舍入最大1.47e-4，低于2e-4门。
- 原始图像geometry audit DSWW256例均1920x1080、InternVL9 tiles；全TT103288只读JPEG头审计已排CPU，补足P0视觉FLOPs外推依据。

## 后续已排DAG

1. `resources/OWN_TRAIN_FEEDBACK_DAG_V1.json`旧ID由上述recovery映射；两组独立TRAIN真实候选反馈及merge。
2. `resources/A_PREDICTION_AND_F_FORMAL_DAG_V1.json`：本组A四轮→E4 TRAIN/TUNE摘要→本组F四轮。
3. `resources/F_ALL_EPOCH_TUNE_CHOICES_DAG_V1.json`：E0—E4联合选择。
4. `resources/TUNE_OFFICIAL_POLICY_AND_FREEZE_DAG_V1.json`：只执行这些选择的原G5→全部TUNE官方混合EC→冻结F。不得用conditional Base-neighbor标签代替实际混合策略。
5. `resources/FINAL_TRAIN_TEST_FROZEN_EVALUATION_DAG_V1.json`：首次任一F冻结后共享TEST原图前缀，按本组冻结条件预测TEST摘要、选择及只执行选中G5，完整真实TEST；TRAIN复用本组真实候选状态重聚合，TUNE复用选中已完成epoch，不重跑。
6. 最终独立科学验收、会话配对区间、成本三账／11项表、报告数字／链接审计，才写 `acceptance/FINAL_DELIVERY_V1.json`。
7. B21最终接受后才提交K2/K3正式任务，优先于常规长训完整TUNE；当前库已DSW CPU准备，`B16/a5_k2_k3_extension_v1/resources/PREPARED_LIBRARIES_V1.json`。尚未写完整后续wrapper。旧accept_one_ablation只白名单1/4/8/16/32，需要新版本加入2/3，不编辑旧提交源。

## 监控与报告

- DSW私有supervisor10管理controller3/finish3、health9、fill15、原6节点生命周期/释放观察、b21_campaign_observe_v2。仅已核查停止旧supervisor9，所有科学任务/公共worker不动。reviewed历史失败保留，不把未知新失败静默吞掉。
- 工具前台：b21_foreground_events1读取公共snapshot观察器receipt，事件变化返回；first_feedback_content_watch1按5分钟检查各组首正式反馈；any_F_freeze_ready_watch1在首有效F冻结后写共享TEST依赖门。各自工具session在functions.store(cpt_sessions_v1)，事件桥cpt_event_bridge_v5。没有可提前工作时保持静默前台等待，不反复手工轮询、不发final。
- 新正式报告已生成明确“计算中草稿”：`doc/work-output/1113-minimal_repair_workflow_cost_batch21/minimal_workflow_cost.html`，生成器 `code/b21_report_v1.py`。缺实测写待测，不替换成DSW值或历史91.0365；导航已改为执行中。
- 报告v1终态前需完善：完整三账及FLOPs总表（注册矩阵/注意力与标量估计分列）、正式A/F11项包含Total Parameters与Training FLOPs、正式结果/区间及条件措辞。不要只建FINAL marker让仍有“未完成”正文的draft变正式。输入快照analysis/report_v1/LATEST_INPUTS.json。
- `engineering/LOGICAL_FLOPS_COVERAGE_AUDIT_V1.json`已审计20个短相位探针，未知项分类清楚；不是硬件FLOPs实测。CPU几何／I/O／随机与通信不混算，视觉插值辅助上界单列。


### 末尾准备补充
- 已排两组独立全量模型＋11项训练指标验收：resources/INDEPENDENT_MODEL_ACCEPTANCE_DAG_V1.json。验收包含全部CSV／索引／场景选择、TUNE E0—E4规则、与Base及冻结主模型比较、固定Base S0及五噪声均分质量组。GPU-h同时保留任务实际分配时段与launcher时段；训练loop与冻结神经setup FLOPs分开，F的全TRAIN位置编码在每rank重复计算也计入。A峰值字段是peak_GPU_bytes，不能默认错误读成0。
- F_POSITION/联合F_inference短探针已完成，engineering/F_FROZEN_POSITION_AND_INFERENCE_FLOPS_V1.json。完整TRAIN/TUNE图像尺寸审计完成103288例，全部1920x1080、9个InternVL裁块，可支撑固定视觉shape的逻辑FLOPs外推。
- 已冻结构库数值身份resources/PAIR_NUMERIC_IDENTITIES_AND_CLUSTERING_SEEDS_V2.json；提供replay_fixed_library_v2用于等价数组以不同容器编码打包后重建同一库。G2数组键顺序变更后bank全部数组逐位一致；普通np.savez在本例相同键顺序时本身是确定的，不声称有随机ZIP时间戳。旧V1尝试保留，正式交付用V2。
- 仍需完成部署入口与原图DSW一致性、成本三账collector/全覆盖、正式报告终态（当前报告明显草稿），再FINAL_DELIVERY。不要因全量模型acceptance排好就忽略这些交付步骤。


## 2026-11-13 19:xx UTC 本轮新增准备（正式科学任务未改变）
- 临时2节点关闭证据再次核对：仍为Stopped/RETIRED，不恢复；主6正常。
- 事件桥升级为functions.store(cpt_event_bridge_v6)，只返回最新阶段与所有异常，避免历史输出溢出。使用store(cpt_sessions_v1)当前前台session；any-F-freeze旧session143已恢复，当前新session67508。公共启动器/全局控制未改。
- K2/K3 DSW完整冒烟已通过：native G五噪声、A一次真实反向更新、联合F梯度，资源仅DSW0。入口B16/code/smoke_k23_v2.py，证明a5_k2_k3_extension_v1/resources/DSW_GATE_V2.json。V1只在评分原生navsim包命名空间导入失败，原G反馈有效保留，V2仅过程私有包路径补齐；不改公共环境。
- K2/K3正式完整DAG已备妥但没有提交：B16/code/dispatch_k23_v1.py prepare已生成configs/K2.json、K3.json。等待本批FINAL_DELIVERY且all_required_work_complete=true后才submit，优先级90。4片×64推理worker=256，各自全部115434例，源验收使用accept_library_k23_v1.py（不能用旧硬编码1024版）；独立模型验收accept_one_ablation_k23_v1.py加入2/3白名单。A/F课程完全相同。k23_measured_stage_v1测实际GPUh/墙钟/CPU等，旧kernel未记录GPU峰值，不能拿DSW峰值替代。
- K2/K3还必须完成原图时延：PLAN A5第7条规定同128场景、暖机32、重复5、16独立单卡副本、card0主值。watch_k23_complete_workflows_v1.py已在前台等待B21终验，之后提交科学DAG并在各普通模型验收后DSW原图门→公共16卡原图/真实评分门。准备证明B16/a5_k2_k3_extension_v1/resources/PIPELINE_PREPARATION_V2.json。此watch结果齐全只写RESULTS_READY，不写最终报告验收。
- 本批独立部署入口已准备：code/b21_deployment_runtime_v1.py由冻结核心明确派生，直接加载本组库，G2不打开历史G1库；code/b21_deployment_bundle_v1.py在本组F完整TUNE冻结后生成清单并用4张固定TUNE原图做DSW对比。待运行的前台watch为b21_deployment_wait_dsw_v1.py，锁与K23单卡共用DSW_SINGLE_GPU.lock。全组通过后写manifests/FINAL_MODELS.json，不替代最终普通评价或成本验收。原始runtime差分/哈希在engineering/DEPLOYMENT_RUNTIME_DERIVATION_V1.*。
- 报告生成器现在code/b21_report_v2.py（原V1保留），analysis/report_v2/LATEST_INPUTS.json。训练11维在正文拆成两表，未验收仍待测；报告仍为计算中草稿，FINAL标记不能让未完成正文变正式。最终渲染条件已改成READY_FOR_FINAL_REPORT_V1，需成本与模型齐全后才创建。
- 成本快照code/b21_cost_ledger_v3.py输出costs/draft_TIMESTAMP/*，LATEST_DRAFT_V1指最新；只记完成的P3分片调用，不能把计划调用写成已执行。现在仍只是部分完成账，最终phase、CPU实际下界/预留、冷/增量/去重三账需继续完善。GT计数已核对全部3926初始+1557加强。GT评分子进程CPU未记录，必须标为CPU下界，不伪装成完整CPU实耗；原Base失败520例的有效CPU有记录，单独并行墙钟未知。
- 发现旧FLOPs短探针的融合SDPA只计矩阵，未计内部逐点/softmax；离线复核code/b21_flops_scalar_review_v1.py已产生flops/SHORT_PROBE_COUNTS_REVIEW_V2.json，矩阵不变，前向按每score6个标量、反向含重算11个标量估算，明确非硬件精确指令数。模型独立验收V1已冻结仍生成原metrics；此脚本在metrics到齐后应再次运行，产生TRAINING_METRICS_FLOPS_REVIEW_V2.json覆盖报表中的FLOPs估算，不修改原验收/权重/时间。
- A纯推理原探针V1失败、V2诊断保存：inference_mode会暴露composite linear/SDPA，旧计数器漏算矩阵。新CounterMode4明确补公式，A_inference_flops_v3已通过：注册矩阵2726525632512，与训练前向逐位同数；标量估算12786123945；无未知算子。证据engineering/A_INFERENCE_ONLY_FLOPS_V3.json。不重跑正式训练/计时。小融合bias/mask仍不称硬件全精确，限制作清楚。
- 成本V3关键修正：使用SHORT_PROBE_COUNTS_REVIEW_V2、A inference V3，F推理真实key是joint_F_including_position_and_proxy（不能误用joint_F_inference）。当前V3只预备TUNE/终评部分逻辑，完整最终collector还需补齐；不能创建FINAL_DELIVERY。

- K2/K3原图性能的后续链路也已并入watch_k23_complete_workflows_v1：同现有deployment_amended_v1.py（固定偏置入口已支持K动态），正式训练选模后才DSW prepare/worker，再公共16卡REAL16/formal/audit，使用相同既有128JPEG面板。既有Base/K32计时不重算。当前watch前台session1652，等待B21_FINAL；没有提前提交K23正式任务。
- A纯推理FLOPs V3已通过（前台8768退出0）：矩阵2726525632512与训练前向完全相等，标量12786123945；最终成本不要继续使用失败V1或仅诊断V2。对应估算计数器4只在短工程探针启用，不影响正式训练。
- 成本快照V3已运行：costs/draft_20261113T191436Z，明确DLC完成任务范围，DSW工程不伪装免费。仍非终态完整成本，不以103.6596等部分总账当某套模型构建成本。后续最终collector需要补P6及终评/三账/CPU下界/数据体积/完整验收。


## 2026-11-13 20:xx UTC：后续自动收尾与守护升级
- 私有监督器现在为CPT/code/cpt_monitor_supervisor_v11.py，前台session81665；只核验并SIGTERM旧manager10的精确PID3195604，未向任何子进程组/公共worker/科研任务发信号；原子监控全保留并收养。resources/private_monitor_supervision_v11/HANDOVER_FROM_V10.json有证据，初检issues=[]。它新增守护：两组首5分钟内容、any-F-freeze、独立部署DSW、最终成本/报告watch2、K23完整工作流watch。不要回退v10。
- 最终成本/报告自动门：b21_closeout_wait_v2.py，当前前台session40182，先等两组独立模型acceptance及两部署DSW；然后通过公共池提交b21_full_costs_models_and_report_final_acceptance_v1（16CPU/0GPU/priority25/无fill包装），明确after两个模型验收task和require FINAL_MODELS。v1等待器PID3890778因缺显式公开依赖已仅停止其空闲DSW进程，未提交过任务；原码与替换证据保留。manager11守护v2，不恢复v1。
- 后续脚本已备妥：b21_complete_costs_v1.py汇总完整构建/已有共同资产增量/去重DLC账/终评独立账/各神经阶段FLOPs，保留CPU已记录下界与未独立实测冷启动连续墙钟的限制；b21_closeout_v1.py补G2−G1会话配对区间、计数与真实评价等价证据、正式报告及数字/导航审计，全部通过才创建FINAL_DELIVERY(all_required_work_complete=true)，然后K23守护自动正式入队。尚未实际运行，不能预称已最终验收；任何字段错误必须保留失败并按新版本修复。
- 正式报告生成器现在b21_report_v3.py；目前仍显式草稿。最终有完整成本时会画标准Matplotlib卡时分段图（PNG+SVG独立产物，HTML内嵌PNG），展示冷构建/已有共同前置的增量及每阶段FLOPs折叠表；CPU/墙钟/外部预训练的口径限制在正文。所有11项训练指标含总参数和PFLOPs，FLOPs优先用离线复核V2指标。报告版本/source_input快照在analysis/report_v3/，不要回退v1/v2。
- 部署构造器DSW工程已通过engineering/DEPLOYMENT_CONSTRUCTOR_SMOKE_V1.json：确实载入独立G2物理库、原图及原G，补上了原先不在native_setup路径中的affine_kv依赖。仅这一工程冒烟使用历史A/F权重作构造器夹具，不是正式初始化、不是本批模型或成绩；两组实际新权重仍各自完整TUNE冻结后做独立原图replay。私有code/affine_kv.py与既有主流程同SHA，来源在engineering/DEPLOYMENT_AFFINE_HELPER_SOURCE_V1.json。125份冻结模块SHA清单已写manifests/DEPLOYMENT_NATIVE_MODULES_V1.json，实际ENTRY也会固定helper与模块身份。
- B19自己的资源关闭依赖另加ADDITIONAL_RELEASE_DEPENDENCY_batch16_k23_v1.json，防止旧两节点在K23最终报告前被当完成后释放；另外4节点仍由CPT总完成标记控制，该标记必须等B21与K23及报告。
- 无可提前推进的事务时用b21_wait_critical_stage_v1.py前台等待既有公共观察器回执；不重新查询云端/设备。它在A/F/G2新阶段、训练家族结束、每完成4个G1反馈分片、模型接受/最终门，或异常/陈旧监控时返回。既有functions事件桥v6与sessions仍有效；下一次处理新正式A/F开始后，要按5—10分钟要求核验实际loss/梯度/曝光与数据身份，不只看队列或进程。

- K23独立报告验收入口已备妥：B16/code/closeout_k23_report_v1.py。需RESULTS_READY后先运行report_k23_stage_v1，再复核后运行closeout；严格检查正式报告source SHA，防止覆盖同时更新的CPT章节。仅K23范围FINAL，不代替CPT/B16整体完成。

## 2026-11-13 21:20 UTC 监控续接
- 两个临时节点关闭状态不变。公共事件前台改为PTY session20947，manager11改为PTY session75051；functions.store(cpt_sessions_v1)与cpt_event_wait_block_v1（最多10分钟、每50秒工具返回、阶段/异常唤醒）为准。非交互终端143退出的观察与只恢复自身监控的证据在resources/PRIVATE_MONITOR_TERMINAL_INCIDENT_V1.md，不宣称根因已解决。
- G2首片启动317秒后已通过实际4例内容验收，两组首片均已完成，engineering/first_formal_feedback_v1/COMPLETE.json。G1当前15/16片完成，G2开始0/1片；三组剩余长训继续。
- A/F正式首5—10分钟核验的CPU脚本已备：code/b21_training_early_audit_v1.py --group G1_FULL_REFERENCE或G2_INITIAL_ONLY --stage A或F。需对应task STARTED满300秒再运行；检查实际损失/梯度（F内核未记录梯度范数，明确说明）、16卡首批曝光、独立反馈和TRAIN身份。尚未运行，不预称通过。
- CPT新工具code/cpt_training_completion_audit_v1.py可在某组预算训练结束后只验收课程/恢复状态；S249的10轮已通过，不等价完整TUNE或最终交付。

- 21:38 UTC：K23正式28项提交已完成，TASK_GRAPH_V2及SUBMISSION_INDEPENDENCE_AUDIT_V2确认无B21依赖、资源与真实工程依赖齐全。K2实际16卡门已开始。前台另加公共设施watch session94736、K23官方snapshot日志事件tail session89416；当前functions监控桥为cpt_event_wait_block_v2（压缩K23任务状态，阶段变化即唤回）。不恢复旧graph1/dispatch1/watch1。

## 2026-11-13 22:30 UTC视觉消融准备补充

- VS = B16/stage2_k32_visual_ablation_v1。已准备source/config、vis_model_v1/vis_data_v2/vis_train_v2、CPU空间打包、实际16卡launcher/gate及普通评价vis_evaluate_v1（后者尚未DSW检查或提交，需完成评价DAG）。
- 两组DSW真实2更新均PASS：engineering/DSW_training_v2/COMPLETE.json；NO_DINO更新5,800,966参数，REUSE_RCD加814,336适配参数共6,615,302；E0/E1与梯度/曝光/峰值记录齐全。首版数据准备重复访问NPZ完整数组造成重复解压，发现后仅停止自有DSW子进程，旧失败/成本保留，V2改成一次读数组复用，训练内核/预算不变。
- 当前IL原始前视视觉与旧B8全量RAW缓存逐位一致，CPU/在线GPU显式16项求和4×4平均池化也逐位一致：engineering/RAW_VISION_IDENTITY_DSW_V1.json（运行脚本vis_raw_vision_gate_v2.py；V1仅缺少legacy model模块路径，失败保留，不改公共环境）。原raw9×1024×1024，固定pool到576×1024 BF16；adapter LN1024/proj256+tile/grid位置+16query单层crossattn/FFN，不展开搜索。两组只改F，原A/库/真实候选标签复用。
- CPU空间缓存4片及merge沿用V1已排任务；真实16卡训练门/正式F使用PREPARATION_AND_F_TASKS_V2.json的新ID v2。只撤回尚未领取的6个V1 GPU/接受任务、45秒竞争检查通过，原定义留档；旧CPU打包任务未动。替换只精确化launcher元数据：完整feedback数组在RAM预载入，但只有TRAIN索引进入loss，不能声称文件层完全没读TEST；forward仅候选query/ego/scene。F科学代码、初始化、数据、预算不变，launcher现在vis_launch_train_v2.py，训练仍vis_train_v2.py。
- 队列priority严格为VS GPU40/CPU39，低于K23(-20/-21)及B21(25/28/30)，高于常规CPT GPU150+。原图性能与最终科学/报告门尚待实现；不要因为F训练排好就认为新增S2-53已完成。VIS最终交付条件已写B19额外释放依赖，CPT全完成marker也须等VIS。
- 待办：vis_evaluate_v1 DSWW普通输入/置换/共同Finit一致核验与实际16推理；E0—E4全TUNE→冻结→全TRAIN/TEST DAG；各自完整科学/成本与主方法会话区间；原图部署需改Runtime：NO_DINO跳过DINO，REUSE_RCD从同次原vision forward hook取RAW并pool→adapter，不能再跑一遍vision；共同128面板/16独立卡/源权重一致验收；合并报告最后写VS FINAL。

## 2026-11-13 23:05 UTC最新验收与续接（覆盖旧进度）

- CPT S249、S251两组RL均完成10轮并通过独立训练课程验收，见CPT/acceptance/S249_TRAINING_10E_COMPLETE_V1.json、S251同名；各13,410更新/858,240曝光、Adam/RNG/游标齐全、无AMP跳过。完整TUNE和最终选模尚未完成，不写CPT最终门。SFT两组按20/必要30继续。
- K2普通完整已接受：TRAIN93.38310015，TUNE92.82337270，TEST89.57166988（+3.27136020 Base、−1.46482915主方法，会话CI[-1.93904219,-0.96187339]），TUNE选E4。Oracle TRAIN94.60435785/TUNE94.33226156/TEST91.96301000，属于完整邻接EC联合Oracle，同普通口径，不是conditional最大值。原图16副本正式也PASS，card0 P50 547.985124ms/P95 559.121022ms，最大真实分差0；来源B16/accepted/B16_A5_K2_S20261027.json及deployment_amended_v1/A5_K2/ACCEPTANCE.json。K3源反馈/teacher/Oracle已完成，A正在训练；首正式内容自动检查已通过，K3 P3的人工首次内容检查较晚18分钟，真实时间留存，不能声称5分钟验过。
- B21 G1 A已完成4096更新/131072曝光/33742467更新参数，实际内核墙钟3829.52s、17.0201GPU-h；F已完成5364更新/343252有效曝光/5800966参数，117.24s、0.52108GPU-h。只是两段训练，不是完整方法成本或最终成绩。当前G1完整TUNE选中原G分支真实评价，G2候选反馈继续。
- VS两组完整后续评价DAG已提交：resources/FULL_EVALUATION_DAG_V1.json，共另加18项；含2048例同权重实际16推理门、E0—E4完整TUNE、冻结、全TRAIN/TEST。两组旧core scorer复现256例logits/分数/选择误差均0：engineering/FORMAL_CORE_SCORER_REPLAY_V1.json；DSW_CHOICES两组2048例E0/E1固定fixture全通过。vis_evaluate_v1.py固定先按旧全局256行编码position，再按128场景评分，避免换批改变数值平局；只缓存冻结输入，adapter输出每个F epoch重算。
- VS仍缺：独立三集合科学/完整成本验收、原图部署Runtime/DSW/16卡计时及真值一致验收、报告合并与FINAL。F训练和全部评价虽已排好，绝不能当整项交付完成。CPU空间pack为4片共约127GiB，已有RAW全量可复用，当前缓存CPU任务已排且保留，不重复跑视觉模型。
- 新前台监控：VIS公共pool watch session58536；8个声明课程首次内容自动检查watch2 session37339（脚本B21/code/b21_related_training_content_watch_v2.py，不改公共设施），LIVE在engineering/related_training_content_v1。它在5分钟或提前完成后做实际loss/梯度/数据/曝光检查，已通过G1A/G1F/K2A/K3A；待G2A/G2F/两VIS。私有manager12仍PTY86245，公共事件20947，K23公共watch94736及源码snapshot日志tail89416。functions.store(cpt_sessions_v1)六条；函数桥cpt_event_wait_block_v2可前台等待，遇到自有监控退出仅核验后恢复自身。
- 两个临时节点仍Stopped/RETIRED，不再使用。主6节点继续。报告/科学完成及每节点生命周期75%仍为释放前置。源报告K23说明已纠正：Oracle使用完整EC联合求解，与普通口径一致，只是可见信息不同。


## 2026-11-13 23:19 UTC：视觉完整验收与原图链路准备
- VIS新增独立science acceptance两项已排，resources/INDEPENDENT_SCIENCE_ACCEPTANCE_DAG_V1.json，依赖各自完整TRAIN/TEST及已完成全TUNE，CPU39；vis_accept_model_v1.py逐例复算实际EC，核验5364步/16卡/曝光、来源、权重变化、三集合与会话区间，不写FINAL。
- 原图runtime已由正式core严格派生，去掉DINO构造与执行，REUSE_RCD hook同次InternViT实际输出，用固定pool与本组adapter；NO_DINO零场景，车辆分支不变。差分和来源在engineering/DEPLOYMENT_RUNTIME_DERIVATION_V1.*，尚待正式F后DSW原图门，不能称已经通过。
- 新前台vis_raw_watch_v1.py PTY97176等待各自science→DSW共同单卡锁→16副本真值/计时DAG（GPU40/CPU39），已加入functions.store(cpt_sessions_v1)。它不属于manager12；前台若异常需先核验精确自身进程再恢复，不重复运行。
- VIS最终成本/报告stage与独立closeout代码均已备妥未执行，vis_costs_and_report_stage_v1.py/vis_closeout_report_v1.py。等两组完整raw接受后运行，sourceSHA保护同时编辑，正文新增场景证据章节、完整曲线/成本/性能折叠，不覆盖K23/CPT更新。最终报告前才写VIS FINAL。


## 2026-11-13 23:24 UTC：顺位落实到常规CPU评价（最新监控版本13）
- 发现CPT常规CPU评分/合并旧priority20/21可能先占CPU，阻塞B21需要160CPU的反馈任务。本次只将59个尚未领取的自身常规CPU评价任务逐字归档，以新ID及151/152+offset重新提交；45秒claim竞争核查通过。GPU计划、全部科学代码、预算、检查点/采样/RNG及输出路径不变，任何在途计算不停止。来源CPT/resources/visual_priority_schedule_v4/COMPLETE.json及CPU_TASK_ALIASES_V1.json。
- 私有manager12/controller3/finish3/health9经精确PID核验停止，仅为任务元数据迁移；现在必须使用manager13/controller4/finish4/health10，禁止恢复旧版。其他private children原样收养，VIS raw_watch也被manager13收养，不重复DSW。原公共worker/全局控制不动。新manager工具session将在functions.store(cpt_sessions_v1)记录。

- 2026-11-13T23:26:35.335921+00:00：G1三集合及11维训练成本独立验收已完成，acceptance/G1_FULL_REFERENCE.json：TRAIN93.96786739/TUNE93.54501418/TEST91.03018608（+4.72987641 Base，−0.00631295旧主方法），TUNE选E4；独立原图DSW部署也PASS。已对新G1训练metrics执行离线FLOPs标量复核并重渲染明确计算中草稿；G2仍未齐，不能写本批FINAL或称完整构建成本完成。

- 2026-11-13T23:31:07.043272+00:00：开始额外DSW原图Runtime短冒烟，vis_raw_fixture_dsw_v1.py --mode NO_DINO，工具session1473（functions.sessions已加入）。只用两个TUNE原图和2更新F夹具，原正式A/库/G不变，验证同次vision hook、零/复用场景、ego、联合分数/选择与S0原G缓存轨迹；不作新模型成绩或正式时延。通过NO后再做REUSE_RCD；正式F后的DSW→16计时门仍须单独通过。

- 2026-11-13T23:33:57.497784+00:00：VIS早期原图DSW V1在构造器缺少私有affine_kv helper导入处退出，尚未执行样本；保留FAILED与来源。已从B21实际同SHA helper私有复制到VIS/code，未改环境/科学Runtime。fixture V2新目录/新script正跑，session48317；尚未提交的正式raw wrapper已固定helper SHA并在prepare/每个worker校验，不改变科学输入。原watch1未来提交时会固定本wrapper当前SHA；VIS任何正式raw任务尚未提交。

- 2026-11-13T23:35:03.053379+00:00：VIS NO_DINO raw fixture V2已PASS，两TUNE原JPEG的接口/状态/delta/零场景/ego/联合分数/所选G轨迹最大误差全部0；原视觉每次1次，独立DINO0次。开始相同REUSE_RCD V2（functions.sessions记录工具session）。这些仅为2更新F工程夹具，非正式本组成绩或部署时延。

- 2026-11-13T23:37:25.529561+00:00：K23两组科学/16副本128原图/真值评分已齐，report_k23_stage_v1与独立closeout已完成合并，K23/acceptance/FINAL_DELIVERY_V1.json只覆盖K2/K3。TEST K2=89.57166988、K3=89.85702590；原图card0 P50=547.985/545.976ms，最大真实分差均0。已有K曲线与全部旧正文精确保留。VIS两个raw fixture V2也均PASS，两TUNE例全部误差0；正式最终F后的原图门仍不可省略。

- 2026-11-13T23:52:45.136789+00:00：新VIS public snapshot常驻事件桥code/vis_campaign_observe_v1.py已在工具前台启动，resource/campaign_observer_v1/LIVE.json（实际resources/）为准，functions.store(vis_persistent_observer_session_v1)记录session。它不在manager13内，终端异常仅核验自身再恢复。与只等待当时31任务的CLI watch不同，此桥持续覆盖后加raw任务与异常，直到VIS FINAL才结束；不提交/重试科学或改worker。下个现有wait block结束后加入functions.cpt_sessions，避免运行中捕获旧列表覆盖新角色。

- 2026-11-13T23:53:28.175960+00:00：VIS常驻public events已加入functions.cpt_sessions，PTY12302。后续桥用cpt_event_wait_block_v3，VIS阶段/新raw提交/接受也会唤回；原v2保留。当前六条前台角色，manager13正常。

- 2026-11-14T00:40:54.965131+00:00：VIS两组真实16卡两更新工程均通过，acceptance/NO_DINO_REAL16_V1.json与REUSE_RCD同名，初始化/全局首batch精确匹配，更新cosine/L2/最大参数差按事前门接受，不称逐位训练一致。两组2048例实际16联合选择CPU接受和4个CPU pack已开始；NO_DINO正式F进入就绪。报告prep补了Base S0与五噪声均分两种固定分组，不改已冻结science验收代码/新训练，只在最终统计阶段补分组明示。

- 2026-11-14T00:43:01.076904+00:00：两VIS的2048例×E0/E1实际16卡联合选择接受已完成；acceptance/*_CHOICES_REAL16_V1.json分数/logit最大误差均0，选择精确一致。CPU四分片池化正在运行；NO_DINO F正式GPU40已就绪，等待既有CPT推理正常结束领取，未抢占。在途三G2反馈和两SFT继续。

- 2026-11-14T01:02:59.773100+00:00：S249 H50原生GRPO完整12个已训练检查点的TUNE曲线已齐，按既定规则选U670，TUNE86.33780426（原IL TUNE90.68569827）；这是相对原IL下降，不用未更新E0代替一个已续训模型。独立TUNE-only验收acceptance/S249_FULL_TUNE_SELECTION_V1.json已通过，未读TRAIN/TEST，二者正排评价/部分已计算，尚不写最终模型结论。新CPU工具cpt_accept_TUNE_only_v1.py同样可在S251完整选模后验收。两SFT仍20/条件30，不能按该RL负曲线提前停训或删候选。

- 2026-11-14T01:06:55.967178+00:00：进度恢复V2两组2176例不等长真实16门均PASS（E0/E1 logits/score误差0，choice精确，parent scene-epoch=4352），独立MATH_AST_PARITY_V2确认rank/merge/freeze/epoch科学AST完全一致，仅移除通知后比对。NO_DINO完整E0—E4 TUNE已齐并选E4：88.38321042／91.24284558／91.46820402／91.50414641／91.57435717；新权重仍原4轮，不重训。正式主方法TUNE93.54643380；TEST未齐，不提前下结论，TR/TE按V2队列待跑。RCD CPU pack继续。

- 2026-11-14T01:11:01.607401+00:00：NO_DINO完整三集合独立接受：TRAIN92.14489218/TUNE91.57435717/TEST87.85751358；TEST +1.55720390 Base、−3.17898546正式主方法，会话95%CI[-4.0110,-2.3227]；TEST干预99.5554%，不因结果改变预算/阈值。正式raw还未接受。
- VIS raw_watch首次在创建raw DSW日志时因ROOT/logs未准备而退出，尚未启动模型/DSW推理；故障与旧manager恢复日志保留。已创建本批私有logs目录（不改环境或科学代码），精确确认旧watch进程不存在后手动恢复同一watch1，新工具session以functions.sessions为准，manager13会收养。先前自动恢复3/hour额度用尽，因此本次在根因修正后手动恢复，不能自动盲目反复恢复。证明resources/raw_watch_v1/LOG_DIRECTORY_PREPARATION_FIX_V1.json。

- 2026-11-14T01:25:28.661953+00:00：VIS新增仅工程计数的DSW短探针vis_F_flops_short_v1.py，前台session47116已加入functions.sessions；为补强推荐FLOPs指标。私有复制B21 Counter1—4同SHA，两个模式各用原生E0夹具工程副本做1warm+1计数更新，复用同冻结A query，绝不保存/改正式权重或用于选模。计数fwd/bwd/clip+Adam及冻结position setup，使用实际每rank4场景/33候选；CUDA时延不作正式性能。输出engineering/F_SHORT_FLOPS_V1.json尚待未知算子覆盖审查；未审查前仍不能把NA替换成完整硬件FLOPs。短探针未影响DLC科学进程，和raw准备共用DSW单卡锁。
