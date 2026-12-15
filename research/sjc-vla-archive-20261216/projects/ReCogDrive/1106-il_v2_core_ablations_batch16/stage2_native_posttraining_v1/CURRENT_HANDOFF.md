# 原生SFT／DiffGRPO六组后训练执行接续

更新时间：2026-11-09T04:47:39.391376+00:00

- 用户已授权S2-19—24实际执行，覆盖PLAN讨论分支的“仅写计划”；六组各seed20261027，完整TUNE选模、S0—S4评价，不自动补训练种子。
- 所有六组从同一官方IL Base起点，原生头与接口投影共34,329,219可训练参数；VLM冻结，训练复用精确投影前1536缓存，不冻结投影来迁就384缓存。公开源码8个关键方法AST一致。
- 真实TRAIN85813、原IL/v2/S0<70困难3926；真实GT全115434已用官方Scene原生目标重提取。
- 合成父池32768均为自然来源无结果筛选，监督与精确1536缓存已核验；正式训练取先前已验收官方v2 SYNTHETIC规则的8192独立自然来源，SFT/GRPO同池。选择在训练前冻结，不使用任何测试结果。GT明确为移植场景目标，不称真实人类记录。
- 三种采样：困难50%+自然回放50%；自然真实；真实75%+合成25%。不自动展开比例网格。
- SFT首段观察6采样轮，每轮完整TUNE；GRPO首段3072更新，每512完整TUNE，cos1e-5→1e-6。首段不是硬停止预算；合理三次TUNE平台且有效学习及衰减尾段才收尾，仍升则延长。
- DSW原生SFT三类场景实际反向及保存恢复通过；GRPO DSW在进行；SFT真实16卡验收已提交b16_native_SFT_real16_v1，正式长训尚未提交。
- 优先自有六节点。临时四节点均已DRAINED且无在途，不释放节点或停止启动器，不改全局队列控制，不固定实验到节点。
- 公共观察器仍为stage2_paper_supplement_v1/code/shared_public_observer_v2.py，已增加b16_native_posttraining_v1范围；所有新任务由公共队列动态领取。
- 原综合报告已接受版本保存在source_audit/prior_accepted_report/；该接受不覆盖本六组，扩展报告待六组科学验收。goal保持active。

## 2026-11-09T05:00:12.108544+00:00 正式计算已接续
- 临时四节点用户已释放，公共GetJob全部StoppedByUser并已retire，观察范围仅原六节点。
- 原生SFT最初正式首段因GradScaler65536梯度溢出严格退出；原尝试全部保留，AMP_ENGINEERING_CORRECTION_V1记录。init_scale1024+真正GradScaler跳过非有限更新并相同数据/种子重试，预算仅计成功更新；更长20步真实16卡已通过。新SFT输出formal_v2，旧formal不覆盖。
- S219/220/221已按native_train_v4正式重跑；S222/223/224通过DSW及真实16卡，采用同一稳健AMP实现正式训练。第二段已排入，以有界一检查点前瞻与前段CPU完整TUNE重叠，禁止TEST选模。
- 六组首段完整TUNE共18任务已提交，依赖更新模型和评价真实16卡门。评价DSW实际新权重×2场景×5噪声真实v2公式已通过；评价16卡校验排队，等空档动态领取。
- 公共只读观察器handle68401；本批原生实验事件与5—10分钟内容检查handle94826，脚本native_event_wait_v2.py，缓存WAIT_LIVE_V2.json；旧98718私有等待器已核验PID后替换，不影响计算或公共观察器。

## 2026-11-09T05:09:40.818842+00:00 评价进度通道纠正
正式64子进程曾同时写同一公共progress phase，TUNE不均匀分片触发单调性保护。原64例等长16卡门只证明数值，未覆盖此分片；旧v3正式评价任务已通过本批旧验收资格门撤销停在等待，旧定义及已生成真实计划保留，不改变全局控制，不终止在途计算。新v4由子进程写私有进度、父进程唯一汇总；DSW同计划0误差及129例不均匀分片真实16卡门均通过。全部36个检查点的完整TUNE新v4共108任务已排入。正式训练不受影响。旧v3任务不是待科研实验，不要恢复其旧资格门；只看SEGMENTxx_EVALUATION_GRAPH_V4。新前台事件handle95080，WAIT_LIVE_V3；公共handle68401仍在。

## 2026-11-09T05:27:52.421487+00:00 后继与分析代码已备妥
- 六组初始观察课程共6段已按依赖进入队列：SFT每段1341成功更新/85824采样曝光，GRPO每段512成功更新；后续第j段训练依赖前一训练段以及j-2完整TUNE，最多一检查点前瞻，便于CPU评分与GPU更新重叠。训练代码native_train_v4.py；评价唯一有效代码native_evaluate_v4.py，图SEGMENTxx_EVALUATION_GRAPH_V4.json。旧v3评价资格门已撤销，不要恢复。
- 已获首轮完整TUNE：[{"experiment": "S219", "segment": 0, "full_TUNE": 91.28313588083422, "scenes": 17475, "noises": 5}, {"experiment": "S220", "segment": 0, "full_TUNE": 90.51906644550631, "scenes": 17475, "noises": 5}, {"experiment": "S221", "segment": 0, "full_TUNE": 89.49551153004505, "scenes": 17475, "noises": 5}, {"experiment": "S222", "segment": 0, "full_TUNE": 91.36757250662727, "scenes": 17475, "noises": 5}, {"experiment": "S223", "segment": 0, "full_TUNE": 91.15249881939218, "scenes": 17475, "noises": 5}, {"experiment": "S224", "segment": 0, "full_TUNE": 91.68647156025472, "scenes": 17475, "noises": 5}]。均非TEST，不能据此停止或作最终比较。
- 合成GT实际审计完成：8192例，几何与各自v2场景目标吻合；GT独立SYNTHETIC评分均分82.5614、1050零分，NC失败280、DAC失败738、5815例>=90。移植GT并非全高质量；记录不自动按结果筛数据。若SFT合成负面，需结合此证据解释并考虑PLAN允许的唯一保守10%修正，不能从坏监督/短训推出数据无效。GRPO当前首段TUNE对合成已有正向信号。
- 六组全部6段完整TUNE后自动native_curve_review_v1：需要合理平台与LR尾段，不充分则标EXTENSION_REQUIRED，不发TEST。冻结后队列自动运行native_selected_evaluation_dispatch_v1，完成所选更新模型完整TRAIN/TEST（TUNE已齐），同时允许E0回退单独报告。
- 已准备native_selected_accept_v1独立完整评价与质量组/会话区间；尚未提交，应待SELECTED_EVALUATION_GRAPH/选择后挂依赖。native_report_v1将从已归档旧接受版生成含六组章节的新综合报告staging；未运行，不会覆盖他人可能的新改动。最终需QA后正式替换HTML并验收六组，旧综合接受不能代表新scope完成。
- 当前前台监控：公共68401；原生简洁事件/5—10分钟内容检查95080；公共告警与GPU分配空档31629。均只读同一公共缓存，不多次扫云/队列。无新DLC排队节点。原4临时节点用户已释放并retire，仅原6自有节点。第17批第四阶段已全部独立交付。

## 2026-11-09T05:59:20.386144+00:00 两项预留有限配比校准已入队
- 分组诊断TUNE_DATA_RECIPE_DIAGNOSIS_V1：困难GRPO50%第二段原高分组损伤−4.1895，整体89.5592；合成SFT25%第二轮89.8145 vs自然同轮90.6946，且移植GT1050/8192零分。按PLAN原已允许的唯一保守比例，新增同组S222_H25（困难25%）和S221_S10（合成10%），不新增算法/训练seed/第三比例，不用TEST。原六组继续，两个新运行均从原IL重起，不接历史中间权重。
- native_train_v5.py仅用每步累计floor控制精确采样比例；原v4基线脚本及结果不改。两种DSW真实更新通过（BOUNDED_CALIBRATIONS_DSW_V1）；实际16卡原生架构/训练门可复用。两个6段课程及其全TUNE，低优先级125训练/115生成（优先原六组），已按BOUNDED_CALIBRATION_TASK_GRAPH_V1进入队列；生成申请96CPU以便与64CPU评分共存。其余旧v4主任务不改。
- 别修改ACTIVE_TRAINING_SCOPES_V1.json（已在旧任务代码SHA中冻结）；别名统一显式training-scope=formal。native_curve_review_alias_v1、native_selected_alias_dispatch_v1已排入，各自读取独立别名课程/输出；native_selected_alias_accept_v1已准备但尚未提交。
- 最终6逻辑组中S221与S222各在原/保守两个配方间按完整TUNE选代表，所有8次运行保留，不能按TEST选择。native_family_roles_v1.py只读TUNE评审（有CURRENT_REVIEW指针先读指针），未执行/未排队；最终必须冻结角色。native_report_v1.py目前按6主表+8运行完整折叠表/8条曲线组织，未提交，先确保全部8科学接受与角色、实际看曲线，再生成staging和QA交付。
- 若任何初始6段CURVE_REVIEW_V1为NATIVE_CURVE_EXTENSION_REQUIRED，仍需延长同路线、保留初始V1评审并新建最终评审版本/指针及新ID，不能直接冻结或看TEST；旧自动TEST调度会被其状态门正确阻塞。当前尾段扩展代码还未准备。
- 主前台事件现为native_event_wait_v4.py，handle60283，WAIT_LIVE_V4.json；覆盖原6与两别名科学早检。旧95080仅私有等待器已核验PID后替换。公共68401、资源告警31629仍用同一公开缓存。无静默退出/无关环境变更。

## 2026-11-09T06:08:20.628364+00:00 尾段与独立验收已预备
- native_tail_dispatch_v1已为8运行提交条件调度器，仅初始6段完整TUNE评审为EXTENSION_REQUIRED才出队；延续同一权重/优化器/随机状态，在最低LR追加3段，再完整TUNE复审（新V2与CURRENT_REVIEW，不改V1）。平台者不执行尾段，不增加方法/数据配比/训练seed。
- 扩展评审与selected_pointer_dispatch/final_accept均已编译；native_final_accept_dispatch_v1可在每组TUNE冻结后提前排独立科学验收，依赖所选模型完整TRAIN/TUNE/TEST。还未为未冻结组提交该验收。
- 原6节点仍正常，四临时注册已退休；不恢复。监控68401/60283/31629不变。

## 2026-11-09T06:22:41.414550+00:00 自动科学收尾协调器
- native_finish_supervisor_v1.py已在工具托管前台handle39536运行，只读本批评审与接受文件，不扫描公共队列或云。初始V1延长仍由条件队列调度；如V2以后仍需延长，追加同配置3段最低LR尾段，24个检查点仍升则明确报警待审核，不增加配方/种子。
- 每组TUNE冻结后自动提交完整TRAIN/TUNE/TEST依赖的最终独立验收；8组全部TUNE冻结时只读TUNE冻结6个家族角色，并排全部曲线质量组诊断；8组科学接受后排公共实际资源账本和native_report_v1的同一综合HTML staging。
- 等协调器出现REPORT_READY时，需要亲自view_image看native_full_TUNE_curves.png，记录NATIVE_FIGURE_VISUAL_REVIEW_V1，再运行native_report_accept_v1。最终SIX_GROUPS_FINAL_ACCEPTANCE才代表新scope完成。旧接受版80行保持原文/图像完全一致；新章含6逻辑组/8运行、五噪声、组损伤、关键分项、充分训练和资源账本。
- 监控68401/60283/31629及此39536均正常；等待期间用工具托管终端，不结束会话。

## 2026-11-09T06:49:03.705931+00:00 等待计算期间的报告细化
- native_report_v1尚未提交，可编辑准备版：已加6逻辑组测试最高观察的准确命名、8次尝试的五评价噪声/会话区间、TRAIN−TUNE差距/零分输出数/NC-DAC-TTC变化、实际公共资源占用账本。来源去重不称统计独立，更新段时间与真正公共分配时间分开。
- 新准备native_curve_diagnostics_v1（全部检查点TUNE质量组）和native_cost_ledger_v1（公共任务STARTED/退出、资源与失败工程尝试），由finish_supervisor自动提交后生成报告。native_report_accept_v1核验所有8初始化digest完全相同、源IL/参数范围/训练seed、完整数据和指标、图像真实查看及旧报告逐字节保留，再原子晋升新报告。它尚未执行。
- 06:47UTC原6节点全部GPU任务分配16卡，监控新鲜无报警。原SFT三组初始6段仍需尾段；S222_H25首段完整TUNE91.6661，S221_S10首段90.4948。均不是TEST结论。公共68401、主事件60283、资源31629、自动收尾39536仍在。

## 2026-11-09T07:15:28.932884+00:00 首批原生冻结与全量生成内容检查
- S222/S223/S224原6段完整TUNE课程均已冻结，最好更新为segment00；自动已排完整TRAIN/TEST和最终科学验收。native_selected_final_accept_v1现在已被公共任务冻结，后续不能编辑。尚未用任何native TEST结果改变配置或角色。
- S219在9检查点后按预定坡度规则仍需延长，V2和CURRENT_REVIEW保留EXTENSION_REQUIRED；同配置最低LR第10—12段已由finish_supervisor自动追加，不新增方法/配比/种子。
- 对S222/S223完整TRAIN生成实际抽4场景×5噪声，检查更新权重来源、TRAIN身份、NPY哈希、有限5×8×3真实轨迹，分别已生成下界52874/47264场景，已写各generation/EARLY_CONTENT_ACCEPTANCE_V1。没有读取TEST成绩。
- 增加本地科学计时检查native_full_generation_content_watch_v1，工具handle78820，只在每组完整TRAIN生成启动约5分钟后检查一次实际内容，8组全通过即自然退出；不查询公共队列/云。复核代码native_early_full_generation_accept_v1。其余68401/60283/31629/39536正常，前台编排一次等待只使用一份公共缓存。
- functions store提供native_monitor_sessions_v1=[60283,39536,31629,78820]及native_milestone_wait_v1；可await eval("(async()=>{"+load("native_milestone_wait_v1")+"})()")，它只托管以上前台终端，遇关键完成/异常返回。已有正在运行的exec等待cell时只wait，不并行启动第二个。

## 2026-11-09T07:37:08.368150+00:00 正式质量组边界统一，未改训练/评价
- 查出核心质量分组是<70、[70,90]、>90；新增native_selected_final_accept_v1的辅助组用了>=90。Base恰90为TRAIN326/TUNE72/TEST38，需统一。总体ePDMS、分项、五噪声、训练/选模都不受影响；已冻结/在途V1接受脚本与输出不编辑，也不重跑模型或评分。
- native_core_quality_alignment_v1从各所选模型真实SCORES和原IL五噪声重算24行正式质量组，并严格逐pop匹配原已接受主报告QUALITY_GROUPS.json的共同分组。保留V1辅助边界诊断；报告正式表只用该对齐结果，native_report_accept_v1会从原始数组再次独立重算验证。
- native_curve_diagnostics_v1尚未提交，因此准备版已统一含90中间组/严格>90高组；native_report_v1尚未提交，已引入对齐helper并内嵌其SHA来冻结导入代码。最后别把V1辅助分组当正式对比组。

## 2026-11-09T07:49:03.244958+00:00 资源空档告警语义纠正
- 07:42告警复核：当时就绪项只有CPU聚合/评分，并没有可运行GPU任务，属于串行依赖空档，不是worker拒领任务。未更改全局调度、不改冻结任务，也未为填GPU而新增实验。
- 原native_resource_watch_v1把所有QUEUED计入GPU可用工作，已新建v2明确过滤实际resources.gpus>0，保留CPU队列统计。原私有PID1159559相对脚本路径首次绝对名核验未通过，未误杀；按/proc/cwd解析核验及无子进程后精确停止，仅替换私有告警器。新工具handle34445，缓存RESOURCE_WATCH_LIVE_V2；公共68401、主60283、协调39536、内容78820及所有DLC计算均未停止。
- 原计划native部署结构与IL相同，当前未为资源空档增加昂贵微优化网格。代码/资产准备和正式验收继续；主任务依赖解开后自动领取。

## 2026-11-09T08:15:32.049286+00:00 公共只读观察器退出后恢复
- 原工具handle68401返回exit143，PID846772已不存在，缓存停在08:09:05UTC；退出原因未证实。资源告警34445在缓存陈旧>180秒时成功唤醒。未杀计算/节点worker。
- 排除重复观察器后原样重启shared_public_observer_v2.py，同一6节点配置、同一路径LIVE；新工具handle27945，PID1732385，新缓存已确认新鲜。代码、配置、全局队列控制和DLC计算均未改。证据PUBLIC_OBSERVER_RECOVERY_V1.json。
- 当前工具：公共27945，主科学事件60283，资源34445（V2缓存），收尾协调39536，生成内容78820；functions的native_monitor_sessions_v1仍只读后4，不再等待已退出68401。保持单一前台等待cell。

## 2026-11-09T08:40:34.994271+00:00 用户追加S2-25半力度端到端，goal尚不能收尾
- 当前新主λ1/nativeα2。新增半力度λ0.5/effectiveα1/cap1D0，其他同主D48/K32/seed27/DIRECT3。独立代码/清单见../stage2_half_strength_v1/CURRENT_HANDOFF.md，PLAN已追加S2-25。
- native六组继续，不能因SIX_GROUPS_FINAL_ACCEPTANCE通过就完成总goal；还需完成新S225真实反馈、A3/F匹配训练、完整评估及同一报告。允许native章节先验收，之后再并入力度对照，保留各已接受版本。

## 2026-11-09T09:14:01.201986+00:00 八组角色冻结及生成内容检查闭合
- NATIVE_FAMILY_ROLES_V1已只读完整TUNE冻结6家族，S221选10%保守配比、S222选25%困难配比，全部8尝试保留。之后才开始读取已接受TEST作分析，未改变任何配置/epoch。S219最终18个检查点、选segment14；其余review/pointers已冻结，不再延长。
- 原生成内容等待器78820退出143（PID1454102消失），未影响计算；原样恢复私有脚本handle27968后S219和S222_H25实际内容也通过，共8组early原始轨迹/噪声/来源检查齐全，已自然退出。acceptance/ALL_EARLY_GENERATION_CONTENT_ACCEPTANCE_V1记录全8证据。不要再等78820或27968。
- 当前functions等待数组只保留[60283,39536,34445,60580]；公共观察者27945仍独立持续。新增H的60580覆盖S225和公共陈旧/异常监控，native结束后也会持续。总goal仍要求H半力度对照和报告，不因native先闭合而完成。
- 新增纯CPU采样重放native_exposure_audit_v1，不重训/不读TEST，核验成功更新真实／合成／原S0困难曝光及去重池条目。分析产出NATIVE_ACTUAL_SOURCE_EXPOSURE_V1已运行，待并入native报告折叠表。此前自然采样是每段置换顺序，不能误称全量重复有放回；合成池大小不等于该所选早期权重实际见过的合成数量。

## 2026-11-09T09:50:50.091812+00:00 原生scope正式完成
- SIX_GROUPS_FINAL_ACCEPTANCE_V1通过；曲线PNG已由root实际view_image检查，独立QA从真实数组复核全部8组/3范围/五噪声、严格核心质量组、TUNE角色和训练来源，原80行报告原文/图像保持。综合HTML已原子晋升新SHA 37e83a444b89f8372f47926d9e65527477e05bfde77161cb3b323932f432fd84。
- root不得完成总goal：半力度S2-25仍在跑。后续以stage2_half_strength_v1/CURRENT_HANDOFF为主；native私有事件/告警器应自然退出，public27945及H60580继续，不停止计算/节点。
