# 第22批／第16批并行执行：当前交接

更新：2026-11-15T08:49:39.940046+00:00。旧逐次交接原样保存provenance/HANDOFF_BEFORE_CLEAN_CURRENT_20261115T0840.md，其中历史v5/v6读取名单路径的错误说法已在本文件纠正。以实际冻结源码、验收与公共结果为准。

## 授权和资源

执行第22批四条原生G后训练，继续第16批S255三随机库完整工作流。不得结束会话替代前台监控；无可立即推进工作时静默工具等待。不重跑G1，不释放当前六节点，不改公共worker／调度／利用率采集／填充设施。禁止子智能体。DSW单卡调试，DLC正式16卡全部走公共队列。

六个16卡PPU-ZW810E：dlcmyvwgby7htj51、dlc116atxnd38aew、dlc15m4c2309jj0m、dlc1840oi3immu3h、dlc1ehrcazodele4、dlc1h9na4r4joe5k。pod均加-master-0。旧dlc3t5n2jigvd2dv已按用户替换授权释放，禁止恢复。公共pool /mnt/workspace/compute-pool/pools/main。idle fill默认开启，只补无GPU科学任务的空档，不计科研GPU-h／FLOPs；整个节点占卡账单与单路线分配卡时不能混淆。

## 当前前台监控（只依赖这两个）

- session26060：code/b22_controller_v10.py，DSW私有管理员，身份resources/controller_v10/IDENTITY.json，LIVE同目录。PID见最新IDENTITY（旧2339432已替换）（管理前验证cmdline）。
- session41916：code/b22_public_wait_v3.py，调用公共snapshot，六group＋phase变化＋节点健康＋两个私有管理员存活；瞬时ESTALE会告警／恢复而非永久退出。
- resources/CURRENT_ADMIN.json指向真实B22管理员LIVE；替换私有管理员必须更新该指针。旧session已停止或不再依赖，不要重复开控制器。
- B16私有控制器PID222552仍正常；公共占卡利用率服务PID2482654保留。管理这些进程前必须验证实际身份，不能宽泛kill。

等待用上述write_stdin每次≤60秒，可在functions.exec中脚本循环直至阶段事件；不要手动高频status查询，不要final结束turn。

## 用户最新要求已直接落实

- PLAN §3.2/6.1/12.1—12.3明确NAT不做完整TRAIN Base／EC挖掘；BAL各自新建并计成本。共同分组分析不倒算成NAT训练成本。
- SFT LR=3e-6/1e-5/3e-5，各2682更新；GRPO=1e-5/3e-5/1e-4，各672更新。NAT/BAL相同机会。44完整log、4831TUNE场景事前冻结，五噪声真实ePDMS选LR；正式重新从公开IL开始，搜索费用另报。
- 预算B=199.9400766488888 GPU-h，指正式必要构建＋全部规定完整TUNE，不含搜索；允许事前顺序首个实际越界点，无超额百分比上限，再后检查点不得竞争。
- RL记录奖励SD、零方差、非零优势、实际策略logprob梯度组／候选比例；不把它当净参数梯度比例，独立策略／参考参数梯度探针另列。首256 NAT LR1更新零方差4.6997%、策略hook非零95.3003%，只是过程统计，非质量改善。

## 科学固定配置

四路线 B22-SFT-NAT、SFT-BAL、GRPO-NAT、GRPO-BAL；训练种子20261027。仅G去噪／状态时间模块33739011参数更新；projector590208和eta1冻结。SFT驻留34329220，GRPO含固定原IL参考68658440。VLM冻结，仅本批独立原图缓存，不复用历史免费head／特征／GT／困难名单。

TRAIN85813/TUNE17475/TEST12146；BAL用本组IL S0完整官方EC评分<70，3926 hard＋81887互斥nonhard各50%。NAT自然。正式global64，world16，micro1累计4；尾11填充执行计成本，排除有效曝光／梯度。GRPO组8、原生优势gamma.6、参考BC.1。正式／终评为原生G5 FP32 scalar S0—S4，salt20261008，每噪声用本权重自己的前后邻帧EC；无真实九轨迹选择器。

G1冻结参照：TRAIN93.9678673925/TUNE93.5450141848/TEST91.0301860831；构建199.94007665 GPU-h、2462.93916817PFLOPs。终评另3.09292325GPU-h。不得混入91.0365的另一权重分数；G1是已冻结配方／历史公开先验，不是从未触碰TEST的盲测。

## 已完成／当前计算

- 四组各自TRAIN+TUNE原图缓存完成；真实16卡冷门、原生三步实际更新门全部通过。NAT完整TRAIN Base_G5额外调用为0；两BAL独立评分逐例相等，均3926困难。证据NAT_NO_MINING_AND_BAL_FRESH_MATCH_V1。
- NAT SFT三学习率六点面板完成，LR1 E1=90.9323758053最高，选3e-6；独立LR验收已写。formal task b22_sft_nat_formal_train_v1当前RUNNING，实际入口train_v11。预算LR前缀62epoch=83142更新，初段target68epoch=91188；预计前缀201.1896GPU-h不是实际消耗。正式从公开IL重置，不从pilot恢复。
- NAT GRPO LR1仍在原冻结版本训练；其余LR按依赖。BAL SFT LR1完成、LR2继续；BAL GRPO LR1已开始。以最新私有LIVE／公共任务回执为准。
- 当前活动70任务、1262代码引用SHA通过ACTIVE_CODE_HASHES_V5；之后新任务会合法追加。已提交脚本不得热改。

## 恢复记录与冻结版本（防再次路径误读）

CPU原生NAVSIM对象返回父进程未初始化造成旧挖掘失败，用mining_v2/score_v2修复；随后发现train_v5/v6实际仍读hard_mining_v1，两个BAL native16在任何更新前失败。失败和费用保留，新ID恢复。不是算法负结果。

当前映射 resources/SUPERSEDED_TASKS_V5.json（54个被替代ID）；原定义按SHA归档，不能恢复。所有活动依赖闭合，BAL argv训练入口均读verified v2，ACTIVE_TASK_GRAPH_AND_BAL_INPUT_PATHS_V4已验收。26个BAL新task_v4 group b22_BAL_path_recovery_v4，已通过DSW两实际样本更新和真实16卡门。NAT／S255在途未停止。

当前生产入口：
- NAT native/pilot train_v3；BAL native/pilot train_v12（原pilot schedule_v1，读取hard_mining_v2）。
- 正式SFT train_v11（model_v2），正式GRPO train_v8（model_v3共享CPU锚），延长train_v9；都读hard_mining_v2，NAT不读名单。
- 原图 original_v3/cold_pool_v2；评价evaluate_v1（每卡4进程）；CPU官方score_v2；LRselect_v2。
- formal_recipe_v6、course_review_v5、budget_eligibility_v5、curve_rules_v2、terminal_v2、test_cache_v2、cost_ledger_v6、neural_costs_v3。

不要改仍在记录的旧train_v5/v6等，虽然有旧路径，也只是历史或未被执行的code_files引用；不能将其当当前入口。

## 等价工程与成本证据

共享CPU邻帧锚通过DSW及实际16卡奖励/loss/参数梯度逐值一致，连续32更新实测稳态9.4224秒/更新。只用于正式GRPO，pilot原代码不动。不能宣称GPU图／数据策略变化。

LOW_LR_EXTENSION_RESUME_DSW_V2：RNG/scaler/采样/LR一致；恢复参数最大1.30e-7，同种子不间断重复1.59e-7；两例×五噪声轨迹误差3.81e-6m，小于重复7.63e-6m。原严格逐位门失败保留，不能写训练逐位确定。

RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1：已观察算子全覆盖，9tile/2800token前缀15.297148475232TFLOPs，G5每条0.069081757563TFLOPs。生产按实际shape／调用扩展；训练calibration有实际FB/anchor/clip/optimizer并计重试。CPU几何/IO/RNG/通信不冒充神经FLOPs。累计训练checkpoint FLOPs不能跨checkpoint重复相加。

公开IL checkpoint实际0.384GiB，VLM另一路径。暂不额外研发head导出，现有加载的边际优化价值不足；所有当前评价仍evaluate_v1。

## 后续自动流程与未完项

controller_v10会：LR后冻结课程；正式checkpoint原子发布即异步完整TUNE，不阻塞逐epoch训练；训练段结束且全部规定TUNE齐全，按只读成本资格和TUNE平台决定延长或冻结代表。预算资格在实际首个越界或充分课程结束后才永久锁定，防估算低于B时过早冻结。

充分性：默认SFT>=20/RL>=10；最后5完整epoch平台<.05；平台后两次各3epoch真实降低LR且未改善，末LR<=1%。不把默认target当收敛。需要延长则保持同一optimizer/RNG/采样，冻结extension spec后继续。验证未齐不能宣布平台；计划段结束可先补齐曲线，之后作决定。

FINAL_SELECTION_V1必须先冻结，terminal_v2才会提交本组新TEST原图条件（test_cache_v2有实际冻结门及COMMITTED恢复）和去重代表TRAIN/TEST。E0回退、最好更新权重各保留，TEST不能控制训练/选模。DSW raw TEST两例仅验证无标签缓存，无更新模型TEST成绩泄漏。

还须完成：所有正式训练和完整TUNE；充分性/预算选择；TRAIN/TEST终评；用final_score_audit_v1独立验收（已准备，但尚未接入自动controller）；最终成本/图表/正式报告和交付。最终群体按Base五噪声均分<70／70—90含90／>90，区别BAL训练S0阈值。Base原CSV三集合已核验，COMMON_ANALYSIS_BASE_COHORTS_V1是共同分析，不是NAT准备。

正式报告 doc/work-output/1115-cold_start_posttraining_comparison_batch22/cold_start_comparison.html目前PARTIAL；report_v3仅方法／工程进度。不能标完成。所有生成和最终验收后再更新PLAN/导航。单路线任务GPU-h不等于整共享节点账单；idle fill及保留空闲另列。

## 第16批不可丢弃

S254冻结E0评分器已完成，TEST88.7954，不是官方Nav2基线。S255 learned D48内三独立random库constructionseed2026111601/02/03，各一个训练seed20261027，共3模型不是9。C1全完成，另外两库还在反馈/训练链；管理员PID222552继续。

最终必须看到stage2_learned_d48_random_directions_v1/acceptance/FULL_WORKFLOW_COMPLETE_V2.json；finalize_numeric_v2会补全三库数字／成本／TUNE曲线和正式HTML，并检查原报告内容保留。最终还需root独立验收并更新PLAN/交付。不要只看public COMPLETE。

## 充分性规则实现已固定

公共等待仍session41916；B22管理员当前session26060／controller_v10，CURRENT_ADMIN指针已更新。两次降LR观察不要求紧邻；无新改善时可保留此前合格窗口，仅缺一次就补三轮，避免无依据多训三轮。curve_rules_v2（单位验收v3）通过稳定／仍改善／缺窗口／间隔稳定等测试，符合原PLAN，没有读正式TUNE成绩来挑此实现。冻结来源见manifests/SELECTION_AND_STOP_RULES_V1.json及对应协议快照。模型训练代码、正式预算前缀、检查点和种子均未改变。

## 09:40 UTC CPU评分并发与第二条正式课程

- 当前session26060＝controller_v10；session41916＝public_wait_v3，CURRENT_ADMIN已指向v10。
- CPU评分8／13进程DSW与真实DLC节点1022场景×5噪声逐例分数一致；真实节点稳态82.93→57.00秒，13进程约快31%。CPU14与160CPU／16GPU的实际训练同时运行已独立核验。只升级依赖尚未开始的7个CPU正式评分task，新ID_scores_v2；在途GPU和CPU任务均未停止。映射V5当前54项。
- 以后正式完整TUNE／终评由score_v3 --workers13执行，申请14CPU／96GiB；LR面板评分保持冻结score_v2／8CPU。评价数据、权重、公式和选模均不变。GPU预测仍evaluate_v1每卡4进程。budget_eligibility_v5识别旧/新score任务ID，旧式code_files仅历史引用，不能拿旧task ID判断遗漏。
- SFTBAL六点面板完成，选1e-5／E2（91.0472159341，非TEST）；正式已启动，前缀64epoch、初段70epoch。首epoch独立核查85813曝光，hard42907/nonhard42906，unique37295；不将名义epoch误写成85813独立样本。
- 第22批两SFT正式训练、两GRPO的LR短训在推进。第16批C2已到F正式待领，C3还需余下反馈／训练。不得只完成22批就放弃16批。
- manifets/SELECTION_AND_STOP_RULES_V2（实际目录名manifests）仅登记CPU ID解析／并发替换，停止条件与质量标准不改。最终成绩审计helper仍未由controller自动执行；待终评齐全再运行并汇总最终成本／完整报告。

## 10:22 UTC 当前管理员与恢复工程

- 当前前台管理员：controller_v11（session76207）；公共只读事件等待public_wait_v4（session44960），增加rolling recovery和RL signal分组。CURRENT_ADMIN已更新。只切换DSW私有管理进程，在途DLC任务未停止、公共调度未修改。
- ROLLING_RECOVERY_DSW_V1已通过，恢复误差1.5106e-6，RNG/scaler/采样/调用数一致；实际16卡恢复门正在队列推进。通过后未来正式GRPO用train_v14，64更新滚动一次恢复快照，两个临时slot；选模检查点不增加。延长GRPO用train_v15，course_review_v6。SFT在途和LR pilot均不变。
- 成本只读汇总新版cost_ledger_v7 / neural_costs_v4修正CPU LR任务和RECOVERY试验的阶段标签；不改变任何模型或预算。共同分析不转嫁NAT。

10:23 UTC：ROLLING_RECOVERY_REAL16_V1已PASS，独立核查32份rank记录、三次真实DDP更新和192有效曝光；恢复后actor／optimizer／RNG等状态检查通过。未来GRPO正式训练每64更新滚动保存，现有模型/科学选模点不变。协议版本见manifests/SELECTION_AND_STOP_RULES_V3.json。

## CPU验证预留冲突修正（10:44 UTC附近）

旧CPU评分priority21会被排队的GPU推理priority20资源预留阻挡，无法利用训练剩余CPU。只归档依赖尚未启动的21个blocked CPU task，新ID_scores_v3、priority19、仍13进程14CPU。3个READY/claimed评分保留原状；不停止任何在途GPU/CPU任务、不修改公共设施。映射V6，SHA独立审计V7。

当前私有管理员controller_v12（session14728），公共public_wait_v4（session44960）；CURRENT_ADMIN已更新。当前helper：formal_recipe_v7、course_review_v7、budget_eligibility_v7（包含已失败/已归档正式训练实耗，假队列成本验收V2通过）、cost_ledger_v8、neural_costs_v4。train_v14/v15及所有科学配置不变。以后完整TUNE CPU默认priority19，GPU推理20；训练仍-70。旧ready评分最终仍须完整补齐，不丢弃。

## 11:00 UTC附近独立验收与报告

八个已完成pilot（六SFT、NAT/BAL各首RL）已逐rank核查全部更新／曝光／冻结参数／初始digest，见acceptance/<group>/LR*_FULL_UPDATES_INDEPENDENT_V1.json，脚本pilot_independent_accept_v1；后续pilot完成后可继续运行，只处理未验收的完成项，不新增GPU实验。两GRPO首候选各43008组完整信号统计均已完成：NAT零方差4.83398%、策略logprob反传95.16602%；BAL5.23624%／94.76376%。不将hook当净参数梯度或质量提升。

正式HTML已由report_v5更新为PARTIAL，加入完整信号表、16卡滚动恢复、CPU并行准入和当前进度；旧页保留provenance/REPORT_BEFORE_PROGRESS_V5.html。结构/数字QA见REPORT_PROGRESS_STRUCTURE_V5.json。成本当前cost_ledger_v8 / neural_costs_v4；尚未终评，绝不可标定稿。两个正式SFT继续，两GRPO分别pilot LR2在跑；完整TUNE已有CPU并行评分在途。

## 后续GPU验证CPU余量调整

S255第三库反馈已全齐，但teacher16CPU和merge32CPU不适合160CPU GPU任务仅剩15CPU的余量。为避免被不断接续的验证占住资源，controller_v13对**以后新创建**的正式TUNE GPU验证请求128CPU（64推理进程，仍每卡4进程）/priority18，CPU官方评分14CPU/priority17。已有任务、代码、权重、候选点、训练和公共设施全部不动，不归档READY任务，不改节点状态。留出的47CPU可容纳S255纯CPU依赖；它们仍priority0，优先于普通验证，四条持续训练仍−70。所有旧检查点必须补齐，新的优先级仅影响执行顺序。

当前管理员controller_v13；course_review_v7／budget_eligibility_v7／formal_recipe_v7／cost_ledger_v8保持不变。公共监控仍public_wait_v4(session44960)。

## 11:20 UTC附近实际进展

controller_v13当前前台session2214；public_wait_v4仍session44960。真实128CPU完整评价内容核查PASS（FIRST_128CPU_FULL_EVAL_REAL16_V1）：64进程、16卡、17475场景×5噪声均齐，源码不变。实际CPU评分与16GPU正式训练同节点／CPU核不重叠证明已落盘CPU_SCORE_ADMISSION_ACTUAL_CONCURRENCY_V1。

两SFT首个完成的完整TUNE均独立抽查当前策略前邻帧EC，40噪声样例重算误差0，见acceptance/<group>/FULL_TUNE_CURRENT_POLICY_REAGGREGATION_V1.json。NAT已核查的是U5364=90.6854502，BAL U1341=90.8502916；阶段不同，不能据此做采样因果比较或提前停止。它们都不是TEST或冻结代表。独立helper b22_TUNE_policy_independent_accept_v1每组只核查首个完成项，不重复CPU模拟。

NAT GRPO LR2已完成并接续LR3；BAL LR2继续。S255第三库teacher已完成、merge在途、A3真实16卡门已经启动，CPU前置不再被验证排队阻挡。两库已全完成，仍须等第三库匹配完整流程及最终V2验收，不能遗漏16批收尾。

11:31 UTC附近：报告更新为report_v6／REPORT_PROGRESS_STRUCTURE_V6（仍PARTIAL），加入8个已完成完整TUNE点及实际LR曲线，图已目视检查，数值与CSV逐项核对。图源analysis/figure_snapshots/20261115T113053_816065Z，生成器plot_TUNE_curves_v1，仅TUNE，空缺点不填零。后续可重新生成快照再运行report_v6；定稿前仍须完整课程／终评／成本审计，不把当前进展当最终代表。

11:56 UTC：只读public_wait_v4前台session44960收到143退出，旧PID2995162已不存在，原因未推断。两批私有管理员均存活、进度新鲜，未停止任何科研计算。原只读脚本已恢复为**session26596**；B22管理员仍controller_v13／session2214／PID3266345。CURRENT_ADMIN指针不变。恢复证据resources/public_wait_v4/RESTART_AFTER_143_20261115T1156Z.json。以后不要再等已退出的44960。

2026-11-15 12:52 UTC附近：第16批S254/S255现已全部独立验收并关闭，三库TEST90.3298171640／90.1378044711／90.1864232344，均值90.2180149565。报告／PLAN／导航已更新，交付在16批resources/S254_S255_FINAL_DELIVERY_V1.json。root_delivery_accept_v1实际已PASS全三模型，不再列16批剩余计算。第22批继续；六节点保留，释放出来的资源由现有队列动态接续验证。当前前台admin session2214，public monitor26596。

LR独立质量检查已准备code/b22_LR_selection_independent_accept_v1.py，直接重算固定4831×5面板六点真实均分及预声明LR×update集合、严格择优/并列规则。已有两SFT LR独立记录保留不覆盖；两GRPO选择冻结后运行此脚本即可，不新增候选或读取TEST。pilot终点更新／曝光独立检查仍用pilot_independent_accept_v1；当前已核查9个完成pilot，其余结束后继续。

13:23 UTC：成本初账、神经FLOPs初账、46点完整TUNE与实际LR快照已刷新；正式HTML仍PARTIAL，当前生成器为report_v7（仅把旧阶段源码审计的链接名明确为阶段核查，避免暗示旧SHA记录覆盖之后新提交）。图源analysis/figure_snapshots/20261115T132339_495972Z，资源REPORT_SCAFFOLD_V7为当前报告SHA；acceptance/report_updates保存每次更新证据，旧HTML按SHA保留provenance。后续图生成请设MPLCONFIGDIR=runtime/matplotlib（本批私有路径），不改变公共环境。两GRPO尚待完成LR3／LR2等后续流程，没有新TEST成绩或最终代表。

## 13:56 UTC 私有编排进程改为独立会话（覆盖旧前台admin入口）

旧前台admin session2214／PID3266345收到143退出，已核实进程不存在；DLC任务继续正常。沿用16批已经验证的任务私有keeper模式：code/b22_controller_service_v1.py在独立OS session内runpy同一controller_v13（不是新科学版本），持有单例锁；PID4077493，身份／原前台回执／启动和LIVE核验保存在resources/controller_service_v1。无额外GPU计算、无科学失败自动重试、未改公共设施或节点。

当前CURRENT_ADMIN仍指向controller_v13/LIVE，现PID和keeper相同；实际/proc命令行包含**b22_controller_service_v1.py**，不是直接v13。后续停止/恢复前应核实该wrapper与SERVICE_IDENTITY，不能沿用旧pid。服务不忽略显式TERM，仍可正常停止；不应据终端关闭主动停止它。

**前台等待改为两条：session79826是controller_v13/EVENTS.jsonl的tail；session26596是公共public_wait_v4。不要再等已退出的2214或44960。** 新tail输出普通JSON event/data（任务变化是data数组），根等待过滤需要兼容data与changes数组，并捕捉formal_train／terminal／TEST_raw完成。前台公共监控持续核验私有keeper的LIVE/PID和DLC状态，科研代码/配置/检查点/预算未变。

当前完整pilot已核查10个，BAL LR2刚完成并接续LR3，NAT LR3在进行。16批已经全部交付，不再列其计算为剩余任务。

14:03 UTC：NAT GRPO第三LR完成，终点全部672更新／43008有效曝光独立验收已PASS（目前11个完成pilot已验收）；其六面板GPU生成已启动，后续六CPU评分／LR冻结会按队列推进。BAL仍第三LR。

SIGNAL_REAL16_V1实际16设备独立参数梯度探针通过：15／16个独立训练场景的策略参数梯度非零，参考BC梯度16／16非零；一个零方差场景策略梯度0而参考梯度非0。它从原始IL对每卡一个场景做autograd.grad，没有DDP平均或optimizer更新，不能冒充整段有效更新比例。策略梯度norm均值0.52138，**未加权**参考均值4.51679；生产reference_BC_coefficient=0.1，不能拿未加权参考norm宣称参考压倒策略。解释验收SIGNAL_REAL16_INDEPENDENT_V1由code/b22_signal_independent_accept_v2.py生成（v1曾引用错误配置键，在读取阶段退出，没有改变任何科研任务；正确键为reference_BC_coefficient）。后续整段仍以奖励SD／优势／策略hook统计＋TUNE为准。

## 14:34 UTC NAT GRPO正式课程启动

六面板完整真实分：LR1e-5 U336=91.9614150／U672=91.8919443；3e-5 U336=90.3035608／U672=90.0668137；1e-4 U336=88.4740388／U672=88.4613921。仅固定4831例44log面板，不是完整TUNE／TEST。按规则选1e-5，LR_SELECTION_INDEPENDENT_V1已逐数组重算PASS。

最高优先级b22_grpo_nat_formal_train_v1已启动，train_v14／Modelv3，世界16、CPU160、global64、recovery64。FORMAL_ORIGINAL_START_V1核实inherited0、原public head digest与原IL一致，未继承pilot权重／optimizer。首次5分钟内容检查仍由私有keeper自动执行。

正式NAT GRPO预估prefix4epoch、目标初段10epoch=13410更新（不是充分性停止上限）。**expected_prefix_GPUh=242.6510是预测值，不是实耗**，B仍199.9401；按事前“首个越界点不设超额百分比cap”规则，最终必须展示真实边界成本和超额，不可写成恰好200。质量选模/停止仍只读完整TUNE与事前规则，不看TEST。BAL第三LR在途，后续相同机会。

15:54 UTC：NAT GRPO U336（约0.25056名义epoch）的完整17475×5 TUNE已完成，91.9915709699 ePDMS，较IL完整TUNE90.6856982701提高1.3058726999。FULL_TUNE_CURRENT_POLICY_REAGGREGATION_V1已独立检查覆盖、索引、预测arg权重身份和40个当前邻帧EC样本，重算最大误差0；不称最终模型、TEST或充分收敛。前台过滤现已将b22_grpo_nat加入first_TUNE_audited_groups，后续普通单点完成无需逐个唤醒，完整曲线仍全部保留／评价。BAL第3LR仍在推进，结束后完成最后六点面板再冻结LR。

## 16:07 UTC 接续检查与报告初账

- 十二组LR pilot全部完成终点／实际曝光／更新有限性／原IL初始化独立验收。BAL最后六个面板仍在评价，尚未冻结其正式LR；不能提前采用最高训练loss改善点。
- 当前前台事件tail为session79826，公共等待为session26596；实际编排keeper PID4077493／controller_service_v1内运行同一controller_v13。保持六节点与公共设施，不恢复旧前台管理员或已释放节点。
- 报告report_v8已更新为103个完整TUNE观察点和实际LR；仍PARTIAL，没有新增TEST或最终模型结论。结构、CSV数字和导航锚已核验，见acceptance/report_updates。
- 成本离线汇总改用cost_ledger_v9：明确把shared_CPU_anchors_native32工程门列为engineering（该探针读取LR1配置，但用途不是LR搜索）。旧账保留，科学配置、正式预算资格程序及已提交代码均不变。新账CURRENT_LEDGER_V9仍只含已结束任务，不能把正在训练的成本当零或据此作最终预算比较。神经FLOPs仍neural_costs_v4；最终需结合完整课程和终评另行审计。

16:25 UTC：BAL GRPO六点质量筛选独立PASS，1e-5 U336=91.1981526745、U672=90.8975044300；3e-5为90.5183632396／89.6821741406；1e-4为87.7668173508／87.3218784573。正式已提交并核验inherited0、原IL digest、固定参考及33739011可训练参数，见FORMAL_ORIGINAL_START_V1。两GRPO均选1e-5。BAL预计预算前缀226.8863 GPU-h仅为估计，实际资格仍按原规则，不能写成实耗。

正式训练段结束后可用新CPU验收helper `b22_formal_segment_independent_accept_v1.py --group GROUP`：逐rank逐更新核对完整TRAIN曝光、按预声明seed重建的精确抽样游标、有效尾批、实际LR、有限loss/gradient和冻结模块；不读TUNE／TEST，不替代充分训练规则或成本验收。会跳过未完成段及已验收段，输出acceptance/GROUP/formal_segments/TASK.json。当前只是准备好，尚没有完成正式段可验收。

16:55 UTC：只读公共监控session26596收到143退出，PID3494808已不存在；私有keeper4077493的LIVE仍新鲜且在途科学计算未中断。原脚本不变已恢复为前台session20975，事件tail仍79826。退出原因未推断，现场记录在resources/public_wait_v4/RESTART_AFTER_143_20261115T*.json；以后不要再等26596。

17:22 UTC：SFT-NAT首段68epoch／91188更新完成。新formal_segment_independent_accept_v1逐rank逐更新精确重建抽样、LR、尾批及有限loss/gradient全部PASS，真实有效曝光5835284，padding748。末端完整TUNE仍未齐，不能冻结或宣布收敛。17:23成本snapshot记录该训练段8.6090h墙钟／137.7446GPU-h、166.8539PFLOPs、141.3064CPU body小时（已声明下界），训练峰值allocated0.8630GiB。上述只指训练段，不含冷准备、验证、搜索；全流程预算资格尚未冻结。costs/course_snapshots/20261115T172306_654004Z/B22-SFT-NAT.json。

成本汇总helper code/b22_course_cost_summary_v1.py已实际验证SFT-NAT。它只读完成receipt和CURRENT_LEDGER_V9，按不同trial/scope的最后累计checkpoint计一次FLOPs，CPU parent与measured reward加和、避免再加重叠的reaped-child；输出不可变course_snapshots。当前仍PARTIAL：未完成队列时间不当零、生产中途FLOPs可能比已结束任务更靠前、TEST raw prefix FLOPs需最终显式补入；selected prefix CPU未逐检查点记录，不按比例伪摊。最终成本和报告仍须全链验收。

17:36 UTC：BAL GRPO首个完整TUNE U336=91.4953781835，较原IL TUNE提高0.8096799134；独立覆盖／权重／当前策略邻帧EC重聚合已PASS。四组首个完整TUNE现均完成独立检查，前台过滤可不再因普通BAL TUNE单点完成唤醒。仍无新增TEST或充分课程结论。

已准备冻结选择独立验收helper b22_frozen_selection_independent_accept_v1.py --group GROUP；最终代表冻结后运行，逐个完整TUNE矩阵重算、检查所有规定更新、成本单独首个越界点资格、四种角色argmax与选中权重实文件SHA，不读取更新策略TEST。它不替代课程充分性／完整成本审计；当前尚无冻结代表可验收。

17:44 UTC：SFT-NAT全部68个完整TUNE完成、STOP条件通过、四角色均选E46/U61686=91.0085873784；冻结选择独立验收已重算全部68矩阵／资格／argmax与实文件SHA，PASS。预算首个越界E66/U88506实际202.8378532889GPU-h；充分课程构建含TUNE208.9301892978GPU-h，均不含另列搜索／工程／终评。terminal_v2已自动接续本组独立TEST raw及去重TRAIN/TEST，未看TEST控制训练。report_v9为当前PARTIAL生成器，133个完整TUNE观察点，新增已冻结代表及实际边界费用；不标全批定稿。v9草稿生成一度因文本插入定位失配未建立文件，已修正并通过QA；未影响科学任务或既有报告，旧HTML保留provenance。

17:50 UTC：SFT-NAT独立TEST原图条件已完成；terminal_raw_independent_accept_v1核验12146例、32逻辑worker／16物理卡、全部COMMITTED／mapping、无GT或Base挖掘标签，12146条实际raw call均已记录且无重放。z仅每shard首末行核查有限，aux全量核查，不能称重扫全部z。TERMINAL_RAW_TEST_CACHE_V1含原图FLOPs、CPU body及显存，终评成本另计。
成本helper升级为b22_course_cost_summary_v2：先把CURRENT_LEDGER_V9按SHA保存到不可变queue_ledger_snapshots，避免后续刷新破坏旧snapshot引用；同时显式接入独立TEST raw成本。v1历史snapshot保留但其CURRENT ledger引用会随刷新改变，不作为最终静态审计来源。最终汇总用v2，科学任务不变。

17:53 UTC：SFT-NAT TEST原生G5预测已完成，terminal_predictions_independent_accept_v1逐分片与最终数组精确核对12146×5×8×3、16卡／64逻辑worker、原始20261008逐token S0—S4噪声、冻结E46权重和TEST_v2缓存身份均PASS。普通官方ePDMS仍需CPU评价，完整TRAIN亦在后续链中。此预测helper会对每组所有已完成FINAL预测补验收，完成TRAIN时再次运行。最终分数helper仍须TRAIN/TEST都齐后运行，不能只看一次COMPLETE。
G1费用源已复核：199.9401构建仅TRAIN/TUNE，TEST raw确实在独立终评3.0929GPU-h中，不存在把G1 TEST前缀免费算进对照的情形；不重跑G1。

17:56 UTC：SFT-NAT完整TRAIN原生预测也完成，terminal_predictions独立验收85813×5、64worker分片与总数组逐值相同PASS。TRAIN/TEST两条官方CPU评分仍需完成，final_score_audit在缺任一集合时按设计不写最终验收；勿把无输出当失败。

18:01 UTC附近：新增本批只读评价内容等待器code/b22_phase_content_wait_v1.py，前台session42156（不调度、不改科学任务、不使用GPU）。原生训练早检仍由keeper执行；这个补充检查尚在运行的长预测／CPU评分／TEST raw，在5分钟后核对实际committed输入或评分chunk，已有晚查如实标late。CPU chunk核验实际模拟状态和标量分项范围；GPU预测的冻结实现不发布中间轨迹，因此早检只能核对真实缓存输入、明确权重spec和各worker已完成场景，完成时另用完整轨迹独立验收，不把进度数当输出正确性。状态与检查在resources/evaluation_content_wait_v1；事件tail79826、公共监控20975、keeper4077493不变。后续静默等待可同时托管这3个前台session，内容监控仅在NEEDS_REVIEW/退出时唤醒，其普通PASS自动落盘。

18:03 UTC：首条新策略TEST为SFT-NAT冻结E46，86.7493497298 ePDMS，较IL Base86.3003096778提高0.4490400519；五噪声86.9026115368／86.7351487450／86.6698325606／86.7433090261／86.6958467804。TERMINAL_TEST_MATRIX_V1已独立核对12146×5、索引、权重、均分／五噪声，完整TRAIN和成本仍待。该TEST不用于改变其他路线的LR／训练／停止，四条课程依旧只由完整TUNE及已冻结规则控制。对照G1仍91.0301860831（不要换用91.036499的历史权重）。当前report_v9时间为17:46，尚无新策略TEST表，下一次全组终评／报告刷新再加入此值。

18:20 UTC：SFT-BAL首段70epoch／93870更新完成，正式段精确抽样／LR／全rank更新独立验收PASS；有效曝光6006910、padding770、TRAIN覆盖85813例，hard曝光3003455。仍有末尾完整TUNE未齐，终止／冻结由原规则决定。当前已完成TUNE中的最好是E12/U16092=91.7485561211；不是最终结论，更不是TEST。

18:41 UTC：SFT-BAL全部70点完整TUNE齐、充分性通过，四角色均选E12/U16092=91.7485561211；冻结选择独立审计PASS。预算首个越界E65/U87165实际201.0287076933GPU-h，充分课程构建含TUNE215.6196153156GPU-h，不含搜索／工程／终评。已自动提交自身TEST raw与去重TRAIN/TEST；原生SFT两条课程均关闭，不根据未来TEST再训。两GRPO正式仍在推进。

18:47 UTC：SFT-BAL独立TEST raw缓存已完成并通过terminal_raw_independent_accept_v1（12146例／32逻辑worker／16卡、全部提交／映射、无标签、全实际calls计账）。后续TRAIN/TEST原生G5与官方CPU评分继续，未改变权重。已准备report_v10及outcomes_fragment_v1，只读取FINAL_SCORES_V1中完整三集合已验收的结果和群体／会话区间；尚未运行v10，当前正式HTML生成版本仍v9。

18:50 UTC：只读内容等待器v1曾把公共task argv中的{workspace}当成实际目录，导致BAL TRAIN早检读取spec时告警；科学任务参数由公共worker正常展开，未受影响。只停止经PID/argv确认的v1监控，旧attention保留。v2在DSW解析占位符后真实BAL TRAIN早检PASS，elapsed<600s，见evaluation_content_wait_v2/PLACEHOLDER_RESOLUTION_ACCEPTANCE_V1。新前台内容monitor **session41606**，旧42156已主动停止，不恢复。事件tail79826、公共monitor20975、keeper4077493不变。以后静默等这三session；v2普通PASS落盘，不必唤醒，NEEDS_REVIEW或退出才处理。

成本helper最新为course_cost_summary_v3（v2及旧snapshot保留）：原生训练每卡1进程，Torch allocated/reserved可标为每卡训练进程峰值；冷前缀每卡2进程、G5评价每卡4进程，其receipt Torch峰值必须标**每工作进程**，不能冒充物理整卡并发峰值，也不把各自不同时间的max简单相加称实测。v3改清这些输出名并保存限制；尚未测得的驱动/并发整卡峰值如实留空。终评和冻结模型配置不变。后续最终课程费用汇总用v3（同样保存不可变队列ledger并接入TEST raw），不要再拿旧per-worker字段作整卡最高占用。

18:55 UTC：SFT-BAL完整TRAIN原生G5预测已完成并通过分片精确合并／索引／噪声／权重独立验收；TEST预测同样PASS。两组SFT目前只等普通官方CPU终评的剩余部分，不新增训练。两组RL课程保持原配置运行。

18:59 UTC：SFT-BAL冻结E12 TEST完成并独立矩阵核对，87.6438821887 ePDMS，较IL Base+1.3435725109；五噪声87.6952918919／87.5565401554／87.7285947342／87.5972945631／87.6416895989。TERMINAL_TEST_MATRIX_V1已保存；完整TRAIN与成本仍待，不以此调整其余路线或科学配置。SFT-NAT TEST仍86.7493497298（+0.4490400519）。两个正式LR不同，只称相同有限搜索机会下路线差异，不把全部增量单归采样。

用户重申六节点各自占卡累计均值最低75%、目标80%。19:17现场核查：四空闲节点填充RUNNING，最近15分钟99.69—99.74%；两个GRPO长期运行节点最近41.60%／44.28%，累计47.23%／63.46%，全部累计约47—66%，覆盖>99.5%。不能保证固定两节点持续长训后、三天上限内仅靠末尾填充补到75。已准备resources/utilization_control/NODEWISE_ROTATION_PROPOSAL_V1.md，拟请用户确认是否允许保存后的分段迁移以平衡各节点；未经答复不打断在途，不改公共设施。最低75按每节点，不能用四高两低平均达标或重置窗口。当前四空闲持续填充、两GRPO继续、报告／验收继续。

用户已答复资源调度取舍：**不打断训练吧**。不得实施刚刚的分段迁移提案，不停止、迁移或重启两条在途GRPO。四空闲节点已填充约99.7%，继续；两训练结束后接填充。每节点从实际占卡起点最低75%、目标80%，不重置窗口，不释放节点。只读逐节点利用率监控已启动code/b22_node_utilization_wait_v1.py，前台session34821（最新四前台：79826事件、20975公共、41606内容、34821利用率；keeper4077493）。只有阈值跨越／填充或心跳异常才输出，平时静默。资源决定在utilization_control/USER_CONTINUOUS_TRAINING_DECISION_V1.json，不把旧提案当授权。

19:13 UTC：SFT-NAT完整TRAIN官方评分完成，FINAL_SCORES_V1已独立验收全部三集合／五噪声／固定群体／会话bootstrap：TRAIN91.7095427228（+0.5894898299）、TUNE91.0085873784（+0.3228891083）、TEST86.7493497298（+0.4490400519）；TEST相对Base会话95%区间[0.1524815361,0.7574644416]，不代表训练seed稳定性。19:16正式HTML已更新至**report_v11／REPORT_SCAFFOLD_V11**，143个完整TUNE点和一条路线完整终评，仍PARTIAL（1/4）；v10仅准备未渲染，新v11修正离线账目引用。
成本账最新cost_ledger_v10／CURRENT_LEDGER_V10：所有native_real16工程门（含失败和验收任务）按用途列engineering，不能因读取LR1配置而误列LR_search；共377项共同已完成任务的GPU时间逐项不变，见acceptance/LEDGER_ENGINEERING_CLASSIFICATION_V10.json，正式成本资格和科学配置未变。课程成本helper最新**course_cost_summary_v4**（不可变ledger快照＋TEST raw＋每进程/每卡显存范围澄清）。最终报告仍需所有路线充分课程、终评和完整费用验收；旧账/旧报告保留。

19:29 UTC附近：SFT-NAT单路线最终成本已由b22_final_cost_independent_accept_v1独立通过（FINAL_COSTS_V1），已验收工程用途分类／每任务起止设备时／不可变ledger／全部课程与预算边界／实际训练FLOPs／完整TUNE神经调用数／终评原图显式计账。完整构建208.9301892978GPU-h、2157.3150203038PFLOPs；初始预算代表202.8378532889GPU-h。CPU仅实测body下界，DSW/跨路线共享工程单列，不任意分摊。后续每组全评分齐后：先刷新cost_ledger_v10、运行course_cost_summary_v4生成不可变snapshot，再用final_cost_independent_accept_v1 --group GROUP --summary SNAPSHOT；有失败formal须另审回放FLOPs，不能绕开assert。该通过不结束全批或释放节点。PLAN新增14节只是进展和费用范围澄清，无新科学配置。

19:33 UTC 监控持久化修复：旧前台79826事件tail／41606内容／34821利用率收到143，已核验两个只读计算进程确已不存在，原因未推断；科研keeper4077493与两条DLC训练一直正常，公共填充亦未中断。沿用已验收的任务私有runpy+单例锁模式，新增code/b22_readonly_keeper_v1.py，仅保护本批只读内容与利用率监控，分别PID1597268／1597274。START_ACCEPTANCE_V1证明LIVE新鲜、身份一致、无GPU工作、不自动重试科学任务、不改公共设施。
**当前前台只等两条：session14390=合并tail（admin EVENTS＋两个只读keeper日志），session20975=公共池snapshot监控。** 旧79826/41606/34821都已退出，不恢复旧入口；两个后台只读监控由私有keeper运行，不再依赖工具终端生命周期。CURRENT_ADMIN仍controller_v13 PID4077493。公共monitor20975未停止。后续tail若退出，只恢复tail并核对日志／LIVE，不因此重复启动已有监控。所有模型、科研任务和节点保留，用户“不打断训练”的决定不变。

19:37 UTC附近：公共snapshot只读wrapper升级至code/b22_public_wait_v5.py，新增私有内容监控和逐节点利用率监控PID/LIVE健康检查，避免其无输出退出后遗漏。仅停止核验归属的旧v4只读进程，未动任何科学计算、节点、公共服务和规则。**当前前台：session14390合并事件tail＋session92308公共snapshot_v5**；旧20975已主动停止，不再恢复。后台：科研keeper4077493、内容keeper1597268、利用率keeper1597274。public_wait_v5/LIVE中三者ACTIVE、B16 SCIENTIFICALLY_COMPLETE已核验。后续只读wrapper若退出，原脚本前台恢复即可；若tail退出，仅恢复tail。

19:42 UTC附近：逐节点监控曾在node03填充正常STARTING期间误报；现场19:39已恢复RUNNING，没有填充故障。原因是只读watch_v1计时未在RUNNING时清零，现watch_v2按连续无GPU且填充非RUNNING满180s才告警。只切换利用率只读keeper为code/b22_readonly_keeper_v2.py utilization，PID1634607（旧1597274已按身份停止）；状态路径仍utilization_control/watch_v1/LIVE.json，日志仍readonly_services_v1/utilization/EVENTS.log，故公共v5和前台tail无需改。新LIVE六节点无alerts、版本v2已核验；原告警与修正证明保留FILL_START_GRACE_FALSE_ALERT_RESOLVED_V1。科研、公共填充、节点和原两条长训完全未动。当前前台仍14390＋92308；后台科研4077493、内容1597268、利用率1634607。

20:18 UTC：SFT-BAL完整TRAIN CPU评分完成，FINAL_SCORES_V1三集合验收PASS：TRAIN92.7690137839（+1.6489608910）、TUNE91.7485561211（+1.0628578510）、TEST87.6438821887（+1.3435725109）。TEST会话配对95%区间[1.005667770415097, 1.6496454849073867]，仅场景抽样、不是训练seed稳定性。FINAL_COSTS_V1亦PASS，充分构建215.6196153156GPU-h、2180.2224232463PFLOPs，预算点201.0287076933GPU-h；本批已记录含搜索／工程／终评GPU-h=236.88378353777776。当前costsnapshot=costs/course_snapshots/20261115T201755_496970Z/B22-SFT-BAL.json，144点TUNE图=analysis/figure_snapshots/20261115T201813_101819Z。

正式HTML已由**report_v12**生成、通过分数／费用数字和导航QA，资源REPORT_SCAFFOLD_V12，SHA a8ccdd1b6375b2e26dc7e5ff253ac2063a8a055985d10e07856d81f2bbb037e4。新增report_cost_fragment_v1完整成本表／训练参数、显存、曝光、更新、吞吐／选中权重前缀说明，与outcomes_fragment_v1共同渲染。当前2/4路线分数和费用均关闭，**整批仍PARTIAL**，不能结束或释放节点；两条GRPO连续训练／完整TUNE继续，不按这些新TEST改课。旧页全部provenance保留。

20:26 UTC：新增CPU-only正式RL按轮次信号汇总helper b22_formal_signal_curve_v1.py，分别读正常原子checkpoint截止的16rank训练日志，不读TUNE/TEST、不更新参数。首个完整epoch各85813有效组、11padding：NAT奖励SD均值0.1925164、零方差5.13675%、非零策略logprob反传94.86325%；BAL分别0.2327082／4.90718%／95.09282%。这是训练曝光下的上游信号，不当作净参数梯度或驾驶改善，BC返回loss也不作未验证重缩放。正式trace仍增长，证据保存已消费字节前缀SHA；32源文件prefix hash和行数已独立核查PASS（FORMAL_RL_SIGNAL_PREFIX_HASHES_V1）。
各完整课程结束可再次运行此helper产生新不可变formal_snapshots；若出现恢复重放导致同rank/update重叠，必须显式审训练链，不能直接重复加总。正式报告当前**report_v13／REPORT_SCAFFOLD_V13**，增加正式前缀信号表及按轮次折叠；其他分数／费用与v12相同，仍2/4完成。当前前台14390＋92308，后台科研4077493、内容1597268、利用率1634607，用户要求两GRPO不打断，不执行轮换提案。

2026-11-15T22:39:18 UTC 源码复核：暂停的仅JS监控等待cell（不是训练/监控进程），CPU-only核对实际导入的native forward_grpo参考链。action_input只读取his_traj/status_feature，不读取action；BatchFeature中的零action只是未使用占位，不是向零轨迹做BC。参考由固定原IL old_policy.sample_chain生成teacher_chains，以当前策略clamped logprob的负均值作为未加权bc_loss，total再乘0.1。因此原IL起点参考梯度可非零，并非实现错误；也不是与同一预测做均值KL而应为零。证明NATIVE_GRPO_REFERENCE_DATAFLOW_V1带实际模块路径/源码SHA/函数行数；不涉及GPU、未更新任何科学代码/权重/任务。正式GRPO和公共填充继续，前台接续仍14390＋92308。


## 用户指令：两组RL长训搁置（2026-11-16T11:35:53.496421+00:00）

- NAT保存8576更新，BAL保存8384更新，完整16卡恢复资产见 `resources/USER_RL_PAUSE_DELIVERY_V1.json` 与 `paused_RL_v1/`。原任务按授权停止，不能将其记为数值失败或充分训练完成。
- 不再自动接续RL长训；四组原预算评价、新S0阈值重选结果保持不变。第22批第二阶段已完成验收；第三阶段计划不变，继续优化SFT的真实16卡验收与正式课程。节点和worker保留，空档由公共填充服务接续。


## 用户指令：SFT立即搁置（2026-11-16T12:20:35.981399+00:00）

- 第三阶段自动提交器已停止；唯一在途的实际16卡SFT恢复短测进程组已核验身份后终止。当前没有在途或未领取的本批优化SFT任务。
- 第三阶段正式优化SFT长训尚未启动，不能标记为训练完成。工程短训已完成部分的检查点与配置、代码、日志均保留，停止验收见 `stage3_optimized_sft_v1/resources/SFT_STOP_ACK_V1.json`。未提交的正式步骤保持计划，不自动接续，等待用户恢复。
- 两条原RL长训继续搁置；第二阶段已完成并验收的成绩与成本保留。节点、worker、公共填充和利用率监控不释放、不停止。


## 最新资源安排：2026年11月17日两小时后释放两节点

用户已确认以云端名称编号为准：
- 2026年11月17日北京时间08:45:35（UTC 00:45:35）之后释放 node4＝dlc1h9na4r4joe5k、node5＝dlc15m4c2309jj0m。
- 保留 node3＝dlc1ehrcazodele4、node6＝dlc1840oi3immu3h，不对这两个实例执行 drain／StopJob／retire。
- 原先 node1、node2 已由云端查询确认 Stopped；不恢复。
- 训练继续按用户指令搁置。本次计时释放覆盖此前泛化的全节点保留约定；不启动新的训练。
- 释放记录：resources/node_release_20261117_v1/，含明确授权、只读预检、定时程序与终态回执。仅两个指定节点在截止时间后停止新领取，核对无在途任务后停止实例，再退休其登记；保留共享资产和公共设施。


## 两节点释放已完成（北京时间2026年11月17日08:46）

- node4（dlc1h9na4r4joe5k）、node5（dlc15m4c2309jj0m）在预约时点之后完成无在途任务检查，云端均为Stopped，公共池登记均已RETIRED。
- node3（dlc1ehrcazodele4）、node6（dlc1840oi3immu3h）保持Running，绑定未改，填充继续运行，不释放。
- SFT与RL继续搁置，已有资产及公共设施保留。独立复核见 resources/node_release_20261117_v1/INDEPENDENT_ACCEPTANCE.json。
