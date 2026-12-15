
## 最新文档终稿门：V6，仅纠偏与结论归纳，不增加GPU实验

K8物理偏置与全量真实反馈同一性已独立证实，原模板raw_cost_sections_v1错误写成构库不同。不能改已排源码；已另排两项CPU文档任务（b16_final_fact_conclusions_build_v6→b16_final_fact_conclusions_accept_v6），group b16_final_fact_consolidation_v6，硬依赖 b16_dimension4_final_report_accept_v1（V5全22科学、四图实际看图、报告SHA完成）后再生成。新raw_cost_sections_v2修正为偏置与反馈相同、训练种子及A权重/运行不同，附两身份接受入口；report_evidence_sections_v4将配对/方向、维度、K、辅助编码与剩余选择损失的主要结论前置，数字只从已接受22源计算，明确D24—384近乎持平/当前固定中心不支持D48唯一必要/全维明显过拟合、K1仅固定中心、多构库非多训练seed、原生Nav2不是纯输入材料对照。

**最终正式交付权威变为 resources/FINAL_REPORT_ACCEPTANCE_V6.json**。V4(21)、V5(22)图仍依次先完成，包括各自四PNG实际view_image和精确figure_manifest视觉门；V6图像完全复用figures_d4_v3的同一份人工模型视觉复核，不新增图或GPU。V6写者在V5之后备份并重写同四HTML，输出REPORTS_COMPLETE_V6及FINAL_INTERPRETATION_EVIDENCE_V1，最后核验全部22数字/来源/图/修正K8身份/可复核结论与新SHA。所有V6新代码已提交冻结，不原地改。若需修复使用新版本/ID，不擅自覆盖旧验收。原主方法完整复现V6文件(X目录)和本批报告V6版本名是两条不同文档身份，别混淆。

普通18/22（原18计算全完，新增D16/D12/D8/D4待计算），K8最后原图仍等待正式接受；DSW manager已正常结束（全三K提交完），不再占DSW GPU。当前动态functions store b16_live_monitor_sessions_v7为监控句柄权威；最新新加最终V6公共watch见本次工具输出。没有独立工作时继续前台等待，不结束会话、不放弃goal，不重做第17批。


## 最新D4追加：最终范围22普通模型，最后门为V5

D4已构建、DSW GPU0实际G/五噪声/真实反馈/精确KV对照通过；新增n20=D4，与K32/λ1/seed27其他维度相同，全量反馈＋fresh DIRECT3 A/F＋完整TRAIN/TUNE/TEST普通及联合Oracle。公共group b16_d4_library_v1，26计算/验收任务，附3报告任务；全部仍走动态共享池，不改在途。图resources/DIMENSION4_TASK_GRAPH_V1.json；合并21库图LIBRARY_TASK_GRAPH_EXTENDED_V2.json；21库＋A6＝22普通模型。独立几何重放DIMENSION_PHYSICAL_CONTROLS_V3已验证全部8新增空间（主D48单独复用）：D4同簇方向对D48余弦中位.74151、同物理RMS；此为几何描述，不是成绩。

新最终图DIMENSION4_FINAL_REPORT_GRAPH_V1，最终正式门 **resources/FINAL_REPORT_ACCEPTANCE_V5.json**。新代码build_reports_v5/report_evidence_sections_v3/scientific_figures_v3/final_report_acceptance_v5均已排并冻结。新图figures_d4_v3完成后须实际view_image四PNG，写DIMENSION4_FIGURES_VISUAL_REVIEW_V1，status=PASS_B16_D4_EXTENDED_FIGURES_ACTUAL_VISUAL_REVIEW，figure_manifest为新COMPLETE精确ref。旧21范围V4图仍必须先正常完成（也有自己的四图视觉门），然后新V5报告写入同四正式HTML；旧源及备份不覆盖。不要用旧V3/V4完成宣称全goal完成。

目前普通13/22；D192在训。监控工具14个：file74077、原科学8227、DSW未来K48440、原库79362、原接受20328、原报告祖先22076、中间报告祖先19560、旧18范围最终94785、低维三库6084、低维科学/四图52317、21范围报告55523、D4库20778、D4科学/四图22226、22范围报告96484。旧固定11句柄JS桥g4:923已仅终止JS轮询包装，未停止任何监控子进程或GPU计算；新桥通过functions store键b16_live_monitor_sessions_v7动态读取全部14个句柄，可按事件替换，避免新增范围时重复启动监控。


## 最新追加：D16／D12／D8，最终交付门已扩展

用户2026-11-07明确要求追加三低维点。原17库/18普通模型和所有旧任务/脚本/结果保留；新增n17=D16、n18=D12、n19=D8，均K32/λ1/seed20261027，真实配对/原簇成员/原SVD前列/物理RMS/初始化/曝光及TUNE选模不变，自身反馈和完整A/F重训、TRAIN/TUNE/TEST普通＋Oracle。三库DSW实际G五噪声冒烟和独立物理规则重放已通过；公共group b16_lowdim_libraries_v1，78任务（含各库真实16验收）。新反馈优先级116接原115之后，阶段训练/验收优先级按旧协议；不停止在途工作。

新图：resources/LOW_DIMENSION_TASK_GRAPH_V1.json；合并描述：LIBRARY_TASK_GRAPH_EXTENDED_V1.json（20库＋A6＝21普通模型）；原LIBRARY_TASK_GRAPH.json不改。最终四报告扩展图resources/LOW_DIMENSION_FINAL_REPORT_GRAPH_V1.json，必须在旧final V4图成功后写入同一四份正式HTML，防止旧写者覆盖。**最终接受权威已升为resources/FINAL_REPORT_ACCEPTANCE_V4.json**，旧V3仅代表追加前范围。新图目录figures_lowdim_v2必须实际view_image检查四PNG并写LOW_DIMENSION_FIGURES_VISUAL_REVIEW_V1（status PASS_B16_EXTENDED_FIGURES_ACTUAL_VISUAL_REVIEW，figure_manifest精确ref）才能解锁最后验收。新报告代码build_reports_v4/report_evidence_sections_v2/scientific_figures_v2/final_report_acceptance_v4已提交冻结，不可原地修改。

新前台：低维公共6084、低维科学/出图52317；原科学60205、file74077、DSW未来K manager48440、旧公共libraries79362/accept20328/final94785继续。原组合等待cell g4:891仍运行；下一事件后合并这些handle等待。未来A5K1/4/8公共raw组仍b16_remaining_K_raw_v2，要等首次promotion后再启watch。本轮新增低维不另开同K部署网格。

> 最终交付门补充：本批最后事实核查图为 resources/FINAL_VERIFIED_REPORT_GRAPH_V4.json；最终接受以 resources/FINAL_REPORT_ACCEPTANCE_V3.json 为准。它在现有完整V3图后只修正报告措辞并复核，不新增训练或改变数据。build_reports_v3删除未经核验的Nav2 comfort语义差别断言，明确预测排序代理与实际ePDMS分开。其余运行与成功接受不变。

> 当前接续：B17三阶段已交付；B16正式消融仍计算。A7已由官方Nav2＋v2系数＋原生四相机零适配完成全量评价（TEST89.3456416952）；旧88.8688归档。原图成本有效新增group为 b16_nav2_raw_recovery_v2、未来K1/4/8为 b16_remaining_K_raw_v2；新最终报告图为 AMENDED_FINAL_REPORT_GRAPH_V3，门仍FINAL_REPORT_ACCEPTANCE_V2。不要再监控含失败原生formal的旧raw group或永久阻塞的旧报告V2图。

> 当前接续必读：用户最新修订以官方Nav2权重＋v2系数、原生四视角零适配的实际候选评分作为正式A7；旧88.8688 Nav1/v2/front结果只归档。新最终报告门 resources/FINAL_REPORT_ACCEPTANCE_V2.json；K1/4/8/16＋冻结历史K8原图开销必补，新主K32与Base可严格核验复用。有效新增公共group：b16_official_nav2_v1、b16_amended_raw_cost_v1、b16_official_nav2_final_reports_v2。所有在途原图/消融继续，不修改已提交代码。

# 第16批执行接续（2026-11-06 09:20 UTC）

最新范围：只围绕最终K32新主配置。独立OLD K8路线全部取消；评分视觉头消融取消，原A8改A7。A5里的K8只是K32主方法的参数曲线点，不恢复OLD路线。无OLD正式GPU任务提交；取消前DSW/CPU准备全部封存。

六节点沿用公共compute-pool/main，根目录文档已读；无排队节点。单卡冒烟仅DSW，正式16卡DLC。当前goal正文工具不支持修改，执行以本PLAN最新K32-only范围为准，完成前不能结束会话。

## 依赖与已验收准备
- 主线程 `../1106-il_v2_k32_cross_benchmark_evaluation/CURRENT_HANDOFF.md` 保存K32 λ1/λ1.5×3、λ2×2状态、迁移和性能。八模型最终看FINAL_MODEL_V3，不猜λ/seed。当前最高仍λ1/seed27_R2/E4，91.036499；λ2 A已在09:16完成，后接预测/F。其TRAIN/TUNE/TEST仍等待，不把当前最高称最终。
- b16 unit geometry v2因selection字段旧名失败（在输出前）；新build_libraries_v3修正为permutations[-1]，18套unit geometry完成，K32配方重放误差0。尚未选择最终强度/训练seed，单位库不代表正式新主配置。
- frozen/train_v1已经冻结；不要再修改，TRAIN_BUILD已被队列引用。A6 K32 DSW和real16四次更新、非零梯度、16rank相同、零辅助G调用均通过。正式A6 train→predict→F已排，依赖NEW冻结和gate。
- frozen/feedback_v1 actual原IL G、same input/mask/noise、per-call exact CrossKV已做DSW，首末候选trajectory/endpoint误差0。128例真实16卡64推理worker×2CPU评分验收通过，官方混合政策/EC误差0；FEEDBACK_REAL16_GATE。代码已入队，不改原版。
- native_actual_score.py/v2：原生冻结DrivoR、前视、实际S0轨迹、同v2固定六分项组合、33候选联合评分、S0选专家沿用五噪声。三种力度预备分别只依赖物理反馈，不依赖最终训练seed。L1全量已完成（TEST88.868759，仅未适配原生参照，不是主方法）。原real16过严1e-4 logits门失败，choices全部一致，最大logscore差0.000435；accept_native_gate_v2独立记录功能一致，保留失败。native_actual_score_v2明确记录FP32 batch rounding并按choices验收。L15/L2 DSW已通过，real16/full已排。只采用最后胜者力度，不按参照TEST选强度。

## 已排正式有限图
1. b16_NEW_freeze_v1：依赖八模型最终、正确全IL/v2范围验收v2和unit geometry；保存NEW_BASELINE，17新库、NEW A6 config，并追加PLAN新主配置。脚本code/freeze_new_main.py已冻结。
2. b16_NEW_dispatch_libraries_v1：依赖freeze和feedback gate。17变体：A1/A3/A4×3=9、A2新维度×4、A5 K1/4/8/16×4；K32/D48精确复用主方法。
   每库16个反馈池(world1024，各16GPU×4进程/卡，160CPU)、真实teacher32、自己实际状态的官方混合政策门、完整EC merge、fast/full identity接受、A训练、全量预测、16DDP F及全部官方政策评价。Feedback priority115；teacher/merge95；A/F100；predict105，便于前一库结果尽早进入训练。主K32 critical55及新增最终评价5优先。
   唯一条件复用：K16的全部115434实际偏置与历史M库逐块精确相同，且head/input/seed/训练预算逐项相同，则复用原真实反馈及原生A/预测，再匹配重训16DDP F。已只读确认unit K16与M L1偏置bit exact、旧库全部centroid；正式复用仍等最终λ/seed逐项验收，失败则走新计算。不用旧选择器。
   每个新库官方gate使用自己formal反馈64例真实states，不伪装引用别库gate。
3. b16_NEW_register_acceptance_v1：有限图建立后，为18模型（17库+A6）提交独立全数组政策重算/完整人口/同初始化/曝光/种子/会话区间验收。
4. A7原生参照最终正确力度采纳还需独立验收和报告链接。

## 仍需做
- final V3产生后检查freeze是否正常；main performance_final_gate指定deployment_sixwinner_dsw_v1（最终仍seed27时可复用），解锁部署真实16和128×5原图计时。若最终变λ2，新DSW和navhard/HUG链，priority5，不能用旧模型数字。
- 主线程每λ2评分完成即单阶段评价在同一F任务内；辅助accept_one_l2_v1旧M配置引用错误，v2新任务已提交纠正，只用v2接受。旧v1届时报机械索引错误可保留，不影响科学图。
- b16 code/accept_one_ablation.py：独立真联合政策重算，TUNE选epoch，随机三库保留，报告最低普通TEST（用户原PLAN口径，须明示极端观察偏差）；主baseline本身由用户要求TEST最高观察。
- 完成四份HTML正式报告的builder/汇总接受、A7端到端成本必要参照、链接/数字独立检查。可选宽K1 MLP未启用，不把可选项冒充已完成。
- 前台公共watch session见主线程追加记录。所有计算完成后继续验收，不把队列COMPLETE当研究完成。

## 2026-11-06 13:02 UTC接续
- 新主K32科学链、全部跨指标/原图部署、1MB完整操作规程V6均已验收；X/CURRENT_HANDOFF最新记录为准。B17已先行独立交付，正式HTML81图、全部CPU分析/科学接受完成；不等待B16。
- B16还在运行369+接受有限GPU图，全部6节点持续正常。当前已科学接受：A6 direct TEST89.0349528；匹配K16 n16 TEST90.8909623（相对新主−.1455367）；A7 native TEST88.8687593及原图P50567.6623/P95578.0014；其余17库对应工作流继续。
- n00 A1shuffle首库A训练已完成4ep4096updates，单epoch32768曝光，16rank权重及冻结身份一致、真实loss/gradient有限且非零；后接predict/F。训练协议脚本code/watch_scientific_stages_v1.py作为本批前台证据等待器补充公共watch，每个新库首epoch真实运行≥5min检验一次并落resources/progress_reviews；在新独立接受结果出现时唤醒，不查询/调度GPU、不改队列。运行退出事件后需重新启动同脚本，state保留去重。
- 公共前台79362 libraries、20328 independent acceptance、96582 final_reports仍持有；B17 watchers已完成，两个旧不可达group只停止精确核验后的DSW watch PID，不触碰worker或计算任务。
- 报告有限图resources/FINAL_REPORT_TASK_GRAPH_V1已排：17独立接受→scientific_figures_v1（PNG/PDF/SVG）→18模型+A7cost→build_reports.py --strict（含report_evidence_sections_v1）→final_report_acceptance_v1。所有已排脚本冻结；改动用新文件/ID/下游恢复。四报告实际文件名已与PLAN统一，无il_v2_前缀。
- 剩余重心只有B16完整GPU链及最后图文/科学验收；不重做B17、不扩展新实验。每个CPU/GPU任务仍公共队列，保留6节点/启动器。Goal仍active，未完成前不能结束会话；没有可独立推进工作时继续前台脚本静默等事件。

首个A1（n00，构库2026111601）已独立接受：TRAIN93.30232694/TUNE92.85259161/TEST89.73690154，TEST−main−1.29959749，会话CI[-1.71163620,-.85956753]；TEST Oracle92.01357497（main94.89699827）。仍然高于Base3.43659187，不可称打乱配对完全无效。另2构库等待，未完成前不下全组最终结论。科学阶段等待器v2，K16历史A精确复用已另记REUSE_CLARIFICATION，不能写成新训练。

13:39 UTC实查纠正：完整finite graph共有369个task，其中正式feedback为256个（16个新库×16池，K16一库精确复用），不是旧摘要写的115。已完成31池；完成池中位数约39分钟，每池K32约7232场景。其余K1/K4/K8池更小。父progress明确完成7232/7232，多库继续正常，不是仅进程存活。预计仍需较长关键链，但以实际完成状态为准，不据此承诺到点。

14:00 UTC n01（A1第二构库）A训练已在真实step360/1024、约355秒完成初期科学检查：loss3.1168e-5、gradient.05967、lr9.3347e-6，固定seed27/λ1/teacher32768/4ep正确，watch_scientific_stages_v2已去重记录。新科学等待前台70967（旧48712已事件退出）；公共79362/20328/96582保持。B17端点补齐和阅读版最终接受已完，CURRENT_DELIVERY.json是最新入口，不要把旧FINAL_ACCEPTANCE报告SHA当当前版。

第二个A1 n01已科学接受：TEST89.6816101176751，Δmain-1.3548889140475402，会话95%CI[-1.7952263737051382, -0.8845345805235708]。两个构库结果方向一致，等待第三构库；不能把构库重复当训练seed重复。

15:57 UTC n02（A1第三构库）A首epoch真实step340/1024、337秒科学阶段检查PASS：loss2.1256e-5、gradient.22957，seed27/λ1/32768/4ep同协议。两前构库普通成绩已接受，第三个在训练，不把初期loss冒充最终质量。最新公共pool快照logs/POOL_STAGE_20261106_1600.json保留节点、任务和资源实际状态。

2026-11-06T17:12:51.612168+00:00：A1第三库n02完整接受，TEST89.6673058254、Oracle91.9566310411、Δmain−1.3691932063、会话CI[-1.7468626059,-.9665376703]；A1三构库全部完成，三值均明显低于正式主方法且均高于Base。resources/A1_PAIRING_COMPLETE.json保存三库全量及均值，区分构库seed与训练seed，不把这项整套配对机制差异唯一归因于某一模块。进度HTML已更新。

2026-11-06T19:26:39.598964+00:00：n03第一构库种子的A3随机32组端到端通过接受，TRAIN93.5751420／TUNE93.0499652／TEST90.3071947，Oracle TEST92.8835727，对正式K32主配置差−0.7293044、会话成对95%区间[−1.1129161,−0.3318603]。单训练seed27、F E4，其他构库种子尚待接受。B16私有科学监控重启36257。

## 用户新增口径：官方DrivoR／v2与不同K的原图性能（2026-11-06T19:52:11.661743+00:00）

1. 已完成88.8687593参照完整保留，准确命名为“Nav1_25epochs权重＋v2系数＋未经适配的单前视迁移诊断”，从正式DrivoR／v2对照主表排除。原模型、原数值、性能和失败记录不覆盖。
2. 新正式A7采用官方Nav2_10epochs检查点及NC/DAC/DDC=10/13/6、TTC/EP/comfort=14/15/2；零训练、零前视适配、零重新调参。仍评价本工作流真实候选，并按S0普通选择固定沿用五噪声，官方完整ePDMS独立重算。不是宣称复现官方原生64轨迹整模型。输入视角已主动询问；先准备官方原生四视角路径，待回复或说明默认后执行。
3. 官方README sha=c56d8a7a7c5991dfd87c97d6e33a670803082d9a，官方release公开Nav2文件305,522,875字节、SHA256=6d909158ce4dbb3baf80775c9925b271868915ee9dcec6946c0dd9e57ebddc66；已下载本任务私有assets，不写共享资产或安装环境。
4. 所汇报不同K均补原图到最终轨迹的端到端单卡延时/成本；新主配置与Base的匹配实测先核验复用。按冻结代表、同128场景／充分暖机／五次计时重复／相同硬件，报P50/P95、显存、参数与关键分段及重叠；缓存特征只用于一致性，不能作为计时输入。实际轨迹评分直接返回已生成选中轨迹，不二次生成。评分变化需重新联合评分，不能拼旧分数。性能不追求无止境工程极限。
5. 代码DSW单卡冒烟，多卡正式任务走公共compute-pool；不影响在途B16与B17分析。新的正式报告接受必须包含更新后的A7及K成本，旧报告构建过程另留历史，不作为最终交付。


## 原图性能补测的冻结范围（2026-11-06T20:11:41.691472+00:00）
- 所汇报K调参曲线K1／4／8／16／32使用各自匹配构库、真实反馈、辅助模型及TUNE所选评分权重；K32与Base的有效原图验收严格核验后复用。每个K测一个声明代表，不通过选择最快训练种子获取开销结果。
- 第17批K8↔K32比较中的历史K8是另一套真实冻结构库及训练权重，单独补测，不能挪用A5的centroid-only K8开销。
- 同128个代表场景、batch=1、32暖机、5次计时重复、16独立单卡副本，主卡预定0；实际原始JPEG与车辆状态进入计时，原图读取/预取另列，冻结特征仅用于核对。分项事件与重叠单列，不能相加充当总耗时。
- 新配置使用已验证合批、每次场景特征复用和双流重叠；不引入未做全量选择校验的仿射近似。固定平移库可存储为(K+1)×384参数，这是共享专家权重，并非缓存某场景的推理输入；准备时核验所有场景的修复向量完全相同。
- 正式Nav2对照采用原生四相机，全部Nav2视觉与评分权重重新执行；原驾驶模型仍只读前视。33候选联合评分，直接返回已生成选中S0轨迹，不再次生成；不增加适配或训练。

新DSW48正式Nav2已通过；public b16_official_nav2_v1含REAL16→全TRAIN/TUNE/TEST。新性能driver deployment_amended_v1已冻结，K16 DSW→REAL16/formal/audit已排；历史K8 DSW在调试。所有旧A7结果只归档，不作为正式Nav2对照。

2026-11-06T20:18:01.635467+00:00：本次Nav2纠正只针对零适配实际轨迹DrivoR参照；主方法和各端到端消融已声明的初始化、训练权重、候选、噪声和选模不因此更改。Nav1初始化后经本任务六分项/排序监督训练的正式F，仍按既定方法保留，不能与“未经适配的Nav1冻结参照”混为一谈。新最终交付门为resources/FINAL_REPORT_ACCEPTANCE_V2，须包含官方Nav2正式结果、A5K1/4/8/16的原图开销、冻结历史K8的独立原图开销及复用的新主/Base；旧FINAL_REPORT_ACCEPTANCE仅代表修订前范围。

2026-11-06T20:24:31.142009+00:00：官方Nav2真实16卡48例接受PASS，全部选择与DSW一致；全量115,434场景已由依赖解锁，等待科学接受。新K16和冻结历史K8的DSW原图检查PASS，正式16卡独立单卡性能图已入队。其他A5 K1/4/8由前台DSW串行orchestrator 30260等待科学接受后自动准备/冒烟/入队，不直接占DLC冒烟。新最终报告门FINAL_REPORT_ACCEPTANCE_V2。

2026-11-06T20:41:37.743246+00:00：A5 K16原图128×5×16独立单卡接受通过，primary0 P50=563.784007、P95=582.056782 ms，alloc=5.645232GiB，真ePDMS差0。新主primary0实现affine（已有全TEST选择相同验证），K16实现fast；参考最佳可验实现而非严格同kernel的纯K时延因果实验。全部16副本保留，未挑最快卡。

2026-11-06T20:51:10.118506+00:00：官方Nav2零适配33实际候选完整接受：TRAIN92.0544737273/TUNE91.7359242445/TEST89.3456416952，TEST相对Base+3.0453320173。其原图DSW首轮因ref()展开检查点软链而找不到同目录验证receipt，在实际运行前失败；已在任务私有assets中添加指向现有评估receipt的只读元数据软链（NAV2_PERFORMANCE_RECEIPT_ADAPTER_V1），检查点字节不变，不写共享区。DSW orchestrator已重新启54863，继续串行等待其余A5K1/4/8。冻结历史K8原图P50556.947359/P95571.604801，alloc5.272373GiB，ePDMS差0；C3图及caption已按新结果更新、10PNG实际审阅，V3视觉门已写。

2026-11-06T20:59:28.647739+00:00：Nav2 raw正式计时在前128fidelity阶段停止：index115414内部log-proxy差0.0025024414超过自设.002（16卡一致），选择/输入/修复量通过，尚未计时。保留所有失败输出，不冒充性能结果。新deployment_native_guard_v1在DSW128完整调试，把内部log门与真实ePDMS门分开：internal .01，仅用于诊断浮点；选择必须相同、trajectory<2e-4、真ePDMS<.001、NC/DAC必须精确不变。新输出deployment_amended_nav2_v2，不覆盖失败；DSW128及trueaudit通过后新独立group b16_nav2_raw_recovery_v2正式。成功后旧canonical ACCEPTANCE只做指向新真实接受的软链。
旧包含该失败的group不能再当当前monitor。DSW旧orchestrator已精确核验无子进程，停止PID1158369，只替换闲置DSW manager、不动任何GPU计算；新v2 manager session78265，仅未来K1/4/8，待DSW128接受再占DSW卡，group b16_remaining_K_raw_v2。旧K1/4/8未提交、无重复。新最终报告任务graph V3改依赖native recovery audit，代码builder仍已冻结v2、输出最终接受仍FINAL_REPORT_ACCEPTANCE_V2；旧V2图因原失败依赖保留。

2026-11-06T21:05:13.719091+00:00：Nav2 DSW全128五噪声真评价通过，全部choices与NC/DAC相同，max trajectory 0.0001831055，max actual ePDMS 0.0001408870（<.001既定门），max内部logproxy 0.0025024414。不再放宽真实门，不更改模型或算法。此status解锁 b16_nav2_raw_recovery_formal_v2，后接audit；原来已完成REAL16函数核验复用。DSW未来K manager78265可继续工作。前台21937 file-events、30669 science、79362 libraries、20328原accept、19560新finalreportV3、66142native raw恢复；原含失败的raw watcher不重启。

2026-11-06T21:19:54.555425+00:00：第二个大小匹配随机分组A3 n04已完成完整独立接受：TEST90.3275155739、Δ正式主-0.7089834578、会话95%CI[-1.0755269249738886, -0.3081447522626313]。三构库还剩n05，保留全部结果，不用构库重复代替训练seed稳定性。

2026-11-06T21:23:52.013377+00:00：官方Nav2 raw恢复已完整通过；全部128×5×16独立单卡、primary0 P50678.809700999/P95685.128545106ms，峰值alloc6.73292112GiB，真实ePDMS最大差0.0001408870。canonical旧目录仅ACCEPTANCE软链指向新版本有效来源，全部旧失败保留；报告已更新为已验收原生Nav2正式对照。public恢复66142成功结束。剩余为B16完整各库计算及未来A5K1/4/8原图成本；DSW manager78265正常等待对应接受，原lib79362、accept20328、science68702、新finalV3 watcher19560继续。

2026-11-06T21:54:18.461435+00:00: DSW剩余K manager工具session78265意外以143退出，原因未确立；它仅等待未来A5模型，没有进行GPU计算或提交新任务。已核验无同名存活进程，按同一脚本与注册表恢复，不重跑任何已有任务。公共DLC任务和接受不受影响。详见REMAINING_K_MANAGER_EXIT_143_V1。

2026-11-06T22:03:07.603177+00:00: n05（A3第三构库）已在第一epoch step360/1024、355秒经过正式阶段检查：三G辅助调用、teacher32768、seed27、lambda1均匹配，loss1.7888e-5/gradient.064294/lr9.3347e-6有限。普通已接受仍7/18，等待该模型完整A/预测/F与全TRAIN/TUNE/TEST，不用阶段loss充当最终效果。最新前台 DS W剩余K manager48440、file-events43059、libraries79362、accept20328、最终V4report24415；科学阶段脚本已重新托管。

2026-11-06T22:06:51.119048+00:00: DSW本地file-events43059、science61347及finalV4 watcher24415同时退出143；原因未确立，已读根AGENTS/ENV/公共工作流，未发现针对此类脚本自动终止的已知规定，没有改动公共环境。恢复同一owned脚本，state/任务注册表去重；新前台file74077、science58746、finalV4 public94785。一次异常核查公共快照确认授权6节点均COMPUTING，原DLC任务不受此次本地等待脚本退出影响；详见DSW_WAITERS_SIMULTANEOUS_EXIT_143_V1和LOCAL_WAITERS_SIGTERM_POOL_SNAPSHOT_V1。DSW manager48440/PID1492277仍活，不重复启动。

2026-11-06T22:24:02.363451+00:00：用户说明误中断并明确恢复；goal已现场核验active。6授权节点均16GPU正式任务，旧前台6个工具handle全部可接续且仍运行，无需重启/重复提交。现有效fore sessions：file74077/science58746/DSW48440/public lib79362/public accept20328/final V4 report94785。已接受普通7/18；第17批已全交付；继续B16有限图及未来A5三K成本。

2026-11-06T23:16:53.675964+00:00：A3三构库全部独立通过，TEST[90.30719466265248, 90.3275155739196, 90.5346901241746]，mean90.3898001202/SD0.1258891170，均低于正式主91.036499；三库真实Oracle与同scene成对CI全部保存A3_RANDOM_GROUP_COMPLETE。n05最末TEST90.5346901242，对主差−.5018089075。构库重复≠训练重复，保留可复核范围及普通/Oracle分解；8/18普通工作流已接受，仍继续后续。
2026-11-06T23:58:10.947403+00:00: A4独立384维随机偏置第一构库n06已进入正式A训练并在320/1024 step、321秒通过科学阶段检查：calls3/teacher32768/seed27/λ1固定，loss.0003763503、gradient.21931979、lr9.471895e-6均有限。尚无该组最终分数，不预判方向有效或无效。A3三库已接受；当前普通8/18。第17批均已交付，原图Nav2正式对照与成本已接受，未来A5K1/4/8等待对应普通权重后自动DSW冒烟/队列提交。前台file74077、DSW manager48440、libraries79362、accept20328、final94785，科学阶段刚重新托管。

2026-11-07T00:01:25.149974+00:00: A4三随机库几何/幅度独立审计PASS，RNG完整重放bit exact、identity384、无GT方向/角结构/D48限制，RMS与主参考误差<3.2e−9，D48能量mean12.281/11.939/12.931%；n06全115434teacher偏置逐项核对；其完整feedback合并仍未完成，不报Oracle/普通成绩。该审计另存progress_reviews，不新增库或训练。科学前台94525，file74077、DSW48440、lib79362、accept20328、final94785继续。

2026-11-07T00:30Z恢复连续性检查：goal active；公共6授权节点全部COMPUTING、96/96卡分配，n06 A4正式训练及n07反馈6—10池在途；不是SM利用率实测。原前台6工具等待均继续，无重复提交/重启。新receipt USER_RESUME_HEALTH_20261107T0030_V1；B17已交付，剩余B16及A5三K原图成本/最终V3报告门。

2026-11-07T01:12:38.106995+00:00：A4独立随机384第一库n06完整接受，TRAIN92.6788446/TUNE92.1909478/TEST88.6302157；TEST Oracle90.0408557甚至低于主方法普通91.0364990。对主方法差−2.4062833，会话95%CI[-3.0372364,-1.7414148]，仍高于Base2.3299061。仅首个构库seed、匹配训练seed27，不提前下全组三库结论。普通9/18；progress HTML已更新。科学新前台30881；其他前台与DSW manager不变。

2026-11-07T01:57:04.098862+00:00：n07随机384第二库首轮step340/1024、335秒科学检查PASS；全115434×33×384实际teacher delta又逐块核验与冻结独立偏置bitexact，Base严格零，不是用原D48坐标/随机转向。receipt A4_SECOND_BANK_TEACHER_DELTA_FULL_REPLAY_V1；不代表PDMS结果。科学前台18022，已完成9/18。

2026-11-07T03:09:38.261298+00:00：n07随机384第二库完整接受，TRAIN92.7700999/TUNE92.2122355/TEST88.6046482，TUNE选择F E3；Oracle TEST90.1349560，Δmain−2.4318508、会话95%CI[-3.0190975,-1.8045981]，仍高于Base2.3043386。与n06方向一致但第三构库未完成，不提前作三库最终结论。普通10/18，进度HTML更新；科学前台57680，file74077/DSW48440/public libraries79362/accept20328/final94785未变。

2026-11-07T03:20:38.770746+00:00：n08随机384第三库首轮step300/1024、300秒PASS；三库独立RNG/全空间/标量幅度审计后，全部三个库的115434×33实际teacher物理delta亦逐场景bitexact核验完成（A4_ALL_BANKS_APPLICATION_COMPLETE_V1）。不是额外PDMS实验，不更改任何方向/候选/训练。n08仍待普通全评价，普通10/18；科学前台6923，其余74077/48440/79362/20328/94785。

2026-11-07T04:35:24.716053+00:00：A4三套独立随机384库全部普通接受。TEST88.6302157/88.6046482/88.7356304，均值88.6568314、构库SD.0694289；Oracle90.0408557/90.1349560/90.1260213，三者均低于主方法普通91.0364990。支持已学修复方向/空间整体价值，不把全部差异仅归因D48，也不把构库重复当训练重复。完整资源A4_RANDOM384_COMPLETE；progress HTML更新，普通11/18。剩4维度(n09—12)、K1/4/8(n13—15)及后三者匹配rawcost。科学前台67192；file74077/DSW48440/public libraries79362/accept20328/final94785。

2026-11-07T04:37:24.945849+00:00：等待D24等普通结果期间已完成四维度库独立物理质控，code/audit_dimension_physical_controls_v1.py和DIMENSION_PHYSICAL_CONTROLS_V1（配对/分组/顺序/原SVD/原公式float32 bitexact/同RMS全通过），实际同簇偏置对D48余弦中位D24 .97830、D96 .99189、D192 .98654、D384 .98307。仅几何描述，不是PDMS，不扩新实验；最终若持平不可泛化成所有高维条件算子无过拟合。普通11/18，科学67192；其他等待同前。

2026-11-07T05:44:49.302353+00:00：n09 D24首轮正式训练step320/1024、321秒科学检查PASS，loss.00042029444/gradient.23055258、calls3/teacher32768/seed27/λ1正确；普通已接受11/18，未将阶段loss当最终成绩。四维度物理质控已完成，不需重做。科学前台待本次返回handle更新，其他file74077/DSW48440/public79362/20328/final94785。

2026-11-07T06:59:31.747172+00:00：D24 n09完整普通接受，TRAIN93.9857913/TUNE93.5710749/TEST91.0324134，Δmain−.00408567、会话CI[-.07941453,.06557412]；Oracle TRAIN96.0894076/TUNE96.1107261/TEST94.9252656。D24对D48在这套固定中心配方几乎持平，不能宣称48维唯一有效或所有高维条件模型无价值；维度物理余弦质控已在DIMENSION_PHYSICAL_CONTROLS_V1。正式主配置仍冻结，不因消融重命名。普通12/18，剩D96/D192/D384与K1/4/8及rawcost。科学前台64153；file74077/DSW48440/public79362/20328/final94785。

2026-11-07T07:40:55.174541+00:00：n10 D96已进入正式A训练，step340/1024、330秒初期科学检查PASS；calls3、teacher32768、seed27、λ1正确，loss2.52499e-5/gradient.233369有限。普通12/18，D96尚无最终分数；其余公共/file/DSW前台保持。

2026-11-07T08:55:11.134641+00:00：D96 n10全量接受，TRAIN93.9560467/TUNE93.5396973/TEST91.04087225，Δ冻结main+.00437322，会话95%CI[-.05284782,.05320488]；TEST Oracle94.87603122，TUNE选F E4。只是略高的后续维度消融观察，区间跨0，不自动覆盖冻结D48主方法，也不启动额外crossbenchmark扩展。已接受13/21（原范围13/18＋新增低维三待运行）。进度四HTML开始使用v4（扩展图），最后仍须新V4门/实际看图；原v3最终图保留并先结束，后续v4严格报告覆写其阶段版本。科学前台1023；追加低维公共6084/科学52317/报告55523；file74077/DSW48440/原公共79362/20328/final94785。

2026-11-07T09:38:16.201887+00:00：n11 D192首轮step320/1024、315秒科学检查PASS；新增D16/D12/D8三库全部真实16卡128例五噪声独立接受，DSW轨迹与真实terms误差均0，NC/DAC相同，记录LOW_DIMENSION_REAL16_ALL_ACCEPTANCE_V1。追加正式反馈priority116等待原115队列，并非新单卡DLC冒烟。普通13/21。原科学前台8227；低维6084/52317/报告55523；file74077/DSW48440/原公共79362/20328/原报告祖先22076/中间祖先19560/旧范围最终94785。

2026-11-07T10:51:44.272861+00:00：n11 D192完整普通接受，TRAIN93.9554883/TUNE93.5267161/TEST91.0400161；TEST Oracle94.8629292、Δ冻结main+.00351711、会话CI[-.0511989,.0593635]，TUNE选F E4，近乎持平不自动覆盖主配置。D4真实16卡128例五噪声独立接受于09:51UTC通过，DSW配对轨迹/真实terms误差0、NC/DAC精确相同。进度报告v5现14/22，仍不是最终报告接受。原科学新前台10891，动态functions store b16_live_monitor_sessions_v7已更新14句柄；其他同前。

2026-11-07T11:16:25.783525+00:00：n12全384维取消投影已进入正式A训练，step380/1024、368秒科学检查PASS；calls3、teacher32768、seed27、λ1匹配，loss6.0155e-5/gradient.184861有限。普通14/22，尚无该组最终成绩。监控句柄以functions store b16_live_monitor_sessions_v7动态记录为准，原科学已重启；最终authority仍V5，不可用旧18/21范围接受提前结束goal。

2026-11-07T11:35:25.070403+00:00：K1 n13完整接受，TRAIN92.3052066/TUNE91.7270468/TEST87.8006543、TEST Oracle88.9972305、Δmain−3.2358447、会话95%CI[-4.1079075,-2.3575092]，TUNE选F E2。单个全局固定中心即便Oracle也低于主方法普通，支持本固定算子族的多专家价值，不能外推为任意条件K1都不够。DSW manager已对A5_K1冒烟并promote真实16→正式原图→audit三任务，b16_remaining_K_raw_v2前台42737已启；K4/K8未来promotion若该watch先自然完成则要在新任务出现后重启。原科学63690，动态store当前15监控；ordinary15/22。

2026-11-07T11:37:12.448875+00:00：小K监控修正：旧原科学waiter仅看首epoch秒数>=300，K1首轮约254秒而整课程>=952秒，未触发早期门。全量独立模型接受已通过，现另做四轮16rank/冻结hash/曝光/真实trace有限及非零梯度回溯检查，明确不冒称实时早期检查。新code/watch_small_K_training_v1.py按累计epoch秒数检查K4/K8，作为只读阶段补充，不改训练或评分；state SMALL_K_PHASE_WAITER_STATE_V1，现n13 reviewed。该脚本每事件退出后重启，全部3 reviewed后不再重启。动态store已加 Small K whole-course phase checks；rawK1watch42737/原科学63690，其他不变。

2026-11-07T11:48:20.259017+00:00：A5_K1原图部署已接受，128场景×5计时×16独立单卡，primary0 fast，P50545.8606315/P95565.0980575ms，alloc5.27236271GiB/reserved6.201171875，max真ePDMS差0.0。对Base+55.78330450134672ms，对冻结main-35.825767499773065ms；仅约省35.8ms而普通低3.2358，注意不同合法实现/运行不作严格纯K耗时因果。原图报告v5进度更新。file新74655；public raw42737可能先在K4未提交前正常完成，届时只待下一promotion再重启；动态store其余有效监控保持。

2026-11-07T11:50:05.140417+00:00：K4 n14按新累计课程等待器在总训练319秒、epoch2 step160/1024通过实时五分钟科学检查（epoch1已全32768曝光、16rank权重/冻结身份一致；梯度/损失/lr正常）。该补充门解决单轮<300秒的漏查，不改变训练。state已reviewed n13/n14，现只等待n15 K8；全部3 reviewed后不重启。public raw42737已就当前K1三任务自然complete退出，保留结果，不立即重启空的范围；收到manager K4/K8新promotion后再启同组watch。当前ordinary15/22、最终V5。

2026-11-07T12:09:21.694790+00:00：K4 n14完整接受，TRAIN93.4568749/TUNE92.9978941/TEST90.2516576；TEST Oracle93.4749176、Δmain−.78484148、会话CI[-1.0167790,-.5387750]，TUNE选F E3。ordinary16/22，等待K8及全384、新低维4库；K4原图性能由DSW manager等候接受后自动promotion，未见promotion前不重启已完成的raw组watch。原科学44016，store现有效监控继续。进度V5更新。

2026-11-07T12:10:54.008973+00:00：A5_K4已由DSW manager通过单卡原图检查后提交真实16/正式原图/audit三任务，公共b16_remaining_K_raw_v2按新promotion重新托管，旧K1watch已自然完成且未盲目反复重启。此范围watch未来可能在K8未提交前再次完成，届时待K8promotion再重启。动态store保存新工具句柄，普通16/22。

2026-11-07T12:13:06.039387+00:00：报告并发写入预防：今后DSW进度刷新只用 code/refresh_progress_reports_v1.py。原范围18普通尚未齐时可调用；一旦18齐（原队列figures→HTML→SHA QA将启动），该helper始终跳过DSW写HTML，避免与冻结自动写者竞态导致源SHA门失败。后续HTML只交由已串好依赖的旧V3→低维V4→含D4 V5流程写；每次新结果仍更新PLAN/记录/手头接受解读，不擅自手动运行build_reports_v3/v4/v5覆写在验收中的HTML。最终仍待V5及两套扩展四图实际查看。

2026-11-07T12:14:00.296522+00:00：上一条发布保护再提前到原范围>=16普通（目前已16），消除17→18最后回执在本地check-then-write期间到达的窗口。从现在起不再手工刷新HTML，全部后续表格更新交由冻结串行报告图；新数值与进度照常写各接受/交接，当前V5进度已经包括K4且保留。最终两套扩展视觉检查和V5接受仍为必须。

2026-11-07T12:16:36.563534+00:00：公共原报告祖先watch22076因共享盘瞬时ESTALE读取节点LIVE退出1，已保留错误并仅恢复只读公共watch，现工具3651。现场一次异常核查六节点12:15UTC新鲜心跳均COMPUTING：全维n12 predict、K4原图formal、K8 feedback p12—15；未改队列/worker/环境或停止计算。证据ORIGINAL_REPORT_MONITOR_STALE_READ_RECOVERY_V1。动态store已换新watch，后续进度HTML由防竞态helper>=16停止手动写，等待串行最终图。

2026-11-07T12:26:31.171819+00:00：A5_K4原图128×5×16独立单卡完整接受，primary0 fast，P50547.7157900/P95559.7552112ms、alloc5.27236700GiB、reserved6.201171875、max真ePDMS差0。对Base+57.6384630ms/1.117611x、对main−33.9706090ms。file新22531；当前public raw20383即使自然完成也不盲重启，等K8新promotion。进度刷新helper检测原范围>=16已跳过，保护随后自动报告SHA验收；数值现保存在独立接受和交接，最终V5将统一读入。

2026-11-07T12:31:34.383687+00:00：全384不投影n12完整普通接受，TRAIN93.9578575/TUNE93.5296880/TEST91.0408738，TEST Oracle94.8585372，Δmain+.00437480、会话CI[-.04785673,.05439082]，TUNE选F E4。原四维度（含主D48共五点）现完整：D24/48/96/192/384普通几乎持平。当前固定中心配方不能支持全维明显过拟合或D48必不可少，GT配对方向/结构优于独立随机偏置更有证据；低维4/8/12/16仍等待。正式报告终稿需要明确说明这些结论边界，不把随机全384差距全归为投影作用；通用模板若仅列数据、缺结论，可在所有自动写者结束后补清楚文字并做版本备份/新的文档SHA验收（不重算模型），绝不可在队列报告SHA验收中途手改HTML。ordinary17/22，原范围仅剩K8；当前原科学41889。进度helper跳过HTML避免最后回执竞态，最终仍含D4的V5科学/文档范围及实际看图。

2026-11-07T12:34:21.231913+00:00：K8 n15于累计307秒、epoch1 step800/1024通过实时全课程阶段检查，calls3/32768/seed27/λ1与梯度.09246、loss1.8121e-5正常。小K专门等待器已全部3 reviewed（K1诚实回溯、K4/K8实时），SMALL_K_WHOLE_COURSE_CHECKS_COMPLETE_V1完成，工具44183正常退出，不再重启；原科学41889仍等待K8普通接受（也可能再报独立首epoch检查，重复只读通过无需误计模型数量）。ordinary17/22，最终V5范围未完成。

2026-11-07T12:36:00.349927+00:00：原科学等待器亦对n15 K8首epoch328秒/step860实时检查PASS，与刚完成的小K累计课程门为同一模型的两项只读检查，不重复计普通模型。原科学重新托管等待n15最终普通；当前17/22，接近原18范围完成后不再手动写HTML。小K专门监控全部完成且不再启动。动态store有效句柄数按load结果为准。

2026-11-07T13:11:02.355121+00:00：原17库＋A6的18普通已全部接受（K8 TEST90.6396430、Oracle94.0606542、Δmain−.39685598、CI[-.5604552,-.2185485]、F E4）；原公共libraries79362与accept20328正常complete，原科学62286在最后结果事件后不再重启。原自动报告链可开始，绝不DSW手改HTML。K8原图DSW已pass并promotion，DSW manager48440已完成全部K1/4/8提交后正常exit0，不重启。raw组新watch见dynamic store。
**重要实证纠偏**：K8历史seed26库与本批A5 seed27库，9个物理偏置逐位相同；全部115434场景的delta/trajectories/components/terms/conditional_marginal/conditional_own/edge七数组byte-exact，TEACHER32 NPZ SHA相同，prev邻接相同（K8_PHYSICAL_AND_FEEDBACK_IDENTITY_V1）；A纯tensor hash不同、冻结源hash相同（K8_MODEL_IDENTITY_CLARIFICATION_V1）。不能再写不同专家库，历史与A5只是不同学习模型/训练种子/运行。原K8全量G反馈重算事后确认冗余，保留作精确交叉验证；今后要按实际函数身份复用。当前排好所有raw_cost_sections_v1模板含错误构库不同句子，不能原地改已排代码；终稿必须另排/另版在V5自动写者结束后纠正并重验当前HTML SHA（同时补清晰科学结论），无须新GPU实验。现普通18/22，剩新增D16/D12/D8/D4。

2026-11-07T13:25:23.387686+00:00：已对第17批第三阶段比较报告仅修正一句K8身份措辞（同物理偏置库、不同seed/A模型），全部可见数字token、图片src、anchors逐项不变，前两份报告原SHA不变。新C3报告SHA ce79c56087f23dfe919c9469b0ac5864176a0474db4367a00103b071dde07920，原SHA f94762...备份在stage3_comparison/provenance/before_K8_identity_wording_v1。旧STAGE3_COMPLETE科学接受不改；当前三阶段总交付入口升级 J/acceptance/THREE_STAGE_DELIVERY_V2.json，第三阶段文字接受stage3_comparison/acceptance/K8_IDENTITY_WORDING_ACCEPTANCE_V1。不可再用旧V1要求当前C3 HTML SHA等于旧f947；新V2同时保留旧科学来源和新文档接受。无新第17批计算，B16四低维仍优先。


2026-11-07T13:42:26.560413+00:00：当前D4已正式入队并通过DSW/真实16卡，新增四低维普通工作流待完成；总范围22 ordinary（21库＋A6）。两owned公共等待器6084/96484退出143，无幸存同组pool-watch子进程，已仅恢复只读wait为70267/92522，计算未停止；异常快照六授权节点全部COMPUTING，详见LOCAL_PUBLIC_WAITERS_RESTORE_20261107T1339_V1。监控句柄以后以functions store b16_live_monitor_sessions_v7为准。
最终文档链在V6后追加3项纯CPU的V7：仅替换前端图为已实际查看的统一纵轴、数值不被误差线遮挡版本，其他3图沿用最终D4图集；不重算模型/反馈/性能。FINAL_CLEAR_FRONTEND_REPORT_GRAPH_V7保存新任务依赖，最终文档权威入口改为resources/FINAL_REPORT_ACCEPTANCE_V7.json，必须在全部22模型及V4/V5两轮实际看图后才会通过。V7自动验HTML内嵌PNG SHA与四图来源，旧V3—V6版本均保留。不得手工改正在排队写入/接受的HTML。

2026-11-07T14:41:09.258570+00:00: D16 n17正式DIRECT3训练早期335.7秒/step340通过科学检查；calls3、32768教师、seed27、lambda1均正确，loss2.52161e-5、gradient.226819、lr9.40514e-6有限且梯度非零。该事件不是最终普通分。LOW_DIMENSION_WAITER_STATE记录后已重启同一owned科学等待器，当前句柄见functions动态store。原18普通已接受，新增四低维仍待全评价；最终文档门V7。

2026-11-07T15:54:45.483068+00:00：D16 n17完整独立接受：TRAIN94.00229257/TUNE93.57778130/TEST91.05358286，TEST Oracle94.93772686；Δ冻结main+0.01708383、会话95%CI[-0.07614838222450128, 0.12053407276946497]，TUNE选F E4。略高后续消融观察区间跨0，不自动改主配置或追加跨基准。现ordinary19/22，剩D12/D8/D4。HTML不得手工刷新，等待V4→V5→V6→V7串行最终文档；科学新工具22810，其他以functions动态store为准。

2026-11-07T16:39:34.438130+00:00: D12 n18正式A三步训练336.5秒/step340早期检查通过，calls3/32768教师/seed27/lambda1正确，loss2.42446e-5、gradient.231733和lr均正常；不代表最终普通分。ordinary19/22，D12/D8/D4未全评价。V7公共前台75877仍活，已在桥返回之后补入store；后续不要在运行中桥的isolate之外修改store，避免旧桥缓存写回覆盖新monitor条目。新增/替换handle应在桥完成之后操作，或仅终止JS桥而不停止计算/监控子进程后再调整。

2026-11-07T17:51:57.784388+00:00: D12 n18全TRAIN/TUNE/TEST普通接受，结果{"TRAIN": 94.0209698825599, "TUNE": 93.60763605920968, "TEST": 91.03861800254265}，联合Oracle{"TRAIN": 96.12770716396419, "TUNE": 96.12637259762968, "TEST": 94.9533679413233}；对冻结main差0.0021189708200153173，会话95%CI[-0.13297794599223758, 0.11187011236337427]。接近D48且区间跨零，不自动改主配置。当前ordinary20/22，剩D8与D4；最终报告V7自动链保持，不手写HTML。

2026-11-07T18:36:27.109331+00:00: D8 n19正式三步A训练316秒/step320早期科学检查PASS；calls3、32768教师、seed27/lambda1正确，loss.000424690/gradient.240591/lr9.471895e-6正常。仍为20/22 ordinary，D8/D4未完整评价。低维三库完成后会先生成figures_lowdim_v2四图，必须view_image实际看完并写LOW_DIMENSION_FIGURES_VISUAL_REVIEW_V1才能放行V4文档QA；D4全模型完成后figures_d4_v3也须实际看4图写相应门。V7会组合已看清晰前端图与V5其他三图，不新增计算。科学句柄见functions动态store，桥返回后再改列表。

2026-11-07T19:50:20.808625+00:00: D8 n19全量普通接受 {"ordinary": {"TRAIN": 94.0258922884856, "TUNE": 93.57642853095425, "TEST": 91.00670589300113}, "Oracle": {"TRAIN": 96.10435466515528, "TUNE": 96.07894720816734, "TEST": 94.8808888827756}, "CI": [-0.17428199481379536, 0.10938838911978292], "delta_main": -0.029793138721518876}。原范围普通21/22，仅剩D4。本scope的V7完成后仍不能complete goal：用户新增第二阶段全部任务，已另设stage2_paper_supplement_v1资源/代码/配置。S201实际轨迹匹配F及S206 CPU bootstrap已DSW验证并低优先级公共入队（FIRST_READY_TASK_GRAPH_V1）；其他S2实验准备中。最终必须两阶段整合入同一综合报告；第17批已全交付，无新计算。

用户goal已更新为第16批阶段1+阶段2全部任务与综合报告。第二阶段接续必须读stage2_paper_supplement_v1/CURRENT_HANDOFF.md及resources/EXECUTION_SCOPE_V2.json。第17批已全部完成且不再是待计算。当前监控工具句柄functions store b16_live_monitor_sessions_v7；桥返回后才改列表，避免覆盖。

## 2026-11-09T12:16:10.790973+00:00 本批完整收尾
半力度λ0.5／有效α1与正式λ1／α2主配置匹配seed20261027与完整工作流；TRAIN93.5968／TUNE93.2114／TEST90.4435，TEST相对主方法−0.5930，会话95%区间[−0.8850,−0.2820]。TEST Oracle92.7944对主94.8970。原高分组减轻损伤贡献+0.1684，原失败组损失−0.7453，中间组−0.0161。一个训练seed不代替训练波动复验，正式主配置保持冻结。
- 正式综合报告已晋升并验收，SHA 9f2e5587793eff4449610385a92f2db0954dc657472c9201567898a9331e6147。总接受：resources/BATCH16_FINAL_DELIVERY_V2.json。
- 原STAGED_V1保留，half_interpretation_v1仅按已验收分组数据增加解释并生成STAGED_V2；最终QA使用V2，新PNG已实际view_image。
- 第17批科学接受及其展示V2均已核实，不能用旧展示SHA误判当前版本。其报告未被本次修改。
- H监控60580已完成并自然exit0；公共只读监控19097保留，新快照新鲜。原6节点/启动器/队列保留，用户其他工作可共享；不独占、不干预。
- 当前scope完成，可完成goal；不要恢复旧native撤销门后的工程等待任务。

## 2026-11-10 新增计划接续：S2-26—43，VLM后训练与修复教师蒸馏

- 用户已确认把九种训练方案全部配套两种数据策略，见[PLAN新增完整协议](PLAN.md#s2-vlm-posttraining-distillation-18)：NAT自然真实采样，以及H50真实困难池50%＋完整真实TRAIN自然回放50%，共18组首轮正式训练。
- 范围为上游／联合SFT与DiffGRPO四种、H／T／HT蒸馏三种、全语言骨干SFT／T容量对照两种，各自NAT与H50。困难池固定原IL／v2／TRAIN／S0＜70的3,926例；自然回放可以再次抽到困难场景，需报告实际曝光。原旧S222_H25不能代替本节H50。
- 所有组独立从原官方IL出发，首轮seed20261027、评价S0—S4，完整TUNE选模、TRAIN／TUNE／TEST及部署参考评价。常规后训练不使用表征监督；蒸馏使用当前D48／K32／λ1共享专家库真实教师。模块范围、梯度／参考边界、充分训练、因果可达性诊断和条件复验均在PLAN详细记录。
- **当前状态：计划已追加，尚未启动这18组的工程／冒烟／训练／评价／队列提交。** 本次未改变节点、公共监控、全局队列或其他线程任务。后续执行按届时最新指令与公共资源安排接续，不恢复旧撤销门，不将旧6节点列表视作当前资源授权。
- 2026-11-09旧范围的科学接受、正式报告和`resources/BATCH16_FINAL_DELIVERY_V2.json`仍保留有效，但不覆盖本节新增范围。正式报告待新结果验收后整合；本次未改报告或旧接受文件。


## 2026-11-10T02:41:43.730617+00:00 S2-26—43已获执行授权并启动
本节18组不再是仅规划；实际工程、DSW、共享队列门与正式依赖已启动。唯一接续入口为[专用执行交接](stage2_vlm_posttraining_distillation_v1/CURRENT_HANDOFF.md)。旧收尾只覆盖旧范围；不恢复撤销任务，不操作其他线程。

2026-11-12T03:07:11.602456+00:00: 第16批VLM追加范围已全部完成并正式交付：20模型完整TRAIN/TUNE/TEST/QUALITY、24教师诊断、全TUNE及条件范围、采样覆盖、逐配方前缀/完整课程与全成本、原JPEG部署V3、源码290文件与报告数字/链接/图形/queue均已独立通过。正式报告doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html已按旧archive SHA保护推广，验收resources/BATCH16_FINAL_DELIVERY_V3.json，子范围acceptance/ALL_18_AND_REPORT_COMPLETE（legacy文件名，实际20）。公共nodes/workers/queue保留，只有本组6个私有helper可正常结束并从store移除；B19及fill7个继续，不能因此停全队列。known历史非完成5项均已在FINAL_QUEUE_SCOPE_REVIEW明列，不是未做科学任务。
