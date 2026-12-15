# 第19批执行接续（2026-11-10）

## 当前最终状态：第一阶段已完成

两条独立工作流均完成科学验收、完整TRAIN／TUNE／TEST评价和正式报告；本批没有剩余必要计算任务。最终交付验收见`acceptance/FINAL_DELIVERY_V2.json`，完整模型组装及各模块SHA见`manifests/FINAL_MODELS_V1.json`。

| 单训练种子20261027 | 自身Base TEST | 修复后TEST | 相对自身Base |
| --- | ---: | ---: | ---: |
| SFT_H50 | 87.7452416549 | 91.1710903090 | +3.4258486540 |
| GRPO_H50 | 88.0297612704 | 90.7224962546 | +2.6927349842 |

两分支均由完整TUNE选择F的E4。相对本批启动时冻结的原IL主配置91.0364990317：SFT高0.1345912772，但给定权重的会话配对95%区间为[-0.0155961420,+0.2788250152]；GRPO低0.3140027772，区间[-0.5178973786,-0.1363902082]。不声称单种子训练稳定性，也不自动替换原主结果。

111项必要队列计算全部COMPLETE；2个历史CPU验收失败与12个未启动替代任务保留映射，不激活、不删除。科学接受`STAGE1_COMPLETE.json`保留原始版本，最终HTML和模型清单另由V2交付收据核验。

本批前台观察76382、科学检查10087及最终汇总15634均在科学任务完成后正常退出。旧观察器23024的瞬时ESTALE已由私有V2恢复，记录保留。以上句柄均不再等待；不存在需要人工接续的本批在途训练或排队节点。公共节点、worker、启动器、队列原样保留给共享工作；另线程第16批新增实验不归本批执行，未改动其任务或资产。

正式报告：`doc/work-output/1110-posttrained_base_repair_workflow_batch19/stage1_posttrained_base_repair.html`。以下是按时间追加的历史执行记录，旧“正在执行／等待”状态不代表当前待办。

---

用户已授权执行。当前仅SFT_H50／GRPO_H50各一个训练seed20261027，不训练26/28。来源分别S219 segment14、S222 segment00（困难50%，最高历史TEST）；两者都更新了接口投影和G，不能用旧IL的384缓存。

## 正在执行
- 六节点已完成实际16卡算术／NCCL／共享盘接入验收，当前授权ID见resources/NODE_AUTHORIZATION_V1.json；公共池main，不改全局调度或其他任务，不释放节点。
- 两Base导出、自己的完整Base评价复用、自己的固定邻居EC上下文已完成。真实DSW模型／梯度／评分门均PASS。
- 新TRAIN S0<70失败：SFT 2127例，GRPO 2344例；两路各16卡GT先导均完成，独立逐档验收通过。
- 首版验收脚本误从场景结果读取仅存在cap中的base_native_error，导致两CPU验收失败；原32例实际GT计算完整。新b19_pair_accept_v1.py复核每cap、权重身份、冻结参数、5噪声迁移，PASS。没有修改已提交代码或重算先导。
- 正式24步GT：每路6片×16GPU，共12任务，IDs b19_<sft_h50|grpo_h50>_GT_initial_p00..05_v2。源计算b19_pairs_v2.py保持冻结。任务图见resources/GT_INITIAL_REPAIRED_DEPENDENCIES_V2.json。旧v1等待任务因失败依赖永久不就绪，保留并标为superseded，不能再激活。
- 实际formal每cap24更新（.005/.02/.1），仅尚未合格者继续A64的40更新。工程4步端点不用于正式拟合。

## 后续依赖
1. 完整initial接受并准备未合格A64名单；A64先DSW及真实16卡验收，再正式。
2. 并行准备两个新投影的float32 post384缓存，保留全部有效缓存。
3. 新高质量配对重新D48、全384方向先聚类K32、再投影；新D0；严格沿用实际正式K32唯一family centroid_D0，不增MLP菜单或无意义OOF筛选。λ1、α2、cap2D0。
4. 新库各自完整反馈33候选×5噪声；A3教师同原32768 TRAIN；DIRECT3四轮；F四轮完整TRAIN，完整TUNE选模；完整TRAIN/TUNE/TEST实际联合EC与Oracle接受。
5. 单独stage1报告按PLAN位置。无navhard/HUGSIM等额外任务，无新goal。

## 前台监控
- 活跃工具终端23024，PID4187079，脚本code/b19_observe_v1.py，每分钟一份公共snapshot，仅关注b19与授权六节点。
- durable入口resources/public_observer_v1/LIVE.json、EVENTS.jsonl；科学终结标记acceptance/STAGE1_COMPLETE.json之前保持前台等待。没有立即准备工作时静默等待，不人工反复查询。
- 原节点验收watch6594已正常退出。旧submission70332结束后不再等待。

## 安全
code/b19_common.py、b19_model_v1.py、b19_metric_v1.py、b19_pairs_v2.py及frozen/protocol_v1源已经提交并冻结，不编辑；新修正新版本／ID。共享资产只读。共享DSW单卡锁沿用第16批。所有写入本批；不得改旧批科学资产。

## 后续实际准备与最新已接受里程碑
- 全量初始GT：SFT1224／2127合格；GRPO1032／2344合格。A64名单903／1312，实际DSW和16卡均PASS，正式A64已动态领取，SFT先启动。
- joint post384缓存四任务及全量merge均COMPLETE，两分支COMPLETE.json已科学接受；每个Base115434例float32。cache DAG见resources/CACHE_TASK_GRAPH_V1.json。
- 两A3工厂初值、原生G5重放与真实backward均DSW PASS；验收acceptance/A3_FACTORY_DSW_V1.json。
- 前台A64推进工具70876／2996已成功exit0；不要再等待这两个旧句柄。
- 前台下一阶段推进：97855（SFT）和23178（GRPO），脚本code/b19_advance_feedback_v1.py。等各自library+全量cache+A3factory门后自动做DSW反馈核查、真实16卡和联合EC核查，再排teacher/rest、A3及F；仅本批任务。
- 私有计算内核frozen/workflow_v1，129文件；索引resources/WORKFLOW_RUNTIME_BUILD_V1.json。构建器b19_runtime_build_v1.py及清楚列出的Base／路径改动，不修改原第16批。之后一旦反馈DAG提交，以上内核必须保持冻结。
- 两条正式配置configs/<branch>_K32_L1_S20261027.json已写入。只有一个seed。A3 teacher/rest分片不改变候选标签，只为早点启动A3；完整反馈仍全部覆盖。
- 第16批另一线程新增任务与本线程无关；绝不干预其任何任务、代码或调度。公共观察只报告本批和授权节点健康。

## 下游DAG、单独报告与前台等待
- SFT新库已完成：1230对（A64新增6），D0=0.17159127268060292；新库DSW反馈及精确评分memoization误差0。SFT后续29任务已提交，包含真实16卡／EC门、teacher6片、rest12片、A3单seed27及F。
- GRPO新库／DSW／后续DAG由仍在前台的23178推进；97855（SFT）已成功退出。
- 两分支最终独立结果接受CPU任务已预提交，等待各自F：b19_<branchlower>_full_results_accept_v1。不是新增训练。
- 正式报告草稿已建立：doc/work-output/1110-posttrained_base_repair_workflow_batch19/stage1_posttrained_base_repair.html，明确计算中，不含虚构普通成绩。
- 前台本地科学监控10087：code/b19_science_watch_v1.py，只读本批文件，不增加公共API轮询；正式反馈5分钟后查真实数组、Base、33候选×5噪声；A3初期检查真实loss/gradient。
- 前台最终汇总15634：code/b19_finalize_v1.py，等待两份FULL_RESULTS接受及公共任务COMPLETE，重建报告并查数字／锚点／折叠块，才写acceptance/STAGE1_COMPLETE.json。
- 公共前台观察仍23024，单份snapshot/min。计算期间可以验收、写报告；无即时准备任务则使用以上脚本静默等待，不结束会话。
- 本次新模型没有实测部署时延，不把旧权重的时延当成新实测。F保持正式主方法的单设备内核，不额外复制seed来填卡；其余GT／A3／反馈／预测按已验收真实多卡并行。
- 所有已提交的代码、配置和frozen/workflow_v1现已冻结，必须新版本／新ID处理修正。除本批，不操作第16批新任务。

## 全部必要任务现已排队（仅本批）
- GRPO新库完成：1040合格配对（A64新增8），D0=0.22756931578510703；DSW候选反馈与评分门PASS。
- 23178（GRPO推进器）也已成功退出，不再等待。两分支各自29任务的后续DAG已完整提交；finalresults CPU门等待F。
- SFT真实16卡反馈及官方混合EC门均PASS，score error=0、edge error=0。其正式teacher反馈开始。
- 新任务图审计resources/EXECUTION_GRAPH_AUDIT_V1.json确认无缺失依赖；各分支只有一个正式A3、一个正式F，训练seed均27。
- 当前有效前台句柄：23024 公共观察；10087 本地科学检查；15634 最终报告接受等待。新结果／异常由以上脚本返回后再处理，勿反复手动轮询；不结束会话。

## 2026-11-10 03:27 UTC 已接受SFT A3真实16卡先导
- 两分支feedback真实16卡（各128场景、每卡4推理进程）及官方混合EC门均PASS，score/edge error均0。
- 两分支正式feedback早期内容检查均PASS，acceptance/EARLY_FORMAL_FEEDBACK_V1.json。非只看进程存活。
- SFT teacher32768已完整collect（03:05 UTC）；A3真实16卡8次工程更新（每轮2步×4轮、全局batch32）已通过独立门，16rank每轮权重一致，seed27。正式4096更新仍待共享资源。
- 03:27时所有后续必要任务都已提交；下一阶段由公共队列接续，不绑定节点，不人工抢占第16批新线程。
- 只读构库支持统计已落盘resources/LIBRARY_SUPPORT_V1.json：SFT D48归一化差分能量62.79%，每簇11/36.5/67对（min/median/max）；GRPO65.99%，14/28.5/66。仅作描述，不是行为保留率，不追加维度扫描。
- 报告生成器code/b19_report_v1.py已准备好正文/表/折叠细节；最终两份FULL_RESULTS科学接受后15634会生成最终版并QA。仍不结束会话。

## 03:39 UTC正式A3早期内容接受
- SFT正式A3于03:34 UTC进入16卡4096更新训练；acceptance/EARLY_A3_FORMAL_V1.json已PASS，epoch1 step320 loss=0.0004377142176963389，梯度有限。
- GRPO教师collect也已COMPLETE，16卡A3先导／正式训练按共享池等待资源；不是缺代码或缺依赖资产。
- 两分支Base、新投影、GT配对、新库、DSW／真实16卡反馈、官方混合EC门均已通过；两个正式F尚未开始，暂无普通最终成绩。
- 后续F仍只seed27，完整TUNE选模和三范围评价。实际需要的最终CPU验收、报告重建／QA已由队列及前台15634准备好。
- 所有本批待办均属于PLAN第一阶段，不接管另一线程的第16批新增实验。

## 04:03 UTC GRPO的A3真实16卡门也已通过
- 两分支各自4轮×2步的A3工程训练均PASS，16rank每轮权重相同，native初始化与冻结投影正确；仅seed27。
- GRPO正式A3已具备所有前置，按共享队列动态排队；SFT正式A3在进行。
- 反馈分片、A3/预测/F/独立接受任务均已提交，无待写代码阻塞。公共池脚本维持观察，不结束会话；另一线程的第16批任务仍完全独立。

## 04:37 UTC正式A3接续
- SFT正式A3（4轮×32768、4096更新、16卡、seed27）已COMPLETE且acceptance/A3_FORMAL_V1.json独立PASS。正式模型在workflow/runs/B19_SFT_H50_K32_L1_S20261027/formal/epoch4/weights.pt。
- GRPO正式A3同刻开始；其16卡先导已于04:03通过，前置教师／条件缓存完整。
- SFT下一步是全量A3预测（已排队），之后等待其完整候选反馈合并，再F四轮全TUNE选模；GRPO相同。不要在F完成前把A3训练损失当成普通ePDMS成绩。
- 此时仍需要完整feedback的teacher/rest分片，任务已全部排队；代码／资产准备未阻塞资源。保持公共前台23024、本地科学10087、最终交付等待15634。

## 04:42 UTC下游计算在途
- SFT全量A3预测于04:40启动，115434场景×33候选、固定S0辅助三步；最终原G5由各自候选反馈提供真实评价，不在线生成33条G5后再选。
- GRPO正式A3早期检查已PASS：epoch1 step320 loss=0.00034121976932510734，梯度有限。
- 所有必要工程／科学门均已通过，正式进程没有本批异常。当前只等待计划内重负载计算；无须额外造配置，亦不承担第16批另一线程的新任务。
- 观察句柄23024与科学句柄10087仍活跃，最终汇总15634等待两FULL_RESULTS。最近的functions.exec合并等待g74:107已完成；可以继续用这两个终端的60秒工具托管等待，过滤小分片状态，阶段或异常返回才处理。

## 04:52 UTC SFT全量预测已完成；只读诊断补充
- SFT A3已完整预测115434×33候选。之后仍等真实反馈合并／F完整评价；暂无最终普通分数。
- 为解释整体行为拟合与细微专家变化是否同时恢复，追加仅CPU的现有数组诊断：code/b19_prediction_diagnosis_v1.py，任务b19_<branchlower>_behavior_readonly_diagnosis_v1，after各自预测＋feedback full_merge，8CPU/16GB，不增加GPU或训练、种子、数据和选模变量。PLAN已记录。
- 输出acceptance/A3_BEHAVIOR_DIAGNOSIS_V1.json，三范围S0绝对XY RMSE、各专家减去Base后的响应误差和真实响应RMS；不是PDMS或排序保证。报告生成器已支持相应折叠表。
- 注意最终自动15634只等待两FULL_RESULTS，未把这2个CPU补充分析加入其已编译等待条件。结束前还要确认两个A3_BEHAVIOR_DIAGNOSIS都完成；如晚于自动报告生成，重建报告并另存最终QA收据，不覆盖已有科学结果。正常情况下诊断会早于F结果（CPU priority60，F100）。
- 源代码与既有训练DAG均未修改；新补充只有2个本批只读CPU任务。第16批新任务由另一线程独立执行。

## 05:41 UTC SFT完整反馈合并及行为诊断
- SFT full_feedback115434×33×5及官方联合EC/DP Oracle完成，三范围Base均与自己的旧接受一致。
- SFT Oracle：TRAIN96.1971684363／TUNE96.0759281479／TEST95.0040260879；TEST空间+7.2587844330。仍非普通成绩。
- SFT只读A3诊断完成。TEST同S0轨迹绝对XY RMSE0.063838482米，候选相对Base的响应误差0.023443171米，真实响应RMS0.358832387米。描述行为拟合，不是PDMS保证。
- SFT F已具备预测和完整真实反馈前置，等待共享队列领取；GRPO A3正式训练和其余反馈仍进行。
- 加入旧原IL冻结D48/K32/λ1的只读Oracle参照manifest：manifests/FROZEN_CORE_ORACLE_REFERENCE_V1.json，严格原Core路径，不追另一线程的第16批新结果。
- 两个CPU行为诊断任务也要完成；SFT已通过，GRPO待其预测/merge。最终交付前注意这些补充和自动15634的等待范围。

## 05:44 UTC SFT最终普通结果已独立接受；GRPO在预测
- SFT FULL_RESULTS_V1.json PASS：完整TUNE选F epoch4，seed20261027。
- SFT TRAIN94.3583642756（较自身Base+1.6449666337）；TUNE93.8085211621（+2.0795643774）；TEST91.1710903090（+3.4258486540）。TEST给定模型会话bootstrap95%增益区间[+2.4729703,+4.3518573]，不是训练seed区间。
- TEST相对冻结原IL主配置91.0364990317高0.1345912772，仅点估计不称稳定更优。相对原IL Base86.3003096778累计+4.8707806311。
- TEST按自身Base均分分组贡献：<70组1028例，组内+40.96888、总体+3.46748；70–90组2862例，+1.15491、贡献+0.27213；>90组8256例，−0.46160、贡献−0.31377。Base选择比例0.271694%。
- GRPO正式A3已COMPLETE且独立接受；全量A3预测于05:44 UTC开始，后续还需其真实反馈merge、F及全量结果接受。不要把SFT完成当作全批完成。
- 报告草稿已更新为展示已验收SFT完整结果和诊断，GRPO留明确计算中。两个SourceBase仍启动时冻结，不追其他线程第16批的新最高观察。
- 继续托管公共终端23024和科学10087，以及最终报告等待15634；无额外GPU配置／新seed。当前没有functions.exec等待cell悬挂（g74:119已完成）。

## 06:32 UTC GRPO最后全量汇总
- GRPO全量A3预测已经于05:56完成；真实候选反馈全部分片现也已齐，full_merge于06:32 UTC在公共队列开始。
- 仍待GRPO merge、既有只读行为诊断、F四轮+完整评价、FULL_RESULTS接受。所有任务早已提交，无需再排训练新seed。
- 增加一次纯CPU/DSW部分数组阶段检查（无新实验）：code/b19_merge_check_v1.py --branch GRPO_H50 --delay-checks 10，前台句柄见工具响应；5分钟后读已写4例的真实terms/edge/δ并核对Base，供长CPU阶段早期验收。
- 当前公共观察23024、本地科学10087、最终交付15634均保持；除本批不操作其他线程任务／节点。g74:123合并等待已完成。

## 约07:00 UTC私有观察器瞬时ESTALE恢复
- 23024（私有b19_observe_v1）因公共snapshot中node LIVE.json一次ESTALE stat失败退出1，已确认只是观察进程退出，不是DLC计算失败；未重启节点或公共worker。
- 新建code/b19_observe_v2.py，仅给快照瞬时读错误增加有限重试，仍每分钟一份成功snapshot，沿用原私有LIVE/events路径与锁。新的前台句柄见工具响应，23024不能再等待。
- GRPO全量feedback merge已COMPLETE、行为诊断也已落盘；Oracle TEST94.8849098581（Base88.0297612704）。S0 TEST行为XY RMSE0.053968267米；响应误差0.020234991米，真实响应RMS0.370441590米。
- 剩GRPO F、完整普通评价/独立接受和最终报告。科学10087和最终15634仍前台等待；本批无GPU计算错误，其他线程任务未修改。

## 新观察器身份与资源等待（07:07 UTC核实）
- 新公共快照私有观察器前台句柄76382，PID1600683，code/b19_observe_v2.py；锁已取得，LIVE状态ACTIVE_B19_SINGLE_SHARED_POOL_OBSERVER_V2，时间07:07且alerts空。
- 旧23024已exit1，不能再等；只读merge检查93334已exit0（GRPO进度38031时前4例Base误差0），也不要再等。
- 当前活跃前台：76382公共观察（每分钟快照+瞬时错误重试）、10087科学检查、15634最终报告接受等待。
- GRPO F确实QUEUED，所有前置已完成。6节点正在执行其他线程b16_vlm_*和b20_toad_*，不属于本批；不终止、不调优其任务、不修改其资产或全局队列，只等公共队列动态空档。任务准备或队列科学依赖没有缺失。
- 两个只读行为诊断均已完成。最后F约与SFT一样短，但需要按既定DLC正式计算边界等待节点，未绕过共享队列抢占设备／使用DSW正式训练。
- 阶段一任务仍未完成，不要final结束；继续前台托管，待GRPO FULL_RESULTS及报告QA，再最终交付。下一合并等待应使用76382而非23024。g74:130已完成。

## 等待共享资源期间的报告准备
- 仅GRPO F和其独立结果接受未完成，保持排队，不干扰b16/b20在途任务。
- 已准备code/b19_figures_v1.py：在两份FULL_RESULTS都接受后，用实际TEST的Base／普通／Oracle生成独立SVG、PNG及报告图；坐标85–96显式注明，非训练均值或新实验。report_v1最终自动调用，无虚构占位分数。
- 注意finalizer15634结束后，还需检查最终SVG布局（view_image用PNG）和所有图像／锚点；正式图目前尚未生成，因为GRPO普通分数未知。
- 新观测前台是76382；10087科学和15634最终待办仍在。旧23024、93334等句柄均已经结束。

## 第一阶段最终接受
2026-11-10T07:23:12.159679+00:00
- SFT_H50：TEST 91.1711，相对自身Base +3.4258，仅训练seed20261027。
- GRPO_H50：TEST 90.7225，相对自身Base +2.6927，仅训练seed20261027。
- 两分支完整科学接受及正式报告QA通过；节点、启动器与公共队列保留。没有操作其他线程的第16批任务。

## 报告统计与最终图准备（等待GRPO F共享资源期间）
- b19_core_comparison_v1.py补齐与冻结原主配置的同TEST会话配对区间（不增加训练/推理）；报告自动调用。SFT相对主配置+0.1345913的会话区间已落盘acceptance/FROZEN_CORE_COMPARISON_V1.json；不能把小幅点增量称为稳定优越。
- old原主配置精确引用X/workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/TEST，均分91.036499，与本批同索引核验，不读取另线程的新模型作为替换。
- 正文已支持自身Base增益和相对冻结Core的两个会话区间；二者均不包含训练种子不确定性。
- 最终独立图生成器b19_figures_v1.py、report_v1调用及SVG/PNG路径已准备；matplotlib3.10.9/Agg/自带DejaVu字体已实际检查，所有缓存与产物在本批。图使用英文短标签、正文中文，不安装字体或环境依赖。
- 76382是当前唯一私有公共观察器；10087科学、15634最终报告等待均仍前台。源队列/节点/其他批次未修改。已完成的7928只是手动草稿生成，输出收取后不要再等。

## 第二阶段执行
2026-11-11T15:13:37.147115+00:00: 用户授权继续第19批第二阶段七路线，各完整候选池齐全后按最高TEST观察选代表，内部checkpoint仍完整TUNE选。第16批在途不改。R2两候选完整科学接受齐全，已冻结S228 TEST88.545110；恢复完整语言LoRA+P与原G，实际重新运行语言层，DSW原图/冻结语言输入hidden一致、五噪声原轨迹重放、零编辑/梯度、自身EC均通过；R2自己的TRAIN/S0失败2262。其余六路线不提前选胜者。stage2代码、私有kernel、七配置已独立准备，R2多卡postcache/GT初始DAG由公共队列GPU120/CPU99领取，低于在途b16GPU100，不绑定节点/不抢占。新post384须本代表的真实language输出，不读旧IL1536当新输出；缓存保留。全部阶段开销另账，第二阶段另报告。

2026-11-12T04:39:16.956282+00:00: 用户授权任务结束释放六节点，平均算力目标从2026-11-12T04:35:35.508576Z新起点计算，80目标和75下限都指累计平均，不是瞬时底线。已准备release_nodes_v1（带七分支FULL与全部公共GPU/CPU任务闭合门）及auxiliary_costs_v1。最新最终报告/QA准备改为code/b19_report_v4.py及b19_delivery_audit_v4.py，输出REPORT_STAGED_V4／FINAL_MODELS_V4／REPORT_NUMERIC_SOURCE_LINKS_QA_V4；旧v3全部保留未执行。V4增加RESOURCE_RELEASE_V1、新平均窗口最终实测及非科研fill单独成本门：七套完整科学验收和公共CPU成本结束后精确停止本组fill helper，核验无其他任务，释放/退休六节点；utilization_v2前台71218须继续等释放后的3分钟指标延迟，写FINAL_TARGET_WINDOW_V1才正常结束。随后在DSW生成报告、数值及图形QA与推广，STAGE2_COMPLETE保留原名但记录节点已释放、公共队列/资产保留。当前仍有正式反馈/训练，不得提前执行release。
