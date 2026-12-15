# 已验收交付（2026-11-14T10:58:42.303602+00:00，本段优先）

- 第三阶段全部科学/计时/FLOPs/禁填充/成本/报告接受：`acceptance/FINAL_DELIVERY_V1.json`，分阶段总索引`../resources/PHASE_DELIVERY_INDEX_V2.json`。
- 纯官方Base P50/P95=517.758051/526.273111ms，7.128359GiB allocated，8.6GiB reserved，16.670920826587 TF/request；最终图主方法500.700968/506.202631ms，replay allocated5.301048GiB，reserved9.125GiB，15.859034933257TF/request。图私有工作区不能据allocated推论总显存节约。
- 主方法相对纯官方P50−17.057083ms；相对已有缓存Base+10.632679ms。正式门满足，禁止继续新增优化候选。原main585.676609/598.286159ms直接复用S2，未重测。
- 完整TEST12,146例选择和60,730条原G最终轨迹逐位一致，真实ePDMS91.036499保持。内部网络分数最大误差0.002174不是PDMS误差，不能混写。
- 正式`inference_cost.html`已合并S3，SHA6a07c5c7a181de521cf1283c74f73627bad072878d0ed326cf3bce5b5b59676f；原S2快照及FINAL未改，S1未改。独立QA24表3嵌入图/全部锚点/原报告逐字还原/SHA/单位通过，图已人工查看。
- 最终公共CPU任务`b21_s3_infer_final_cost_report_v1`退出0。所有代码保持冻结。S3公池observer正常结束即可，不应重复启动。长期CPT私有supervisor32772与前台公共事件20947继续；尚有S248/S250最终TRAIN评分及总报告验收，资源释放还需全部科研依赖与每节点占卡均值75%。

---

# 最新接续（2026-11-14T10:33:47.326490+00:00，优先阅读）

- 纯官方Base已完成16副本128x5测量和FLOPs/真实评分独立验收：acceptance/OFFICIAL_BASELINE_V1.json，P50/P95=517.7580505/526.2731111ms，allocated7.1283593GiB，16.670920826587TF/请求。主方法原S2复用585.676609，比纯官方多67.9185585ms，故需优化。不要重测S2主参考。
- 图执行候选最终源码ob_main_graph_v5.py，DSW8场景x5噪声40次与原金标选择/最终轨迹逐位相同，工程中位约507ms，不是正式延时。仅A3和所选G5图执行；F、VLM/视觉、权重、全部33候选/系数/噪声/角色不变。移除冗余RoPE max.item主机同步（实际始终arange8，保持相同gather/cache/dtype），固定DDIM整数调度元数据移CPU不改值，固定Eta原函数FP32结果缓存；参数都未改变。Eta单次Counter5FLOPs，稳态每请求少5次即25FLOPs，需单列一次缓存计算和新图持久显存。不能把graph.replay计成0FLOPs；使用S2完整算法图减明确25标量运算。
- v1私有DrivoR路径缺失，v2因RoPE同步不能捕获，v3因DDIM GPU scalar，v4因Eta.item；均为同一候选的捕获工程排障，日志/源码留存。没有正式对这些失败版本计时/调精度。原先等待v2 DSW的三个未领取队列定义已完整归档，45秒claim竞态检查通过：resources/retired_graph_v1/COMPLETE.json。
- 当前正式GPU三任务已以新ID提交priority30/exclusive/no-fill：b21_s3_infer_main_graph_gate16_v2、main_graph_raw128_v2、main_graph_full_TEST_v2。依赖DSW_MAIN_GRAPH_V5和DSW_FULL_TEST_STAGE_GRAPH_V3均已PASS；实际计时代码ob_measure_main_v2.py，路径main_graph_timing_v2。参考S2脚本派生，只测新的图版本、不重测旧main。
- 全TEST代码ob_full_test_v3.py：复用未改变的VLM/DINO完整缓存，仅用于科学正确性，不用于正式原图延时；直接执行真实A/F/选中G五噪声，并逐例核对冻结正式TEST的choice/logits/scores及原完整feedback的轨迹。DSW已证明下游重放与原图完整路径一致；正式结果full_TEST/graph。cached z float32/2800x384、mask bool、aux24已核实。gold NPZ已预加载，避免逐例重复解压。
- 最关键未完成：独立接受full_TEST/graph全12146、选择必须全相同；G真实行为误差/NC/DAC/官方ePDMS需满足原门。如全轨迹逐位同源feedback可复用已接受全策略91.036499，不需要重复模拟；如有差异必须真实评分与完整policy EC，不可只条件评分。图版本计时全部128x5x16尚需独立接受；P50达纯官方+25后立即停止新增优化。P95、allocated/reserved、图工作区及计算量完整报告，不用小面板代替。
- 下一步准备CPU最终统计/报告/全TESTQA任务（尚未写），同inference_cost.html按逻辑加入S3，source_audit/SECOND_STAGE_REPORT.html和manifests/STAGE2_SNAPSHOT_V1.json是完整S2旧版及SHA。第一阶段HTML/FINAL不改，S2旧验收不改，分阶段索引新版本反映S2快照。
- ob_early_content_v1.py前台脚本等新formal开始5分钟，核查128x5独立选择/轨迹，不仅看进程/利用率。会话注册由root继续；长期监控32772/20947/66731，functions cpt_sessions_v1和wait block v5。
- CPT两SFT均20轮完成，S248选择E16已开始全TRAIN/TEST；S250完整20TUNE刚齐待自动选模；冻结规则不延长则20收尾。四课程最终CPU报告任务早已自动排，不能据其结束提前释放本阶段节点。共享释放守护新增ADDITIONAL_RELEASE_DEPENDENCY_batch21_inference_stage3_v1。GPU正式任务之外空档填充，测量任何节点禁填充。

---

# 第21批第三阶段执行

用户已授权执行。核心工作：直接复用S2主方法四项，不重测；纯官方Agent原图全路径独立测量，按相对其P50≤25ms决定是否需要等价优化；最终必须补全TEST等价门。

- source_audit/upstream是官方5831ee83完整16个Python文件，逐Git blob SHA核验，不改源码；官方Agent保留lm_head、all hidden states、原G get_action/no跨步缓存，cache_mode=false/cache_hidden_state=false。
- DSW_NATIVE_V1通过四例五噪声，像素/Token/mask/position与已有基准exact，最终轨迹exact。原始32暖机/128x5x16正式官方测量已排，ob_measure_v1不优化官方forward。
- 官方算法FLOPs DSW 16.670920826587 TF，独立计数，模型矩阵全覆盖；唯一插值上界与S2相同，randn_like属于RNG明确排除。ob_profile_v1导入顺序在加载模型前失败，v2加setup和DSW锁后通过，原日志/版本保留。正式profile128_v2已排，科学接受ob_accept_official_v1依赖测速及计数。
- CPU4线程同样transform并行只在DSW CPU做16例输入exact，约70→64ms，收益小，尚未采用或测主方法。device graph简单动态输入能力DSW通过；ob_main_graph_v1仅预备，必须OFFICIAL_BASELINE.new_optimization_needed=true后方可执行DSW。该候选只把A3、所选原G5各捕获为launch graph，不改F/权重/候选/噪声/角色。
- 剩余准备：完整TEST主方法实际选择/全五噪声行为科学门；若原生Base较慢已达标则不探索；否则验证graph等价和正式测量，FLOPs按保持相同算子图复用，新增拷贝/持久缓冲说明。最终报告合并同一inference_cost.html，第二阶段原版已snapshot SHA，第一阶段不动。
- B19共享释放守护新增ADDITIONAL_RELEASE_DEPENDENCY_batch21_inference_stage3_v1，不能因CPT或前两阶段完成释放。SFT20轮原计算不受影响，其他空档fill，测量exclusive+禁fill。
- 前台监控functions cpt_sessions_v1当前32772/20947/66731，wait block v5。所有正式任务公共池group b21_s3_official_base_optimization_v1，priority30/29，不绑实例。
