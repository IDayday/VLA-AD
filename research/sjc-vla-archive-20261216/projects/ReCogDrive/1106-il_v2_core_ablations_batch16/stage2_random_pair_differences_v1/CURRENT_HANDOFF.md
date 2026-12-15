# 第16批新增：完全随机配对差分

用户2026-11-12新增最高优先级核心端到端消融，不是原A4终端随机偏置。PLAN已追加S2-44/A8。正式基准NEW_BASELINE：IL/v2 D48/K32/λ1、训练20261027、TEST91.036499。

- 三固定构库seed2026111601/02/03，2386行同Base来源，随机full384方向＋独立Uniform(0,2)幅度，只全局RMS中位定标D0；不读取逐例GT差分/端点/分数，不筛随机质量。完整重拟D48及C_to_P K32固定中心。原始随机幅度在后续方向归一化及中心定标中大部分消失，此点已写PLAN。
- LIBRARIES_V1、MODELS_V1均冻结；DSW反馈三库均已通过真实G/33候选/五噪声。
- TASK_GRAPH_V1：公共group b16_random_pair_differences_v1，90任务，GPU1/CPU0，所有在途19批任务不动。先三库actual16反馈门，再48个全量反馈片、教师／混合EC／merge／验收、DSW训练门、actual16短课程、同预算A3/F重训、完整三集合和独立普通验收。
- 新controller前台27221，DSW更新仅单卡0并使用原B16单卡锁。自己的标签未就绪不得冒充已过DSW训练门；READY状态依赖显式require-status，DLC不会跑单卡冒烟。
- A3/F只增加runpy资源测量，不改变冻结kernel的数学、RNG或数据。峰值、实际CPU秒、课程时长另存workflow/cost_reports；最终还需公共claim卡时和前缀/完整课程分别汇总。
- 第19批释放manager已换v3（前台1554），额外要求本目录acceptance/FULL_WORKFLOW_COMPLETE_V1之后才允许逐节点75释放；原19批与所有结果保留。所有正式结果须合入第16批同一正式综合报告，保留前版SHA备份，不能把旧交付V3当覆盖新范围。

2026-11-12T08:48:08.113183+00:00: 私有controller升级v2／前台82025／PID3628685，只补正式反馈5分钟四例真实内容检查；旧27221核实无DSW子进程后精确退出143，任何DLC任务均未停。统一health/store已更。首库actual16反馈门已开始。

2026-11-12T08:54:31.773679+00:00: 公共只读observer已扩b19_s2_与b16_rdiff_双前缀，仍每分钟一次公共快照；新82446/PID3661188，旧50142/PID1224397精确退出143。health/store已更，代码校验失效／INVALID也由公共设施事件捕获。three actual16 feedback gates均COMPLETE；全量正式反馈已接续，controller_v2负责5分钟四例内容核验。

2026-11-12T09:03:49.386288+00:00: 首formal feedback c1已在351.9秒完成四例真实内容早检PASS，三actual16 feedback门已全接受。finalize_numeric_v1已准备（90任务闭合、全部三集合/seed/库几何/成本/训练前缀和F E0分支），report_v1已准备stage→实际看图→promote，可在新随机科学scope结束后整合原第16批sameHTML，前版先逐字备份并SHA保护；不得尚未完整就运行。资源预算：旧节点72h保守约Nov13 00:49UTC到期，剩余19rest约52排队+在途4，median37.29min/shard，新随机48shard，总科研粗估尚约11h，之后逐节点75padding可能不足时限。已async询问用户是否提供后继/补充节点（或到期优先保存科研并如实报未达75）；仍待答复，计算继续，不擅自创建实例或延长时限。

2026-11-12T09:12:21.669111+00:00: controller现最终v4／前台41623／PID3694720，health与store已更新。新增DSW旧主库数据的独立runtime wiring检查捕获global32单卡约92GiB并OOM，未影响任何正式实验；因此own-labels A3单卡门使用独立DSW batch2 config，16卡gate与formal仍global32原配置。正在重做隔离工程batch2单卡94694；不得将此旧库接线测试当新随机库训练成绩。首次metadata早检PASS在原前台记录；v3重启曾重复核验覆盖早检metadata，PREFIX_RECHECK_METADATA_NOTE保留事实，v4恢复时按已接受前缀跳过，原始候选数值产物从未改动。

2026-11-12T09:14:46.832653+00:00: 运行时接线小批量A3单卡已通过（94694正常0），F单卡接线前台2879仍运行，已加入工具store临时等待。正式DLC代码与配置全冻结且未改；仅DSW工程config使用batch2，不会写入formal分支或正式模型选模。

2026-11-12T09:15:54.760623+00:00: DSWA3/F隔离接线检查均通过，DSW_RUNTIME_WIRING_GATE_V1在；2879正常exit0已从store移除。原global32单卡OOM只影响已隔离的debug配置，实际formal仍global32／world16，各库自身标签的DSW＋16门继续为强制依赖。health历史replacement ATTENTION来自重启窗口，最新LIVE issues=[]，不因缓冲旧事件重启活helper。

2026-11-12T09:42:29.530899+00:00
最新联合交付规则：用户要求A8与A9各从三预先构库seed中取【普通TEST最低】展示；同库TRAIN/TUNE/TEST/Oracle/成本/区间一并展示，tiesseed小，全部六库原结果折叠保留。不承诺或人为保证差分/分组更差，不为坏结果重抽／改分布／删记录。共同正式基准91.036499不是E1。
最终文档只使用A8/code/report_v2_joint.py stage→真正view_image新图→A8/acceptance/VISUAL_REVIEW_V2→promote；要求两scope FULL及全部180公共任务完整。它将两项统一插入原第16批综合报告的前端研究部分，保存旧报告逐字备份，并验证移除新增section/nav后原字节完全相同。不要执行旧A8 report_v1的stage/promote，它尚未执行且仅是已被展示要求替换的草案。

当前统一前台：公共31137/b19_observe_v5_random_frontends（含b19_s2_/b16_rdiff_/b16_rgroup_free_，一分钟一次公共快照）；A8 controller41623/v4（DSW batch2 only、正式global32/16、重启复用已有early接受）；A9 controller35590/v1（机制同A8v4）；deadline55500（只时钟和进度快照，-2h/-30m/-5m/0唤醒，不停止任务或节点）；release3657/v4（读全部ADDITIONAL_RELEASE_DEPENDENCY_*，同时等A8+A9+19batch完整且本节点full-lifecycle>=75.05）；其余store原监控。全部11条EXPECTED与工具store已更。

最新资源授权V6：科研优先；用户已答复72h容量问题：到期保留progress并如实报under75，不再追加节点。本句随后又明确：**任何主动StopJob仍必须该节点平均>=75**，不能因为预计达不到而提前释放！无科研GPU空档和最终填充持续到75或云实例自然到期。绝不把前一句理解成允许主动under75释放。自然到期时完整报告如缺结果须保留未完成并如实交接，不伪造全部完成或75达标。当前六节点保守约2026-11-13 00:49—00:52 UTC到期（北京时间08:49—08:52）。

2026-11-12T09:50:34.178704+00:00: 正式文档编号澄清：A8随机配对差分=S2-46，A9自由人数随机分组=S2-47。早期标题S2-44/45与已有条件训练模型S244/S245容易混淆，现仅修正文档编号，旧PLAN备份在A8/provenance，所有已提交task ID、代码、配置和科学资产保持不变。后续仍按A8/A9任务名识别，不与posttraining S244/245串用。

2026-11-12T09:58:52.790545+00:00: 追加纯CPU只读构造诊断已完成（A8/analysis/FRONTEND_GEOMETRY_DIAGNOSTICS_V2，10库含main/旧匹配3/A8三/A9三；V1数值全同但“未读评分”字面过强，V2明确未加载轨迹／评分数组、未按评分选库）。A9与主分组ARI约0，D48逐位相同；最终固定偏置两两余弦中位main .001，旧随机组约.55—.59，A9约.55—.62，A8约−.018。说明旧新随机分组都已打乱且均值方向更相似，不能预先宣称新分组一定比旧更差，也不能用方向多样性替代真实ePDMS。联合report_v2_joint已准备该折叠诊断及来源SHA，不增加GPU实验或筛选随机库。

2026-11-12T13:40:14.814435+00:00: 报告附加只读outcomes_v1.py已准备：每库真正accepted之后可用--scope A8/A9独立算固定原Base五噪声<70/70—90/>90组、贡献、选择Base比例及增减数，不新增推理。联合report_v2_joint stage前必须先对完整两scope运行outcomes_v1 --scope all（或各scope分别），它会幂等保留已完成组。最差展示仍按普通TEST，不根据这些分组指标再选库；EC邻居作用不能混成单帧专家因果。

2026-11-12T14:42:34.925914+00:00: C1(2026111601)完整反馈merge首个完成，TEST Oracle90.05493846，低于正式主方法普通91.03649903约.98156；TRAIN Oracle93.70771218，TUNE93.42061104。这仅是该固定库事后上限，普通模型尚未完成，不能提前标它为最终最差展示库。FIRST_COMPLETED_ORACLE_OBSERVATION_V1已按真实反馈SHA保存，不按此调整sampler/预算。C1/C2正式A3已过5分钟step320科学检查；C3actual16已过、正式等待空闲GPU，不锁node。

2026-11-12T15:00:41.772722+00:00: 三随机差分库完整feedback merge均已完成，固定三seed TEST Oracle分别90.05493846、90.158162、90.000686（精确值见analysis/ALL_THREE_ORACLE_ONLY_OBSERVATIONS_V1.json及原COMPLETE）。全部低于主方法普通91.036499；这只是候选质量上限观察，尚非普通完整重训结果，不提前选最终最差展示库，不改sampler/训练预算/配置。继续正常A3/pred/F及完整三集合科学验收。

2026-11-12T15:41:37.152675+00:00: 六个新随机对照的正式F训练增加只读5分钟内容检查，不改任何已提交kernel/config/图：A8/code/scorer_early_watch_v1.py，前台22896/PID1363295/cwd=19stage2，已纳入EXPECTED与工具store（现12活监控）。每库F正式起跑5分钟后检验own feedback／own115434prediction身份、前视／六头／固定v2系数、finite非零梯度及实际16卡分配，写acceptance/cX/EARLY_F_V1；全部6库通过后正常退出（resources/scorer_early_watch_v1/COMPLETE为normal receipt），不是完整模型验收。主方法原F epoch4元数据已核实distributed_world16，和新对照F的实际16实现一致；不要因19批legacyF单卡而误认主方法F也是单卡。

2026-11-12T15:44:39.608471+00:00: 第一套A8 C1已完整普通验收，fullTUNE选E4，TEST88.63844045、ΔILBase+2.33813077、Δ正式主方法−2.39805858，会话配对区间[−3.04219,−1.73535]；TRAIN92.72974435／TUNE92.29490269。不能把随机有增益写成完全无用，也不能在C2/C3尚未完成时提前选最差展示库。尚未运行的report_v2_joint加了按真实ΔBase自动呈现随机方案仍有收益的一句，已确认它不被任何已提交科学任务引用、AST通过；科学kernel/config/采样/预算完全不变。F五分钟只读监控22896在C1提前结束时已即时检查epoch4有限梯度等通过，既符合早完即验收，也不冒充整组scope结束。
