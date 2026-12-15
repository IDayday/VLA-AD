# 第16批S2-45/A9：不限制人数的随机分组

正式基准IL/v2 D48/K32/λ1/seed20261027，TEST91.036499。同2386正确GT配对、同D48，只每样本独立等概率随机标签，不匹配原组人数。三构库seed2026111601/02/03，实际人数范围58—92、60—96、53—94，不调采样分布来追求低分。固定centroid_D0均值方向偏置，alpha2/cap2D0，无MLP；空组若发生保留Base槽，不拒绝或再抽。

- 三库冻结LIBRARIES_V1，匹配配置MODELS_V1，DSW真实G33候选×5noise均通过。
- TASK_GRAPH_V1已提交90任务；prefix b16_rgroup_free_，group b16_random_group_free_v1；GPU正式1/CPU0，短feedback实际16门GPU0，队列非抢占不动在途。
- controller_v1前台35590（从A8最终v4复用机制，DSW batch2/正式global32），PID见统一EXPECTED；公共三前缀observer31137，所有GPU正式通过公共池。
- 构库CPU成本CONSTRUCTION_COST_V1完整记录；ownA3/F的DSW、16卡门、全课程、预测、完整三集合及rank资源记录均依赖齐再出队。
- finalize_numeric_v1等待全90项COMPLETE后独立验证并输出FULL_WORKFLOW_COMPLETE；最差展示规则为完整普通TEST最低，tiesseed小，同库全部指标一并展示。所有三库原数据保留。
- 本组与A8随机配对差分应统一整合入原第16批综合报告，正文各自最差、折叠保留全部，不把极端差值当平均优势或训练seed稳定性。A8旧report_v1草案不要直接promotion，需新联合report_v2。
- 最新资源方针：科研优先，空档及最终填充持续；主动释放仍各节点全占卡均值>=75，不因预计达不到而提前释放；自然72h到期则保留所有进度并如实报未达节点。两个新增scope都为releaseguard必需依赖；当前release v4前台3657。

2026-11-12T09:42:29.530899+00:00
最新联合交付规则：用户要求A8与A9各从三预先构库seed中取【普通TEST最低】展示；同库TRAIN/TUNE/TEST/Oracle/成本/区间一并展示，tiesseed小，全部六库原结果折叠保留。不承诺或人为保证差分/分组更差，不为坏结果重抽／改分布／删记录。共同正式基准91.036499不是E1。
最终文档只使用A8/code/report_v2_joint.py stage→真正view_image新图→A8/acceptance/VISUAL_REVIEW_V2→promote；要求两scope FULL及全部180公共任务完整。它将两项统一插入原第16批综合报告的前端研究部分，保存旧报告逐字备份，并验证移除新增section/nav后原字节完全相同。不要执行旧A8 report_v1的stage/promote，它尚未执行且仅是已被展示要求替换的草案。

当前统一前台：公共31137/b19_observe_v5_random_frontends（含b19_s2_/b16_rdiff_/b16_rgroup_free_，一分钟一次公共快照）；A8 controller41623/v4（DSW batch2 only、正式global32/16、重启复用已有early接受）；A9 controller35590/v1（机制同A8v4）；deadline55500（只时钟和进度快照，-2h/-30m/-5m/0唤醒，不停止任务或节点）；release3657/v4（读全部ADDITIONAL_RELEASE_DEPENDENCY_*，同时等A8+A9+19batch完整且本节点full-lifecycle>=75.05）；其余store原监控。全部11条EXPECTED与工具store已更。

最新资源授权V6：科研优先；用户已答复72h容量问题：到期保留progress并如实报under75，不再追加节点。本句随后又明确：**任何主动StopJob仍必须该节点平均>=75**，不能因为预计达不到而提前释放！无科研GPU空档和最终填充持续到75或云实例自然到期。绝不把前一句理解成允许主动under75释放。自然到期时完整报告如缺结果须保留未完成并如实交接，不伪造全部完成或75达标。当前六节点保守约2026-11-13 00:49—00:52 UTC到期（北京时间08:49—08:52）。

2026-11-12T09:49:14.273182+00:00: 三随机自由分组库的实际16卡反馈门已全通过（公共事件09:44—09:45UTC）；无任何正式模型成绩提前完成，prediction/A3仍WAITING_DEPENDENCY，所有实际result文件未生成。桥中过长初始事件输出曾截断，已把展示completed列表限制最近12项并保留总数，完整原始EVENTS不改。统一health最新issues=[]。

2026-11-12T09:50:34.178704+00:00: 正式文档编号澄清：A8随机配对差分=S2-46，A9自由人数随机分组=S2-47。早期标题S2-44/45与已有条件训练模型S244/S245容易混淆，现仅修正文档编号，旧PLAN备份在A8/provenance，所有已提交task ID、代码、配置和科学资产保持不变。后续仍按A8/A9任务名识别，不与posttraining S244/245串用。

2026-11-12T09:58:52.798002+00:00: 追加纯CPU只读构造诊断已完成（A8/analysis/FRONTEND_GEOMETRY_DIAGNOSTICS_V2，10库含main/旧匹配3/A8三/A9三；V1数值全同但“未读评分”字面过强，V2明确未加载轨迹／评分数组、未按评分选库）。A9与主分组ARI约0，D48逐位相同；最终固定偏置两两余弦中位main .001，旧随机组约.55—.59，A9约.55—.62，A8约−.018。说明旧新随机分组都已打乱且均值方向更相似，不能预先宣称新分组一定比旧更差，也不能用方向多样性替代真实ePDMS。联合report_v2_joint已准备该折叠诊断及来源SHA，不增加GPU实验或筛选随机库。
