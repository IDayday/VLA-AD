# 第22批第二阶段：S0训练反馈与新成本预算

2026-11-16，用户已明确授权使用当前空闲四节点执行本阶段；原两条GRPO长训不中断。六节点、填充、公共worker不改。完整科学要求在父目录PLAN第16节。

## 当前已实际推进

- `stage2_s0_feedback_v1/`是全部新增运行根目录。`code/b21_common_v1.py`的ROOT在本阶段、W在项目根目录；私有复制125个B21原生训练源码，`b13_common.TASKROOT`由native_setup设到本阶段。仅私有`NAVSIM_EXP_ROOT`改到本阶段，原B21／B13源码没有修改。
- 保留G1官方IL、单前视、2386配对、D48/K32/λ1、原生α2／cap、固定32中心方向专家及seed20261027。G1库直接只读复用，未另建、未改方向。
- 新原图准备实际执行TRAIN Base S0一次、TUNE不跑Base，保存`trajectories[...,1,8,3]`；z/mask/aux/scene/ego仍完整。原B21这段混合产生五噪声，无法直接按比例拆成本，所以重跑S0专用前缀；空间85TB足够，新增缓存约450GB。
- DSW8例（4TRAIN/4TUNE）和实际16卡64例前缀数值门均通过。DSW新S0官方Base评分4例通过；真实新S0反馈DSW一场景×33候选与旧G1有限S0参照的轨迹、状态、六项、EC边际与A末端教师全部逐值相同。
- 前缀`b22_s0_prefix_actual16_gate_v1`已COMPLETE；四个正式原图分片及merge已提交，四片5—10分钟科学检查均通过。四个Base S0 CPU分片、场景打包、Base全表邻帧聚合均已排依赖。
- 新S0候选反馈actual16门、四个正式反馈分片及merge均已排队，依赖新Base上下文齐全。实际执行S0完整G5，候选33，正式只TRAIN；Base复用准备期S0结果，教师32k的Base末端另重放一次并计数。反馈shape为`[85813,33,1,6]`与`[85813,33,1]`，绝不复制五份。
- 任务图：`resources/PREFIX_TASK_GRAPH_V1.json`、`BASE_S0_TASK_GRAPH_V1.json`、`BASE_S0_AND_SCENE_ASSEMBLY_TASKS_V1.json`、`TRAIN_S0_FEEDBACK_TASK_GRAPH_V1.json`。公共group=`b22_s0_v1`，ID均`b22_s0_`。测量均`--no-fill`，GPU正式任务独占；不按利用率折扣GPU-h。
- 私有只读监控`b22_s0_monitor_service_v1.py`／`b22_s0_monitor_v1.py`运行，初始PID4185738，实时见`resources/monitor_v1/LIVE.json`。将事件同时写入父批controller_v13的EVENTS，因此原前台合并tail能看到。此版本早检仅前缀；**需要在反馈开始前另建v2补反馈、CPU和训练早检，不改已冻结v1。**

## 冻结与路径注意

已提交任务的`--code`囊括当时本阶段code及私有frozen源码，**不要改它们**。新功能用新文件／新版本。`b22_s0_submit_v1.py`仅最早前缀用；后续用v2（支持extra_files）。默认priority−60、CPU任务按需要−61～−64、actual16门更高；资源动态领取，不绑节点。两个原GRPO仍分别在dlc1840oi3immu3h／dlc1ehrcazodele4持续。

正式反馈：`REPAIR_S0/feedback/v1/K32/formal/cases/<token>/`；新Base只读上下文：`shared_prefix/Base_S0/formal/TRAIN/<token>/`，RAW.pkl只有一个S0记录。`b22_s0_base_merge_v1.py`将自身／前邻EC重算后，与原G1 S0数值核对、要求失败集合仍3926，生成`manifests/CASES_S0_V1.json`。`configs/PHYSICAL_S0_FORMAL_V1.json`及兼容`resources/PHYSICAL_INPUTS_V1.json`提前冻结为将来依赖路径，具体数组／CASE SHA在依赖完成的验收里固定，不重写这两个配置。

worker `b22_s0_metric_v1.py`直接调用冻结官方S0 score，只在有限DSW工程比较中读旧G1 S0；正式仅读新Base S0。旧S1—S4不进F训练。新六项与边际仍为固定原IL Base S0邻帧，不能换成第22批RL当前策略代理奖励；最终普通五噪声必须重算实际策略EC。

## 立即后续

1. 完成A/F／选中G全评价的编排、DSW工程门与独立成本账；将本阶段group与monitor LIVE加入父批私有公共状态包装器的新版本。保留原controller_v13、预算controller_v3及两个GRPO长训，不重启它们。
2. 反馈merge产出32k教师后，比较新旧`teacher_final`全部元素、顺序、库／初始化／训练输入和课程。只有全部训练身份严格相同，才允许复用G1 A及其原始实测训练成本；否则按原DIRECT3四轮原生初始化训练A。不要仅因DSW一例相同就复用A。
3. F**必须新训练**：Nav1初始化，attention＋六头5,800,966参数，TRAIN自然4轮／global64／5364更新；监督公式不改，目标噪声轴只有1，pair_scale须按新S0标签重算。
4. A预测、F E0—E4完整TUNE、选中原G5五噪声及完整EC、TUNE选F、完整TRAIN／TEST。可复用确定身份的旧缓存；不能制作TUNE／TEST全33候选真实反馈作为训练资产。A三步不是原G前缀。
5. 成本优先复用G1原始已实测GT初始／A64加强／2386对收集／构库，原mixed raw/Base5／五噪声反馈／旧F与旧TUNE则替换成新实际成本；A及摘要只有严格身份一致才复用原实测成本。`B21/costs/PER_GROUP_TOTALS.json`和`STAGE_LEDGER.jsonl`可求每项，不能将199.94或125.64除以5。逐项GPU-h与PFLOPs、实际新增执行账、CPU实耗和墙钟重叠均要记录。
6. 在新修复完整E0—E4 TUNE及所有构建成本验收后，**读取新TEST之前**冻结不可变`BUDGET_REFERENCE_S0_V1.json`。之后对四条既有后训练曲线另做`B22-S0COST-*`代表，按成本／步数先冻结资格，再完整TUNE argmax，仍允许首个越界点且无超额百分比cap。
7. 不动原200预算冻结文件。已验收相同权重TEST可精确复用；不同权重补完整TEST，四后训练路线缺TRAIN不阻塞本阶段交付、不自动补TRAIN。新S0修复本身仍要三集合。新B阈值不等待充分GRPO收尾，也不看TEST选B／延长训练。
8. 所有结果并入父批同一正式报告第二阶段，原200预算及充分训练表保留。

## 父批已完成与持续任务

四条原200卡时预算三集合及成本已全部独立验收，入口父批`acceptance/FOUR_BUDGET_ROUTES_DELIVERY_V1.json`。TEST依次SFT NAT86.74934973、SFT BAL87.64388219、GRPO NAT87.90749046、GRPO BAL87.88307511；实际费用202.8379／201.0287／226.4694／214.3494 GPU-h（首个越界规则，不假称精确200）。G1参照91.03018608／199.94007665。

SFT充分课程已结束；两GRPO仍走10轮首次窗口及条件延长，controller_v13与预算lane均正常。前台会话ID以functions存储`b22_current_monitors_service_v1`为准，不恢复旧已退出tail。当前合并tail初始87846、公用状态包装器94515；根函数`b22_foreground_wait_code_v1`可按实时会话重新eval，但需要补本阶段完成事件匹配。

用户要求不中断训练，并要求六节点逐个占卡全生命周期均值最低75目标80。四个空档节点已达到75以上，两个长训节点还没达到；本阶段测量按明确要求禁止填充，其他空档继续公共填充，不虚报利用率、不重置窗口，不主动释放节点。


## 2026-11-16T10:59:37.927980+00:00 S0 threshold and terminal graph

- B_S0 frozen BEFORE TEST: **97.67264294222223 GPU-h**, **2260.901842905101 PFLOPs**. Independent cost/TUNE freeze acceptance: `acceptance/COST_FREEZE_INDEPENDENT_V1.json`.
- F E4 selected by complete TUNE: **93.56743290013254**. A is exact clean G1 reuse with original training + preview costs charged.
- Terminal graphs `resources/FINAL_TRAIN_GRAPH_V1.json` / `FINAL_TEST_GRAPH_V1.json` submitted. TRAIN must use actual chosen-G five-noise outputs via new aggregator, never single-S0 label shortcut.
- Four original courses reselected into `posttraining_S0COST/`: NAT SFT E29/U38889; BAL SFT E12; both GRPO U336. Three exact TEST weights reused, NAT SFT new TEST is queued.
- Third-stage R0 and DSW correctness preparation started in `../stage3_optimized_sft_v1/`; formal optimized SFT NOT started. Native RNG order explicitly preserved. DSW NAT numerical gates pass mb1/2/4; interleaved timing now running.
- Foreground combined event tail session 77917, public wait session 20100. Both private original GRPO courses remain uninterrupted.
