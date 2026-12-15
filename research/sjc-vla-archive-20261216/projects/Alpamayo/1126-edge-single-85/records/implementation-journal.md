# Edge 单轨迹适配交接

[计划](PLAN.md) · [全部冻结版本](VERSIONS.md) · [回退操作](CHECKPOINTS.md) · [当前默认](ACTIVE.json)

- v000 为上轮全量已验收的标准四帧合成前广角。DSW 四例实测切换到新版本后回退，两度逐点匹配归档。v001–v006 检验相机几何和单次扩散噪声；九个档案 v000–v008 均已通过真实 DSW 冒烟。
- v007 是前广角加训练侧有监督残差头；v008 以同一组参数配合第一批原图。训练用 112 个 TRAIN 会话的 16,384 个场景，同场景三个固定种子。8 个独立 TRAIN 会话早停，10 个留作确认。TUNE、NAVTEST 和上述训练会话互斥。
- [拟合证据](work/f001-fit/ACCEPTED.json) 和 [首次 TUNE 配对](records/v007-wide-residual/transfer/ACCEPTED.json) 已验收。v008 的匹配视野在 96 个 TUNE 日志、首种子上 v1 为 87.65、v2 为 86.20。v007 的 32 日志不是同一总体，请只作组内配对。
- 独立三种子确认涉及 768 个端点、108 个日志、10 个会话，加上评分器所需前序共 1,448 次场景输入。首轮评分启动器对路径字符串调用 Path 方法，已保留失败回执；修订 r2 只修复路径解析。各工作节点上执行的模型版本和参数哈希保持一致。采用 [r2 评分器](code/replay_eval_r2.py)、[r2 多卡复核](code/direct_gate_r2.py)，科学收据位于 [确认目录](records/v008-original-residual/confirm768/) 和 [硬件复核目录](records/v008-original-residual/direct/)。
- 选型采用 [冻结程序](code/select_v008.py)。须核实两协议训练侧确认成绩、DSW 三种子实跑一致性及清单隔离后启动全量 NAVTEST。排队的 16 卡按 32 个日志和三个预定种子检验新鲜推理与组合重放的一致性。正式结果须区分 12,146 主场景的官方评分、训练侧确认和单机冒烟。
- 每个版本有独立源码、配置、训练参数（如适用）、清单哈希及运行记录。请用 `python3 -B code/index.py` 刷新版本索引。`python3 -B code/checkpoint.py activate v000-wide --reason '回退至前广角基线'` 可显式切回。

硬件实测永久归档为 [DSW 数值证据](records/v008-original-residual/direct/dsw-measured.json)，3 个不同日志、3 个种子、72 个航点均逐点相同。公共池会为高优先级 GPU 候选预留 CPU，即使所有 GPU 已被占用。在 CPU 分区评分期间，多卡作业的调度门 dsw-parity.json 等待正式评分；完成后由监督脚本释放。实测轨迹和签名独立保留。

[独立确认 PDMS](records/v008-original-residual/confirm768/v1.json) 为 85.4874，[ePDMS](records/v008-original-residual/confirm768/v2.json) 为 85.0636，原视野对照为 70.9532、70.5312。两项提升的会话配对区间下界均大于 9 分。已在测试评分前 [封存 v008 选型](records/v008-original-residual/fulltest/FREEZE.json)，公共队列已接收全量 12 个评分分区和两项聚合。监督脚本 `code/watch_candidate.py` 记录 `work/v008-live.json`，通过后生成全量三策略配对及[正式报告](../doc/work-output/1126-edge-single-85/report.html)。其证据依次为全量 v1/v2 原始配对、comparison.json、真实 16 卡 direct/dlc-parity.json；进程结束或队列完成不能单独代替科学验收。

全量 v008 已正式评分，完整 12,146 × 3 的 PDMS 83.3605、单阶段 ePDMS 83.6931。相对原始输入提升 12.8926、14.3267，相对合成广角提升 6.0019、7.9914。仍距 85 有 1.6395、1.3069 分。[逐种子与路线](records/v008-original-residual/fulltest/comparison.json)。16 卡逐点复核正在排队。按预先登记的扩大训练集方案，已提交 edge85-fit-f002-v1，独立的下一轮权重及对应验证必须另建版本。

v009 已冻结，根哈希 85e0725cc54d51ce5242cfe7228dbf66b1cac5316fc4847289ad7e1b3e8fac82。训练侧独立验证 ADE 从 v008 的 0.650 m 改善到 0.609 m。在新 TUNE 2,048 端点、16 会话、三种子上 v008 与 v009 的 v1 为 86.05 → 87.15，v2 为 86.29 → 87.36。[配对区间](records/v009-original-large/dev2048/PARENT_COMPARISON.json)。另 16 个 TUNE 会话的 3,072 端点复验已入队。监督进程 code/watch_round2.py 更新 work/v009-live.json 与 records/v009-original-large/selection.json。
 
[视觉分支](records/f003-vision/)已经完成 DSW 上冻结 Edge 视觉编码与拟合验证冒烟，源文件和采集清单均已封存。正式任务为 edge85-f003-vision-gate、edge85-f003-vision-development、edge85-f003-visual-fit-v1。当前只提交 TRAIN 与两组 TUNE 视觉数据，尚无该分支测试清单或成绩。

f004 是与 f003 并行的低成本训练增强，仅在训练时镜像，独立于视觉编码。[物理反射核查](records/f004-mirror/reflection.json)、[数据与配方](records/f004-mirror/SOURCE.json)、公共任务 edge85-fit-f004-v1。完成后 code/watch_mirror.py 会封存 v011、进行 DSW 单卡实跑、提交预注册 TUNE 配对。code/watch_visual.py 负责 f003 的生产提取、拟合与 v010 新档。待本轮候选的独立证据齐全，按 PLAN 的共同参照统一选型，封存新测试；v008/f001 的正式得分不因开发备选状态变化。

v009 在上述第二个独立 TUNE 会话组的 v1 和 v2 分别提高 0.2604、0.3464 分，两个配对区间均跨零。[第二组证据](records/v009-original-large/confirm3072/PARENT_COMPARISON.json)。v011 镜像已完成 196,608 条训练样本的拟合、封存及 DSW 单轨迹冒烟，正在第一组 TUNE 配对。v010 编号保留给视觉分支的权重，提取器和拟合配方已封存。code/watch_final_round2.py 根据 [第二轮选型准则](records/round2-cohorts/SELECTION.json) 等待各分支结论，自动冻结一个候选，按完整 NAVTEST 三种子重新计分并在 32 个预定测试日志上执行 16 卡新鲜轨迹复核。最终判断须再审阅实际 scientific receipts、分数和报告，并在目标真正达成后更新研究导航。

v011 在第二轮开发总体相对 v009 的 PDMS / ePDMS 为 −0.76 / −0.70，终止晋级并保留。新训练侧诊断见 records/v009-original-large/dev2048/diagnostics/SUMMARY.json，误差均用观测后的人驾轨迹作离线审计。针对驶出道路场景的横向误差，已提交 f005 前后轴横向损失分支 edge85-fit-f005-v1，完整版本预留 v012。它使用原先 65,536 个不同 TRAIN 场景和相同早停集，单独登记，不参与上一轮已冻结的候选排名。

外部工作已补核 CLAP（arXiv:2605.17284，表 1、§5.1、附录实验设置），确实在 NAVSIM 直接适配了冻结的 Alpamayo-R1.5。42 个困难路段按位置取软提示，3,810 测试帧总体 4 秒 ADE 1.342 → 1.185 m。BridgeSim 的原始 R1 在不同的闭环 NavHard 总体报告 ePDMS 64.69。两项均已补入报告的“外部工作的参考范围”，未将这些数字作为标准 NAVTEST Edge 成绩。

08:45 UTC 所有 4 个有心跳的 DLC 节点由操作方设为 DRAINED，公共池本身为 RUNNING。已查询是否有其他授权 JobId，现有队列和节点控制维持原状。[08:50 现场回执](records/pool-snapshots/20261126-0850-utc.json)。v012 已建立只读存档并通过 DSW 单卡；已完成的 5/6 个开发评分分区为 1,713 个主场景，单独登记 partial-v1-snapshot.json，不参加选型。f006 统一路线条件化拟合已经进入公共队列，预留 v013，取得真实权重后另建完整版本。视觉分支的完整图像 → 单轨迹入口已用调试权重在四个真实 DSW 场景逐点验证，最大绝对差 1.2e-7，见 records/f003-vision/DSW_PIPELINE.json；该回执不含视觉策略成绩。各进程等候具体公共池作业和科学收据自动推进。

用户已明确分配 dlc15cu3grkqd5xb、dlczj2mff063pi2o 两个独立 16 PPU 节点。云端 GetJob、Pod 身份、进程 start ticks/boot、空的任务表、16 设备和接管记录在 records/dedicated。仅正常终止两台空载旧调度进程，以任务包内 code/dedicated_worker.py 使用公共池分配/验收机制，领取 edge85 系列任务。两台已恢复接单，其他节点的控制状态维持原样。v008 的 32 个日志 × 三种子在真实 16 卡上相对归档组合轨迹的最大位置/航向误差均为零，完整正式成绩 83.36 / 83.69 已通过硬件复核，因对 v000 的两版全量配对区间均为正，任务包默认指针已前移到 v008，v000 可回退。f003 的 16 卡抽取也逐点通过 DSW 比对。v014 是与 v009 权重完全相同的合成广角配置，已封存并提交相同 TUNE96 实跑对照。

两台专用节点的容器本地有临时目录 /tmp/alpamayo-edge85-assigned-20261126。后续新提交研究任务的公共队列 required_paths 包含该目录。新运行时既保留公共池 claim/资源预算/结果回执，又按用户给出的两个节点限定可见性。若平台重建已分配 Pod，应先依照 JobId 与 Pod UID 重新核对身份，再补本地标记。已经领取或已登记的旧任务使用各自原始定义，按实际 OWNER/STARTED 核查归属。

在专用节点运行后，v010 的前视训练侧验证 ADE 从其数值父版本 0.609 m 改善到 0.588 m，第一组独立开发 ePDMS/PDMS 均超过 88；第二组与正式测试需分别核对。v012 的训练新增前后轴横向目标，第二组确认相对 v009 的 v1/v2 提升 0.929 / 0.247 分；v013（官方导航指令通道调节）和 v014（同权重广角）独立归档。新增 f007（三视角，v015）与 f008（固定前视 + 物理横向监督，v016）复用冻结视觉特征和同一组 TRAIN 清单，单独进入开发候选。所有新增版本证据按目录隔离。二轮选择仍只包含 v009、v010、v011。code/accept_full.py 负责新全量输出、固定种子、会话隔离、真实 16 卡重放和两项 85 门槛的独立对账。
