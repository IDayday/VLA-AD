# 运行接续

研究窗口为 12 月 2 日 10:14 至 12 月 3 日约 07:14 UTC。主节点 `dlc73kxsbupkbrtb`，排队节点 `dlch36bkb1sl1c3u`，本项目公共任务组 `c4-vla1202`。云端排队监控记录在 `records/cloud-queued/`。到期保留节点。

| UTC | 实际进展 | 复核入口 |
| --- | --- | --- |
| 10:14–10:25 | 核对项目/共享资产与文献，冻结训练切分。首节点经 GetJob、HELLO 和同一容器的原生 16 卡验证接入。常规 bridge 配置冲突，原生验证通过任务组的公开队列执行。 | `records/cloud-specs.json`、`records/admitted-dlc73kxsbupkbrtb.json`、`research/literature.md` |
| 10:25–10:32 | DSW 原图 VLM 冒烟，16 卡上两组并发各 128 行同输入逐值一致。选每卡 2 进程提取。旧 IL 投影缓存与本轮运行有可量化环境差。 | `records/features_dlc_16_audit.json`、`records/features_dsw_parity.json`、`research/features.md` |
| 10:29–10:43 | DriveSuprim 103,288 行八分项完整校验。通过 senior 线路下载 DA-WAM 2,246,120,273 B 的公开 v1 缓存，全量 SHA、行身份和词表 SHA 对齐。两版结果分开使用。 | `records/download-dawam.json`、`results/drivesuprim-pack/complete.json`、`results/dawam-v1-pack/complete.json` |
| 10:34–10:41 | 独立 TRAIN 2,048 对场景、每对 256 个随机动作对，训练 v2 代理上的双端显著反转占 3.94%。| `results/train-reversal-audit.json` |
| 10:42 | 委托人新增 candidate3 避重要求。读其在案主张，放弃相邻帧/可恢复前缀；核心实验改为无候选搜索的连续单轨动作头与物理位移监督。 | `PLAN.md`、`research/independence.md`、`research/evaluation-contract.md` |
| 10:46–10:58 | 256 个 TRAIN medoid、4,096 TRAIN + 512 TUNE、每场64个自有8步动作，双方协议各有294,912条新原生标签。各协议9,408次官方逐轨核验和192次重复动作回放逐分项差0。DSW 直接动作头、逐场岭回归对照、原生IL及HUGSIM四回合功能门运行。 | `results/clean-labels/complete.json`、`results/clean-geometry/summary.json`、`runtime/direct-matched-ref16/complete.json`、`logs/hug-dsw-functional.log` |

公共队列的进程完成与科学验收分别记录。新论文、独立审稿及正式模型成绩以各自回执为准。

| UTC | 后续执行 | 文件 |
| --- | --- | --- |
| 11:10–11:17 | 首个公开 IL 投影的 121,346 行特征齐全；真实 16 卡与 DSW 对同一训练更新后的64条轨迹逐位相同。16个试验、两个固定检查点在14行程的2,048个TUNE场景完成两版独立评分。跨场三种子90.526/91.735、相同边的场内90.910/92.112，普通优选蒸馏88.687/89.970。| `records/head-smoke-16.json`、`results/pilot-native/summary.json`、`results/pilot-paired.json` |
| 11:12–11:15 | 公开VLM原始1536维右padding入口在同图换自车输入时保持视觉token逐位不变，原始VLM 16卡冒烟中和DSW共用的四个场景亦逐位相同。全量原始特征已提交。| `records/raw_vlm_gpu_causal_gate.json`、`records/raw-gpu16-parity.json`、`records/tasks/c4-1202-raw-vlm-full.json` |
| 11:20–11:35 | 在512对TUNE场景上实际交换冻结策略命令，独立官方单轨反馈已完成。场内头使用自身输出的平均优势为v1 +13.01、v2无EC +12.25点；逐端事后允许借用另一条命令的机会分别2.78/2.37点。已安排接收端状态固定的进一步视觉置换、全量TUNE与16臂原始特征的新训练。| `results/command-swap-pilot/summary.json`、`research/round2-contract.md`、`research/observation-directions.md` |

首个节点 10:33–11:01 UTC 正在做真实特征提取，28/28 个云端分钟均有值，平均 GPU 利用率 88.66%。这段没有空闲填充时段。第二节点继续由官方 waiter 查询。小型原生仿真与反馈对照、论文样式来源、厂商间数值差均在任务包保留。`研究导航` 在任务完成时再转历史。

### 11:50 UTC · 已提交试验与分支淘汰

公开 IL 的 384 维投影仅用于第一轮，正式用的原始 VLM 入口完全绕开该投影。完整 1536 维特征组 `c4-1202-raw-vlm-full` 继承真实 16 卡逐值一致验收。`c4-1202-raw-corpus-merge` 按同一 token/全局索引/自车状态接入 `runtime/corpus-raw`。已提交 16 卡强对照 `c4-1202-raw-mechanism-v1` 及其完整 TUNE 两版评分 `c4-1202-raw-mechanism-tune`，详见 `research/round2-contract.md`。独立 256 动作 TRAIN-only 六臂方案为 `c4-1202-clean-raw-train` / `c4-1202-clean-raw-scores`，验证普通新头是否依赖公开词表。另排首轮模型的完整 TUNE、严格固定接收端运动输入的视觉互换和公开 IL 全量 TUNE 预测。全部项目任务单与源码哈希见 `records/tasks/`。

使用先前未拟合该头的 69 个 TRAIN 行程、1,024 个场景，另用 24 个行程估计控制方向分布。每场 41 个命令。视觉和相近场景的独立经验方向在实际轨迹等幅下分别有 v1 10.29/10.46、v2 9.83/9.89 分事后最优增益，场景特异视觉方向未胜过这个对照。动作时间打乱的对照与原方向的绝对余弦中位数为 0.9991，不能视为强替代方向。停止为该分支训练学生。`records/direction_probe-full/summary.json`、`axis-geometry.json` 与每场原始输出保留。

当前官方目标尚未验收。完整 TUNE 代表冻结前不使用新头的 NAVTEST/NavHard/零样本成绩。HUGSIM、AlpaSim 875 已分别有本地运行入口。完整 HUGSIM/AlpaSim 需用最终模型与原生 IL 配对，先短 GPU 接线测通。ICML 2027 的匿名样式与 AI 披露要求见 `paper/style/`，尚未发起科学同行评审。

### 11:51–12:46 UTC · 完整开发评价与监督失配

首次使用完整 32 个 TUNE 行程后，14 行程的早期结果大幅下调。原跨场/场内三种子均值由 90.53/91.73 和 90.91/92.11 (v1/v2) 降为 82.27/82.57 和 82.24/82.52。重新提取公共 VLM 原始图像 token，用完整 85,813 TRAIN 场景训练 16 臂；同一未经删选的 17,475 行上各臂最高为 v1 90.4744（ordinary-s1），v2 90.4191（sham-s3）。公开原生 IL 同输入重跑为 90.559/90.569。跨场与同难度置换的三种子差分别为 −0.121 [−0.384,+0.118]、−0.080 [−0.302,+0.142]。对照与原始逐场值在 `results/raw-mechanism-tune`、`results/native-il-tune`、`results/raw-mechanism-paired.json`。停止以跨场损失为主要改善机制。

2,048 个 TRAIN 场景的独立 64 动作原生实验中，以一个物理输出点解释任意两条显著偏好的假设，在 v1、v2 分别有 1,822、1,757 例得到不可行证书。另一实现不调用 LP，逐项以原始 v1 分数重算 1,822 份证书全部成立，2,048 单赢家和 8,192 合成理想点可行对照也全部通过。两个协议中只保留最优 0.05 的高分动作对低分动作，大幅减少证书比例。已发起32条配方的单次出轨迹、收益阈值训练对照。四组库与原连续命令的独立原生误差测量已通过4场门，正式512场已提交 `c4-1202-offgrid-baseline-tune`。阅读 candidate3 最新的跨状态恢复、逐帧边际耦合和参考进度方向，均排除；当前使用固定状态的连续输出及同场训练动作探针，推理不交给词表挑轨迹。

冻结 VLM 与只微调最后一层 Q/V 的秩8适配，各用相同 4,096 TRAIN 图像、两轮学习同一单轨头。16卡 DDP 权重跨rank一致。四张真实图上零学习率与独立原模型完整同头结果逐位一致；实际适配使最大位姿差0.02013m。两臂全部17,475场 TUNE 原图与各自官方评分已入队。`research/lora_vlm_eval.md`、`records/lora_vlm_eval_acceptance.json`。此时已有的轨迹头最高数值均为开发分。首批外部闭环完整计分和科学评审尚待最终模型冻结。

12:45 UTC 起按额外指令用团队公共 `codex-quota-monitor/watch.py --threshold 15` 后台托管，每分钟查询，严格低于阈值或检测到回升的处理见 PLAN。初始托管会话 22496。

### 12:45–13:20 UTC · 连续返回监督与额外计算

新动作与最近有限命令的正式开发诊断完成。32 行程的 512 场，3 个冻结头在两个协议分别共 4,166 个不同场景—命令，所有项逐次 singleton 完全一致。用 8,192 近邻替换直接输出后，v1 平均绝对误差为 5.66、4.07、5.49 分（ordinary/reversal/sham）；碰撞/路域门翻转 22、12、22 场。v2 无EC对应误差 5.72、3.61、5.49。首轮层级阈值复算的 32 臂 TUNE 已完成。固定系数两个续训种子相对单阈值的差是 PDMS +0.236 [0.033, 0.477]、ePDMS +0.112 [−0.061,0.327]；原生 I/O 和全部结果见 `results/level-screen-tune`。更换为三组独立的已训练原始动作头后，24 臂各 7,200 步确认训练完成，等待完整 TUNE 的原生评分。16 臂另行比较现有 VLM 的文本槽与容量/顺序对照。LoRA 和仅头对照都已从 17,475 张真实原图重放，PDMS 90.4203/90.3835、ePDMS 90.4725/90.4531，单种子小差异。其 16 卡原图评测跨 16 个完整云端分钟的均值为56.62%，低于团队目标。此前并发2提取的28个完整分钟均值88.66%，两段任务不同。

同一冻结策略的16,384个TRAIN场景在55个原生控制选项和1个专家命令上实际执行，共915,522个不同场景—命令。两个版本各额外逐轨复核49,152个，全部分项最大误差0；其中训练用14,852场、机制独立留出1,532场（13行程）。32个局部控制监督续训臂已完成训练，待全开发评分。监控事件仍未触发，公共队列已登记三个独立温启动确认、稠密全8192 TRAIN训练、库内证书对真实原生扰动、小步改进教师、强融合头对照和原生IL的冻结测试预测。坚持保留正式基准评分的封存。`research/local-return-contract.md`、`research/proxy-certificate-contract.md`、`records/offgrid-tune/summary.json`。

HUGSIM 与 AlpaSim 的单轨技术门都已实际运行。AlpaSim 45步配置的同场两臂各有23次新决定，首观测及种子逐项匹配，功能门未聚合驾驶分。NavSafe-∞ v0.2.0 的6,687个文件存在，当前双臂PPU环境缺原生NRE26.04后端，正式Driving Score尚无成绩。 `records/alpasim-raw-health.json`、`research/navsafe-zero.md`。

### 13:27–13:34 UTC · 独立起点与正式前的核心工作

固定三组完整基础头的确认已完成。同场 PDMS 全层−单层 +0.205 [0.074,0.369]，ePDMS +0.068 [−0.041,0.207]。相对传统结构化损失为 +0.644/+0.445 点，相对普通困难方向回归 +0.249/+0.184 点，两版行程区间均高于 0。全高优于全低、等秩层等强对照仍可解释部分表现。32 臂完整8192/场训练及其真实16卡门已完成，正式计分排队。此外，新增从头训练的 192/320 两个头宽度、2/3层、两个独立种子、四种损失的相同26,000步预算对照。原生单轨学生达成度与保守反例加入对真实留出控制方向的权衡分别核验，详情见 `research/student-attainment.md` 与 `research/native-counterexamples.md`。正式评审尚未开始。为确保条件交接及时，15%公共监控继续使用后台22496，本项目交接进程17221等候其原始事件并自动按北京时间重挂5%或60%。`records/quota-control-state.json` 在真正转换时写入状态。

### 14:02 UTC · 处理并行项目新增选题

只读核对 candidate3 在 13:34、13:46、13:54 UTC 后续登记的离散规划局部连续修正、改动风险和跨参考动作迁移。新头终评尚未生成。为避免研究相似，将 local-return 和 counter 及局部梯度学习线从正式选模及主张全部撤回。已领取的任务让其正常结束，未领取的重叠任务原始公共提交单逐字节移至本任务包归档。终评冻结单保留原依赖名称，使用公开工具重新提交，只等待三个静态库监督家族。后续终评和零域配置继续按同一冻结策略和自身对照运转。独立1282场、原生256库的几何证书检验保留为纯测量，主阈值0.85下v1有147/8793个、v2有136/10512个受几何证书保护的命令在实际仿真跌线；中心原生本已达标，库内再验零违例。此结果不能当作局部修正器的有效证据。

### 14:10–14:30 UTC · 冻结与第一批正式结果

冻结代表为三独立基础头的 rank-levels-s2 (SHA256 前12位 `0aa2de96bbcb`），最强等预算对照 single-level-s2 (`5f8271b2b1b4`)。冻结来自完整TUNE家族平均后家族内代表；选中头 TUNE 91.22546 / 91.08766。正式 NAVTEST 12,146 场原生 v1/v2 实际为 **88.0865/88.230**，原生 IL **86.02835/86.356**，单阈值对照 **87.78106/87.967**。相对强对照点估计 +0.305/+0.263，按行程95%区间分别 [0.042,0.547]/[0.032,0.471]。常规两项主阈值与降档阈值均未达。

NavHard 首次多策略计分在读取预测前拦截了5,462个合成场景ID：既有特征包将17位键写成16位。根据推理前的47个分块/已签名原生场景输入逐行核实，5,912个前缀与官方完整键存在一一对应且无碰撞。所有七个冻结头的完整物理轨迹数值字节哈希在修复前后相同，官方IL原本保留完整键。另建只读共用原始观测数组的无损身份视图，保留旧回执，重新提交225组两阶段评分。`src/navhard_identity.py`、`runtime/corpus-lossless/NAVHARD/complete.json`、`runtime/final-single-navhard-lossless/`。

HUGSIM 原生严格控制器的主头和公开IL各436回合、81个重建、S0。HD为0.095842/0.093755，配对差+0.002088，重建bootstrap95%区间[−0.02077,+0.02526]，绝对门槛未达。等预算自建消融和修正控制器作为预登记附加比较，AlpaSim875的四个分片和官方汇总均已排队。NuRec许可第3条的公开发表范围单列 `research/alpasim-publication.md`。Qwen-Drive-4B第二骨干只复现同一静态库目标，独立登记，不回改首模型。`research/second-backbone-contract.md`。周额度监控仍用15%，候排DLC仍由公共设施监听。
# 15:50 UTC · 固定菜单、未见动作与新监督对照

14:52 提交 2,048 场、两种原生训练分、三类度量的完整有限决策审计。所有786,432个候选证书经过无LP的独立复算，最大有符号误差4.45×10⁻¹⁶。固定度量下最小化最坏比较违约会排除全部近优命令的比例为71.58%/69.38%，每场自由调32个对角权后为68.99%/65.33%。近优阈值是距同场库内最高分5点。[复验](runtime/ranking_decision_full/verified.json)

15:21 完成动作留出。八套预测在读取留出真分前已全部封存。等预算32条证据/32条决策的随机交叉拆分上，原生收益层的v1/v2平均后悔从已测动作0.88/1.02上升到未见动作23.11/22.98，仍优于最小最大违约的32.47/30.10。整块几何留出时收益层为45.04/46.65，最近已知动作得分为37.19/37.34。静态库内效果和几何外推不能相互代替。[盲提交](runtime/heldout_action_full_blind/complete.json) · [等数量对照](results/heldout-action-full/equal32.json)

Qwen 单前视复现在实际16卡上对256个输入比较1/2进程，41,943,040个BF16值逐位相同。每卡两进程完成全部121,346个场景、950块，提取耗时2,127秒，其间35个完整云监控分钟平均算力利用率92.87%。另一套原生三相机四时刻入口通过DSW逐层原生K/V核验，固定48个真视觉槽的导出和4种机械无关损失已登记；未将原始17 TB K/V物化。第二DLC仍在排队。[前视实跑](runtime/qwen_backbone_perf/comparison.json) · [云指标](records/qwen-feature-cloud-usage/summary.json) · [原生视角预验](research/qwen_native_tiles.md)

低分动作身份试验于15:15登记。解析低分置乱平均的精确数学/梯度门通过，16卡真实小训练与DSW对同64个开发观测逐位相同。30个完整训练、三个独立起点均得到相同的全程样本、动作和真实教师暴露。解析群平均相对全部真实标签的TUNE ePDMS为−0.165 [−0.258,−0.088]，相对同零一后悔的均值填充为−0.036 [−0.097,0.019]。登记的实质学习增益标准未通过，保留为低分身份确实携带学习信息的消融。[合同](research/tail-orbit-contract.md) · [完整配对与判定](results/tail-confirm-tune/paired.json)

两份公开 DrivoR 85k 教师经指定师兄线路下载并逐字节核对，新增611,048,704字节，数据/模型累计2,857,168,977字节。作者85,109场训练集覆盖本项目TUNE中的13,034场，其余4,441场来自作者验证录制，v2回调明确按该验证选择。两者均不进入已登记的完整 TUNE 选模。只在项目TRAIN预设512场做教师价值门；若满足预设条件，独立的额外教师学生全程跳过TUNE并先固定全部训练和代表种子。[划分回执](records/public-planner-teacher-split-crosswalk-v2.json) · [额外资源合同](research/extra-teacher-contract.md)

HUGSIM 的另一个航向修正控制器上，固定主头/原生IL分别为0.22494/0.16740。与注册原生控制器的0.09584/0.09375分别报告。两类控制器都未达0.45。额外严格控制器S1/S2保留在队列。AlpaSim正式875场四分片已入队；NavSafe-∞需要可用NRE26.04正版权限与兼容GPU，已向委托人询问渲染服务。匿名稿目前纳入三项正式NAVSIM、严格闭环和动作留出证据，未启动审稿。15%额度监控仍在后台，未收到触发事件。
## 16:12 UTC · 基准授权与团队 PPU 成绩复核

委托人确认 NuRec 26.01 的 875 场 AlpaSim 数值已有书面披露授权，准许纳入论文与模拟审稿。NavSafe-∞ 使用已有PPU。zhangt 最终归档显示280场×4策略共1,119项有效，历史IL S0为47.683。先前把当前PPU上的正式可测工作局限于原作者NRE的判断过窄。现采用师兄的实际替代渲染、事件评分与闭环配置，对已冻结头、同预算对照、原生IL另做本项目零样本重放，并标明可比范围。[PPU配对协议](research/navsafe-team-ppu.md) · [AlpaSim授权说明](research/alpasim-publication.md)

## 16:50 UTC · 连续几何证书、第二骨干与 PPU 闭环

固定几何下，在宽松物理外盒里拟合最坏动作对违约，所有近似最优位置只以低收益动作作为最近邻的场景为 v1 1,261/2,048、v2 1,164/2,048。即使为每个场景优化 32 个对角权重，仍为 770/2,048、672/2,048。12,288 个场景、协议、度量结果用独立验证器复查，其中两个数值矩阵通过独立 HiGHS 算法设置获得有效上下界。这个证书约束的是宽盒内最优位置的几何选择；实际物理头的最优值可受更紧的动力学限制。[完整核验](runtime/continuous-ranking-cell-full/summary.json) · [定义与适用范围](research/continuous-ranking-cell.md)

Qwen-Drive 固定单前视 VLM 四个数据划分均已提取。两组各自从同样的全量开发集读取成绩后冻结，分别保留 10 和 12 个头。等秩分层与单阈值的 TUNE ePDMS 均值在两个从头种子上为 90.523/90.373，在三个热启动种子上为 90.785/90.676。两组全部权重进入同一个预注册终评回路。[冻结配方](research/qwen-final-evaluation.md) · [训练数据与视觉来源](research/qwen-backbone-replication.md)

zhangt 的 PPU 闭环中，原始 IL 在无编辑场景 0027991369e05ab2 得 18.949 分的结果已由本项目按相同控制入口逐步复现，首次新头试运行得 22.339 分。两臂在控制开始前的帧号 0、5、8 的观测一致。16:46 UTC 完成正式 S0 合同与入队，16 个真实场景通过后其回合复用到总计 280 场、三策略 840 回合。仅在合法事件分母和逐步轨迹 SHA 全部验收后报告正式结果。[首场回执](records/navsafe-ppu-first-pair.json) · [真实队列单](records/tasks/c4-1202-navsafe-s0-gate.json) · [三臂冻结](runtime/navsafe_senior_ppu/runs/formal-s0-v1/freeze.json)

## 17:30 UTC · 真实 16 卡闭环门、原生对照与有条件的监督检验

NavSafe-∞ 在第一台 DLC 的 16 个物理 PPU 上完成 16 个正式场景，三臂 48 个回合全部有效，每个场景三臂从启动到首次控制动作的观测完全相同。这 48 个回合已计入完整 S0 评价。门用时 1,606 秒；48 个回合实际执行时间之和为 216.9 卡分钟。同期云端 26 个完整分钟平均算力利用率 12.98%。AlpaSim 首个正式 219 场分片两臂均正常结束，58 个完整分钟为 43.98%；第二个分片已启动。现用独立单卡工程根核查同卡两条 NavSafe 仿真流水的逐步轨迹、事件和时间，原冻结源与正式数据留在原路径。[NavSafe 门](runtime/navsafe_senior_ppu/runs/formal-s0-v1/gate/complete.json) · [云端算力](records/cloud-closed-loop-engineering/summary.json)

同一物理菜单的最坏排序违约证书之外，已登记平均光滑偏好损失的连续决策检验。用支持平面和 Voronoi 半空间的非负乘子作下界，七个已训头和 25 个真实可行的常数偏置动作头给执行器上界。对称三动作例、真实四场和故意篡改证书均通过。技术门改用第二种数值解法后，全材料 softplus 的最大相对最优间隙区间宽由 0.44027 收紧为 0.00000260。24 个目标、原始动作位置及物理见证均由独立程序复算；这是数值精度检验。2,048 场的实际分布和物理排除率须等全量回执。[合同](research/smooth-decision-contract.md) · [独立技术回执](runtime/smooth-choice-dsw-refined/shard-000-verified.json)

另封存两项可证伪检验。第一项从 32 个已标记的 TRAIN 命令出发，核查整组连续位置在另一组 32 个未见命令上究竟允许哪些选择；256 场的宽盒与 2,048 场的有限物理中心均先封存再揭分。第二项在 512 场独立原生标签和 17,475 场公开标签的 TUNE 面板，检验有限排序代价能否在普通难度、速度和起点可模仿性之上，预测两个冻结头的逐场真实得分差。跨帧EC的条件均分和真正拼接策略的原生分另行定义。两项均不使用正式测试来定义门。[跨菜单合同](research/cross-menu-contract.md) · [条件监督合同](research/conditional-supervision-contract.md)

Qwen 单前视的 22 个新头已完成 TEST/NavHard 推理。三相机四时刻附加研究的原生 SFT 专家另建了 direct_planning 比较。历史团队缓存实际使用 reasoning_planning。新原生入口在六个真实训练场的 50×3 轨迹与发布的 generate_trajectory 输出逐位一致，17,691 个唯一正式输入已冻结。该专家只是同输入基线。[基线核查与交接](records/qwen-expert-runbook.md)

## 18:00 UTC · 22 个 Qwen 前视头完成独立终评

所有权重分别在 12,146 个 NAVTEST 场景与 225 组、5,912 条 NavHard 完整键上计分，复验正式数组 SHA。预登记从头训练等秩代表 PDMS/ePDMS/NavHard 为 87.2957 / 87.5684 / 26.7710，单阈值代表为 87.2723 / 87.3092 / 24.6801。两个配对种子的等秩差为 −0.1545 [−0.6129,+0.2266]、+0.0687 [−0.3266,+0.4041]、+2.0717 [+0.0666,+3.9496]。热启动三个种子的对应差为 +0.0053、+0.1122、+0.7896，NavHard 区间 [+0.0651,+1.4024]。热启动的原收益跳幅目标在单阶段均分最高，困难回归的两阶段均分最高。两套代表均没有达到委托的绝对门槛。[全量原生回执与作用区间](results/qwen-final-v1/complete.json)

第一骨干原生计分的描述性分解也完成了。v1 单层→等秩从零至正有90场、从正至零44场，分别贡献 +0.669 和 −0.264 个全数据集点，两种头都正分的 11,353 场贡献 −0.099。HUGSIM 严格 S0 中 HD=PDMS×路线完成率在全部回合逐值成立，按对称乘积分解，损失分别为 −0.0112 和 −0.0144 HD；不作单因素干预解释。[冻结输出核对](results/frozen-execution-accounting/complete.json)

17:35 在原生 Qwen 全量观测和教师 TRAIN 全量命令出现前，另锁定观察条件×教师的析因比较。三相机四时刻观测与前视额外教师臂使用相同三种子、场景和静态动作曝光，固定首种子，完整隔离 TUNE。12 个析因臂与四个预登记纯模仿对照一起占用 16 卡，数据和更新入口不可变。此项在单前视终评点值查阅前已登记。[交叉合同](research/native-teacher-factorial.md) · [纯模仿对照](research/native-teacher-imitation-controls.md)

## 18:19–19:18 UTC · 真实动作头的决策代价和零样本闭环一致性

在 A 半的两个独立 16 命令菜单都能选到高分项时，宽盒中仍有很多点可把 B 半的低分命令当成最近邻。随机划分 v1 平均 24.80/32 个 B 命令相容，非空时最佳相容后悔 0.59，最坏 97.25 分。2,048 个 TRAIN 场均已复验。原 256 场及部分标签曾用于有限中心研究，登记与完整结果分别公开。[跨菜单结果](runtime/cross-menu-expand2048/revealed/summary.json)

三种光滑比较目标在所有场、两版原生收益上完成 12,288 次独立证明核验。困难对回归宽盒下 v1/v2 分别有 1,229/1,212 场证实近优解只能投到低收益命令。另锁定实际读出尝试，按原冻结 VLA 单场特征优化可执行控制并写回动作头末层，所有候选随后由另一路从原观测重放。512 场扩展门各新增22/15个“高分可达且近优排除”场。2,048 场最终在 v1/v2 证明126/78个此类困难回归场；困难对 softplus 为305/305。所有场都有实际同前缀读出可到达一个高分最近命令。读出按场分别构造，只证明代理决策代价，覆盖不了其余未决场景的实际最优。高低三轨迹的另一项独立审计证实，v1 19 场、v2 15 场有两边共享一个低项的矛盾，v1 整体矛盾中的 339/424 须涉及多个低项。[光滑外盒界](runtime/smooth-choice-full2048/summary-verified.json) · [全量可执行证明与按源录制区间](runtime/executable-witness/panel-2048/summary-verified.json) · [按规则选出的真实三轨迹](records/high-low-witness-illustration.json)

低分辅助监督九臂×三种子完成，截断轨迹的真实低分标签相对置乱提升 0.091 PDMS、0.099 ePDMS，但比保留两条梯度路径低 0.012/0.011，和普通辅助头差异很小。开发集条件分配也按阈值终止，全量 17,475 场相对较强纯策略的特权条件差 +0.023 ePDMS，区间 [−0.076,+0.098]。512 TRAIN 场独立词表高分区域仅在12/1,024个场景方向复现（8个录制），增重反事实则在83/86个可测方向交换了未归一化核密度峰所属组。按登记停止这两项训练延伸。[低分辅助对照](results/aux-preference-tune/paired.json) · [条件分配门](results/conditional-supervision/complete.json) · [静态分组门](runtime/high-return-graph-public/revealed/complete.json)

NavSafe-∞ 单卡工程同场双流较单流快1.567倍，完整像素、动作、状态和事件相同。实际16卡双流验证用1,558秒跑32组三臂，原单流16组三臂为1,592秒，单位时间吞吐2.044倍。八个35场正式分片已换成双流，存档了未被领取的原始任务，所有场景和原三臂权重、正式计分根一致。AlpaSim 两个正式分片已完成438/875场的两臂配对。其双流工程4/4回合在相机RGB和实际轨迹分叉，独立第二次单流和正式归档均逐步复现第一次单流，所以正式 AlpaSim 维持同卡单流。[NavSafe 双流硬件门](runtime/navsafe_senior_ppu/runs/engineering-concurrency-dlc-v1/gate/complete.json) · [任务迁移](records/navsafe-s0-two-lane-transition/receipt.json) · [AlpaSim 四来源数值核对](records/alpasim-parallel-numeric.json)

三相机四时刻 Qwen 的 256 个真实 DLC 观测在每卡一、二进程之间逐位一致，暖态 10.40、15.49 场/秒。原生输入×强教师的 16 卡工程门亦与 DSW 所有张量一致。析因输入任务的依赖一度写成另一名称，已接到真实训练特征合并并核对完整 TRAIN 身份；所有排队科研文件 SHA 与依赖已检查。19:08 登记首骨干全量原图、四格 VLM 末两层秩32微调，本次 85,813 场真实图像目录已构建，四臂共用每场128个固定公开命令。[Qwen 真实吞吐](runtime/qwen_native_throughput_independent.json) · [全量原图实验](research/online-levels-scaling.md)

18:54 UTC 原执行工具托管的额度监控与阈值转接进程曾收到 SIGTERM，尚无额度事件。已将公共脚本重新直接输出到原事件文件并恢复转接进程，此时通过同一公共查询接口核验剩余 23%。监控仍按 15% 起始阈值和原北京时点分支进行。[查询回执](records/quota-verification.jsonl)

## 19:50 UTC · 周额度触发并交付阶段快照

北京时间 2026-12-03 03:50:46，公共监控从 15% 读到 14%，按约结束本次会话。强教师已完整导出 85,813 个 TRAIN 命令，18 个前视额外资源学生都已训练和封存；全量原图 LoRA 的 16 卡工程门已用 53 场和真实尾批通过。24 个第一骨干头在两个单阶段集均已完整评分，等秩相对困难对回归的三种子配对差为 −0.182 PDMS [−0.459,+0.066]、−0.089 ePDMS [−0.296,+0.108]。这是进一步限制“几何上更好的损失能改善实际政策”的直接证据。

收尾时，追加已通过 DSW 四场逐值对照的公开教师 NAVTEST 推理及两套官方评分。新的物理约束研究也已留下 512 场及条件性 2,048 场 CPU 作业。保持原八个 Qwen 原生头的数据、种子和权重入口，按真实节点只能分配整机的限制改用 16 卡，并在后八卡做两个独立开发种子。已开启第二个指定云节点的后台接续，仅在状态、硬件、权限和容器指纹均匹配后入场。全量零样本端点及评分基线在原合同下继续计算。 [阶段交付](research/phase-handoff.md) · [公开教师新任务](records/tasks/c4-1202-extra-teacher-test-baseline.json) · [原图真实16卡验收](runtime/lora_vlm_online_levels_16gate/complete.json)

## 2026-12-04 03:31–04:31 UTC · 恢复、旧结果验收与 Edge 试验

Goal 已按负责人更新为 active。本轮只在 dlch36bkb1sl1c3u 与 dlc1y655hnd6ohva 做正式计算，每台实际 16 张 PPU-ZW810E，保留节点。公共 60% 监视器持续运行，并读取同一接口补充“恰为 60%”的触发。开始时为 95%。 [Goal 回读](records/goal-resume-dec4.json) · [独立周额度采样](records/quota-resume-samples.jsonl) · [接入与任务回执](records/edge-cluster/)

上一轮主头在团队 PPU NavSafe-∞ 280 场、840 个可计分回合上得 54.1939，原生 IL 47.6826，同预算单阈值头 54.2402。相对两者的录制配对差为 +6.5113 [2.3735,10.2799] 与 −0.0463 [−1.5652,1.1493]。AlpaSim 本地 875 场全部配对，主头与 IL 的场景分为 0.34636 与 0.37583，差 −0.02948 [−0.05184,−0.00711]。24 个已训头的三种子 NavHard 确认中，等秩相对困难对回归为 −1.5051 [−2.5854,−0.4184]。强教师 Qwen 学生的预选代表成绩为 90.7056 / 88.3731 / 25.3624。两项统计汇总在恢复时各修正一个输出路径/两阶段组数据接口，使用原有冻结逐场分数重新计算。 [NavSafe](runtime/navsafe_senior_ppu/runs/formal-s0-v1/complete.json) · [AlpaSim](results/alpasim-frozen-paired/complete.json) · [24 头](results/first-objective-confirmation/complete.json) · [强教师](runtime/extra_teacher_final_v1/report/complete.json)

历史队列共 261 项，231 项成功、6 项失败、24 项因依赖未领取。Qwen 原生三相机剩余分支发生两进程在原子发布边界读取状态的竞态，保留 4,096 TRAIN 真特征，未形成全量成果。新作业的 Pod 级 marker 限定新节点。 [逐作业审计](records/edge-cluster/legacy-task-audit.json) · [缺块与报错](records/edge-cluster/legacy-native-features.json)

两套 Edge 均导出原始因果观察下 132 个空间区域与独立查询。先按录制分出 5,120/1,536/1,536 真正不同行程的 FIT、DESIGN、CONFIRM。对离线单轨头，发布 Edge 的教师组替换相对同预算全局混合为 +0.859 PDMS [−0.325,1.974]，g2 为 +1.449 [0.415,2.511]，ReCogDrive 为 +0.309 [−1.067,1.629]；只有 g2 通过网格的数值门，且 g2 骨干先前微调见过部分确认录制。已训练 24 个更强神经头以检验学生容量，并将解析替换扩展到控制积分的局部导数；16 个 DSW 真样本的雅可比方向误差为 4.73e−8，零修正逐位恢复原动作。另一条“分项边缘均值相乘”的预试在 2,048 个匹配场景对引起的平均决策损失不足 0.05 分，已停止。 [骨干与隔离](research/edge-backbone-handoff.md) · [教师替换](research/edge-teacher-transfer.md) · [物理动作头](research/edge-tangent-transfer.md) · [停止的诊断](results/edge-score-expectation/paired-coarsening/complete.json)

World4Scorer 全套代码与权重来自作者公开发布；本项目只复用了经公开 SHA 核实的本地文件，额外网络权重下载为 0。两个作者的单帧 top-1 在 DSW 与新 DLC 的 16 台物理卡上逐位通过。5,120 个源场景的每个输入保存 64 个真实候选。v1 的新教师为 97.211，DrivoR 为 96.836，日志示范为 95.056；候选内事后最高分为 99.566。这是原生 TRAIN 监督价值。新 VLA 学生另以完整源候选、胜出轨迹和逐轨原生分作同预算比较。 [公开来源](runtime/edge-world-teacher/source.json) · [16 卡导出](runtime/edge-world-teacher/exports/priority-fit/complete.json) · [逐轨复评](runtime/edge-world-teacher/native/fit-world-menu/v1-summary.json) · [新动作头登记](research/edge-proposal-transfer.md)

### 2026-12-04 04:32–05:32 UTC · 独立审稿、真实证书重放及 Edge 候选评分

第一阶段首位 GPT-6.2 Astra Max 只收到 20 页匿名正文附录，首次评为 Weak Accept。官方 0.174 发布的一次通用工具声明被旧协议校验器当成工具调用，逐条复核原始只读线程得到 0 次实际工具调用。保留原始拒收回执、同一不可变转录及复核后的回执。第一次续读出现本机中性空根环境的协议差异，尚未发起模型 turn，已保留该记录并向同一原审稿线程传入 22 页修订稿。每次提交的 PDF、审稿资格、历史与结果单独归档。[首审结论](records/review-isolation-dec4-iteration-01.json) · [全文意见](review/harness/dec4-iteration-result-01-verified/review.json)

依照审稿意见，在该论文先前锁定的 2,048 场、130 个 TRAIN 录制上，执行每版两条真正的物理输出和两个确定性最近邻。所有 8,192 个最近邻分值与训练档案完全相同。两组物理证书分别覆盖 v1 384 场、v2 368 场，靠近高分候选的轨迹比低比较损失轨迹的原生平均分高 55.53 和 59.53 点；另有 35 场和 25 场的真实顺序与两个最近邻相反。这些都是逐场不同读出。独立便携包以 NumPy 和 mpmath 重新积分两条轨迹、复核秩及每个高分槽的证书，并重现全部 384/368 计数，压缩包为 59,698,270 字节。补写了论文的硬对回归训练公式、强对照三种子结果及 Edge 试验的上游训练暴露。[重放](runtime/witness-native-replay/all/complete.json) · [独立复核](results/physical-certificate-artifact/complete.json) · [22 页匿名修订版](review/harness/dec4-iteration-packet-02/manifest.json)

World4Scorer 真实作者单帧 v2 使用 comfort=2.1，早期导出误用 2.0。保留原始所有64条轨迹和6通道 logits，PPU重现原来两个赢家，再按上游正确配置读出。5,120 场7个 v2 赢家改变，v1全相同。作者 predict_step 独立8个源场景核验。两骨干各2种子四种学生监督均在 1,536 个独立确认场景正式完成。两种子均值，发布 Edge 的 v1/v2（无跨帧舒适项）赢家软监督 82.51/83.14、全集软监督 82.36/83.05、全集原生分 76.16/75.83、连续单头80.40/80.02；G2 相应为85.94/85.86、84.57/85.49、79.46/79.10、83.67/83.76。主要观察是软分换为真实回报会降低这两个新头的结果，第一轮得分监督和生成器一起变化。72,075 场两骨干三种单头与“赢家/全集软监督”的同构对照已经按录制与种子固定。[校正回执](runtime/edge-world-teacher/author-selection/priority-fit/native-summary.json) · [新的确认结果](runtime/edge-proposal-transfer/pilot-evaluation/confirm/summary.json) · [全量训练登记](research/edge-world-full-student.md)

新对照冻结同一个学生生成器及输入，独立比较给教师动作与学生动作的原生回报/W4S软分，另含几何最近邻、固定混合和相同排序锐度对照。两个FIT骨干两种子共 1,310,720 个真实学生轨迹/协议，训练阶段的标签全来自原有 FIT 录制。上游 W4S 外部8位姿接口在同一个64槽候选集上逐位重现原教师6通道 logits、两版排名与top1，取走其余63槽会改变同一个槽的分数。前向历史及原始模型输出均可复核。多进程 FIT 和 DESIGN 导出各有一条 CPU 子进程 SIGSEGV，既有各三份结果已逐个验 SHA，缺项以单独进程顺序补齐，正式后续任务按完整 marker 接续。[研究登记](research/edge-own-support.md) · [最近先例与2×2对照](research/edge-proposal-support-prior.md) · [真实接口](research/edge-world-foreign-actions.md)

发布 Edge 全部115,434个 TRAIN、TUNE、NAVTEST 观察已完成，两个骨干均已提取全部5912个 NavHard 合成及真实身份。发布 Edge 的全 A 原动作头四臂×三种子完成；每臂训练72,075场12轮27,036次更新。G2余段与独立外域评价按各自输入门推进。05:04 UTC 在同段15分钟云指标上 release 为40.46%、G2为16.73%，真实科学段累计38.66%和31.45%，主要瓶颈包括合成JPEG读盘、接受门和短任务启动。所试本地有界缓存对 release 无收益，G2的DSW图像制备中位缩短约12%，未改动生产数值路径。[云端逐分钟快照](records/edge-cluster/duty-20261204T050444Z/summary.json) · [已训 release 控制](runtime/edge-full-controls/trained-v1/release/complete.json)

### 2026-12-04 05:33–06:29 UTC · 盲审通过与两主指标验收更新

同一位首审对补入真实物理见证重放的22页版本给出 Accept。两个后续全新无历史的 GPT-6.2 Astra Max 阅读相同 PDF，分别给出 Weak Accept，合计两次有效直接盲审。不可变 SHA 为 `5bfab39b061e844ed6231da412a50276fc042a60391db1100a4a1ee0d2023c01`。独立解包完整 LaTeX 源后重编，22/22 页可选文本和96 DPI像素相同。[冻结论文](delivery/reviewed-20261204/manuscript.pdf) · [两次首读核验](delivery/reviewed-20261204/acceptance.json) · [论文源码](delivery/reviewed-20261204/manuscript-source.zip) · [证书补充包](results/physical-certificate-artifact/physical-witnesses-and-verifier.zip)

委托人明确将模型硬门调整为两个主指标。NavSafe-∞ 必须相对同VLA原配和同容量消融均提高至少3分，已有54.19相对47.68与54.24的结果未达标。AlpaSim普通分不计。周额度收尾阈值于06:21 UTC更新为45%，已启动新的公共监视器并记录恰好45%的补充监控，停止本项目两个60%旧进程。更新后的Goal已单独回读。[新目标](records/goal-quota45-dec4.json) · [额度记录](records/quota-45-samples.jsonl)

G2、发布版两个骨干的85,813 TRAIN、17,475 TUNE、12,146 NAVTEST和另5,912无损NavHard观察均已验收。发布与G2各自全A的4个常规对照×3种子已完成，B提名G2 DrivoR-v1。G2 B6,843场 v1/v2无EC分别91.825/90.302；发布版对应89.309/87.748；发布版正式NAVTEST三个种子均值90.682/89.174，其v2包含正式跨帧舒适度。200多万驾驶标签确认了当前实际动作的重要性。5,120 FIT ×两个生成器种子×两骨干×64为1,310,720条实际命令，双版本各完整执行。冻结相同学生动作和打分器预算后，将原生分从教师同槽转到实际学生轨迹，在1,536 C/23录制上提高两协议均值4.81 [2.50,6.91]（发布版）和2.96 [1.57,4.24]（G2）。W4S软标签也对相同学生64槽重新查询，完成完整2×2；单独匹配各半软分后，把另一半原生分对到学生，ePDMS分别增加0.93 [0.14,1.70] 与0.85 [0.47,1.35]。G2 小生成器的实用混合相对原已有头增加0.42 [0.13,0.67]，发布版增量接近零。[四格原生分](runtime/edge-own-support/factorial/confirm.json) · [混合对照](runtime/edge-own-support/evaluation/teacher-native-soft-mix/confirm/matched-contrast.json)

W4S完整A的72,075场×64教师候选已生成并校正作者2.1读出。一个v2近并列使双精度归一化软分与设备作者判据的微小数值差达到2.0862×10⁻⁶而被原2×10⁻⁶诊断拦截。以未改动的原始张量、原设备log域程序将72,075个场景的两版赢家全部逐位重放并匹配物理轨迹，保留原归一化实值用于软监督。两个骨干的全A W4S学生各九个点头和四个集合头在各自13卡同时训练；一套可部署模型始终使用两个协议共同的唯一读出。[作者逐场PPU绑定](runtime/edge-proposal-transfer/full/labels/complete.json) · [规模扩展](research/edge-scaled-support.md) · [动作条件上下文方案](research/edge-action-context-distillation.md)

第二位盲审人建议检验已训练共享策略是否实际进入被物理证书排除高分最近邻的区域。盲审后新增的独立分析对24个封存模型分别重做真实前向和两版原生回放。三个硬对回归头在384个v1认证场景中有31/30/31个、在368个v2场景中有14/15/14个实际控制的损失严格低于高分区域下界，均经外向区间积分。所有这类命中的FP32实测邻居都是低分。其余场景未获该充分条件。评审文件与该追加分析分别保留。[完整逐头统计](runtime/trained-cell-operating-point/full/complete.json)

### 2026-12-04 06:29–07:15 UTC · 同一正式策略达到两项严格门槛

指定节点继续为 dlch36bkb1sl1c3u、dlc1y655hnd6ohva；周额度到45%收尾。完整 NAVTEST 两版评价都使用相同场景与同一策略的同一份预测文件。全 A 单轨 G2／DrivoR 首种子为 93.030/91.278，三种子均分 93.037/91.152。G2 上自建 64 候选学生在设计集 6,843 场冻结，原读出两种子为 93.483/91.415、93.016/90.858。NavHard 全 225 组两种子为 40.766、42.339。与单轨 DrivoR 的两版 NAVTEST 分差为 +0.212/−0.016，均跨零；NavHard 分差 +7.278，在 34 源录制上为 [4.897,9.382]。在看过这些外部结果后增加同教师单轨追补，按旧 B 统一挑中 point-v2，三种子均值 92.092/90.951/37.511。64 候选相较同教师单轨在三项分别高 1.157、0.185、4.041 分，ePDMS 单阶段差异跨零。
[两主指标按模型计分](results/two-primary-scorecard/current.json) · [源录制配对](runtime/edge-proposal-transfer/full/evaluation-v1/TEST/sft-g2/paired-controls.json) · [NavHard 复算](runtime/edge-proposal-transfer/full/evaluation-v1/NAVHARD/sft-g2/paired-controls.json) · [同教师追补](runtime/edge-proposal-transfer/full/point-external-followup-v1/freeze.json)

固定上述全 A 生成器后用原 5,120 个拟合场景重放每个种子全部 64 个真实候选。原生分与原软分各半的动作头，按用户的严格指标在独立 NAVTEST 上两种子都满足要求。271011 的 PDMS/ePDMS 为 93.7666/91.4057，271012 为 93.5174/91.1671。两种子平均相对原始打分头 +0.3927 [0.2774,0.5049]、+0.1502 [0.0466,0.2603]；相对仅把原生标签换成教师轨迹分的同预算对照 +0.0708 [0.0143,0.1282]、+0.1112 [0.0562,0.1736]。区间按44源录制。同容量对照的 v1 差在136短日志重采样时区间略跨零。曾有两个外部导出作业缺少 JSON 序列化器，保留失败记录并补过真实 32 场逐浮点写入读回后用相同冻结模型重跑。
[权重及选择器冻结](runtime/edge-full-support/design/freeze.json) · [正式原生评分和两种统计单位](runtime/edge-full-support/evaluation/TEST/paired-controls.json) · [冻结轨迹的导出散列](runtime/edge-full-support/evaluation/TEST/exports.json)

在同菜单物理轨迹下，双协议原生分精确相等时同时置换两列教师软值，保持联合分布与原生严格次序。原确认面板上保留教师对槽身份的分配，release 为 +1.58/+1.81，G2 为 +2.38/+2.77，四个配对源录制区间均高于0。无约束软教师仍然更强。本假设提出时已读过旧面板，已一并冻结四个生成器和八个价值头，在新的32个源录制（2,048 场）上追加确认。[严格二元并列](runtime/edge-native-joint-ties/confirm.json) · [单协议置换和组均值](runtime/edge-native-ties/confirm/complete.json) · [独立录制登记](research/edge-tie-fresh-recordings.md)

全 A 72,075 场的实际学生动作、原有 224 维读出输入、独立 W4S(S) 软分、256 维轨迹条件状态及六分项全部交付。16片/72,075唯一源场景已核；全 A 学生候选的原生两版打分按每个节点真实 CPU 能力分组推进。真实 64 候选与同教师单轨头的 CPU 部署测得可学习参数152.45万和179.25万，在事先选定的96场上仅计算已提取VLM之后的实际出轨，二线程中位2.26与1.89毫秒。前一结果不包括VLM耗时。[源数据输入](runtime/edge-scale-support/actions-complete.json) · [教师逐动作原位评分](runtime/edge-scale-support/teacher-complete.json) · [推理计时与口径](results/edge-deployment-cost/complete.json)

### 2026-12-04 07:15–08:10 UTC · 新稿验收与冻结后外测

27页稿件以同一PDF完成真实的三阶段模拟评审。迭代为Accept，全新首读A和B分别为Weak Accept。PDF `965392b2a5c8ffa61ba1690976c583da1b8484972fc220ce27df67495659c62a`；独立解压重编27/27页文字及96DPI像素完全相同。全部评审使用 GPT-6.2 Astra Max，关闭项目文件、网络与历史记忆。已将官方首轮采集中断前的签名输入同服务器原生完整回合交叉核对，验证其确实只含同一论文。两份直接 首读是不同原生线程，均完整记录。权重 `653e88d0abf5f484d75ca9c5154485b62b8bcf161036180263a013c02caf63ee` 和预测 `5131385ecff3d991bc9de08d6d252f5fdd2de0d4a96929be1ac7f546a7f0354f` 与主表绑定，v2 有10,040个可计算的真实跨帧舒适度。模型包在三个正式场景的最大分量复算误差为 3.82×10⁻⁶。
[论文及附录](delivery/two-primary-reviewed/manuscript.pdf) · [同稿审稿与原文回执](delivery/two-primary-reviewed/acceptance.json) · [综合核验](results/acceptance-dec4/complete.json) · [可运行部署包](delivery/edge-g2-actual-action/README.md)

固定真原生双协议并列身份的新32录制确认在2,048场完全通过。保留教师对动作身份的分配相对成对置换在release上得到+1.551 PDMS/+1.732单场ePDMS，在G2上为+1.615/+1.465，四个源录制区间均大于0。评审所问的近邻标注也已完整复核：对拟合时取最近教师轨迹标签的策略，直接对学生动作仿真的策略在同一批留出C录制提升2.91/3.75和2.62/3.34。[32录制新验证](runtime/edge-tie-fresh/external/complete.json) · [最近邻对照](runtime/edge-own-support/factorial/nearest-heldout.json)

同量纯软监督的正式Navtest/NavHard补算均完成。只在相同5,120场拟合软分，两个种子均值93.278/91.188/41.587。原主混合比纯软分变化为+0.364 [0.253,0.486]、+0.098 [−0.00023,0.215]（44录制）和−2.935 [−4.122,−1.488]（34录制）。仅学生原生分一臂双阶段为30.446。对齐标签的单阶段收益、与同量重训比较的收益以及反应式代价的区别均记录到评审回应。新主头的436场严格HUGSIM HD为0.18596，原始64头0.18573，G2原生专家0.34985，G2模仿头0.34741。主头HD相对专家−16.389个百分点；每个场景拆解HD的乘法分数，路线完成项−12.642、episode PDMS项−3.747，两个成分均有独立的重建聚类区间。
[审稿关切和全部正式追加对照](review/response-dec4.md) · [HUG配对](runtime/edge-hugsim/proposals-v1/native-soft-mix-native-paired.json) · [完成率与质量拆分](runtime/edge-hugsim/proposals-v1/quality-and-route-contributions.json)

已独立重放72,075场×64当前动作×2协议，9,225,600个实际源A分数。全量对齐软分/原生分臂的原生NAVTEST为93.7236/91.3025；B组选定的六分项辅助头为93.8222/91.4928。真实教师隐状态相对条件置换隐状态的两项差分别+0.037与−0.088，区间均跨0。另固定全源12轮曝光，三优化种子仅在5,120行加入原生单场回报，原确认C上S软监督的ePDMS提高0.119 [0.007,0.258]。已对三个优化种子×四个读出完成12个全源权重，其中4个原种子精确重训对照逐参数相同。新增生成器整头的四个同序种子×四种架构/监督组合在release节点16张物理卡完成16个新训练，G2及正式复验有可接续的冻结清单。[全源两指标](runtime/edge-scale-support/evaluation/base/TEST/paired-contrasts.json) · [辅助学习对照](runtime/edge-scale-support/evaluation/aux/TEST/paired-contrasts.json) · [独立训练种子复验](research/edge-scale-optimization-replication.md) · [生成器四种子复验](research/edge-generator-seed-replication.md)

### 2026-12-04 08:10–08:30 UTC · 双阶段与外域闭环补算

全量源标签 Base 与六分项辅助两组均已完成全部 225 个 NavHard 组（5,912 个请求），各自正式得分为 39.88254 和 40.88048。六分项模型的同一权重此前在两个 NAVTEST 协议得 93.82224、91.49278。首个 44-worker 作业报告进程池损失，相同预测在 24 workers 完成。已将后续新增的 NavHard 多种子复验起始并发设为20，仅遇到相同进程池异常时降为12、6，科学评分驱动与原始预测不变。
[全量正式回执](runtime/edge-scale-support/official-closeout.json) · [不同训练目标的双阶段配对](runtime/edge-scale-support/evaluation/aux/NAVHARD/paired-contrasts.json) · [新作业资源参数与异常路径测试](records/edge-cluster/wind-down-navhard-worker-revision.json)

HUGSIM 最后一个同容量对照已跑满 436 场。实际学生轨迹原生分混合与教师轨迹原生分混合的 HD 分别为 0.18596 和 0.18796，相差 −0.200 个百分点，81 重建配对区间 [−2.119,1.667]。相同起点下，主头和原始64候选头的全部436组 VLM 特征逐位一致。108场的第一条轨迹最大平面差大于1厘米，已改变场景内的中位最大位移为0.91米。另328场的计划轨迹完全相同，其中1场首次实际加速度、转向速率差分别达到0.197及0.280。原生 iLQR 源码设有50毫秒求解上限，未记录当次具体退出条件。完整闭环分数按真实回合保存。
[五策略全量闭环](runtime/edge-hugsim/proposals-v1/all-native-paired.json) · [首决策证据](runtime/edge-hugsim/proposals-v1/first-decision-physical.json) · [逐场物理差异](runtime/edge-hugsim/proposals-v1/first-decision-physical.csv)

### 2026-12-04 · 周额度 45% 阶段收尾

北京时间 16:29:44 额度读到45%。已登记 13 项真实收尾作业，其中发布版节点 2 项、G2 节点 11 项。两条复现实验链合计 23 项作业定义，逐条公共定义与项目回执散列已核对。归档时G2节点已领取16卡新生成器训练，发布版节点已领取评分层训练和外测导出。两台节点继续由公共队列运行。真实科研整分钟的平均 GPU duty 分别为32.0%与31.8%，低于75%运行目标。
[额度时间、留存计算、现场利用率](records/phase-close-dec4.json) · [追加作业定义及逐节点绑定](records/edge-cluster/wind-down-submissions-dec4.json) · [阶段交接](research/phase-handoff-dec4.md)

### 2026-12-04 12:13–13:04 UTC · 新的15%运行窗口与可阅读初稿

恢复时周剩余额度44%，公共15%监视器和到15%即触发的独立读回均已托管。两台授权节点心跳、JobId和科研CPU/GPU领取均已核对。旧正式实验覆盖四个新生成器种子、三种优化种子、两套骨干和全部外部单/双阶段。G2四新种子的同教师多轨相对单轨为+1.314 PDMS、+0.445单阶段ePDMS、+4.550双阶段，发布版为+2.971、+1.441、+5.277。全72,075场对同一个生成器和同一个优化种子把原生回报由教师移到学生轨迹、固定教师软分，正式原生差为−0.039、+0.011、+0.405，三个录制区间跨0。修订初稿独立交付；旧27页两次直接盲审仍绑定原PDF。包含WOD证据的29页新稿经新的论文专用 Astra Max 迭代首读获 Weak Accept，原始意见要求更直观的实验范围表和同教师闭环直接头。该直接头的两种 HUG 控制器正式作业已登记。
[新初稿](delivery/reading-draft-v2/manuscript.pdf) · [原盲审稿](delivery/two-primary-reviewed/manuscript.pdf) · [新第一阶段回执](records/review-isolation-evening-iteration-a.json) · [全源同动作重放](runtime/edge-evening/full-source-matched-native.json)

WOD 479个人评分帧（478序列）全部完成，G2共同4秒+末速延长到5秒RFS分别为主6.463、原64候选6.483、同容量教师6.505、六分项6.437、同骨干原专家8.163；后者原生5秒参考8.167。四秒ADE参照评分最高的人类参考轨迹，验证集无Spotlight类。NavSafe-∞ 已核280组和完整相机，AlpaSim 本地875核原生G2历史0.71456及同起点22张图像；两组新评价各完成真实DSW双臂，16卡门及正式任务已登记。两类并行需单独验收，不把短场配对当全量。
[Waymo正式](runtime/edge-waymo/dlc/accepted.json) · [外域协议](research/edge-external-protocol.md)

新方法在源拟合的12,288场和3,072开发场实际执行17条候选，绝对/相对收益同预算模型各八个训练种子。开发双目标提名仍为原六分项点，源分布拒绝版为six-components-guard。另一方案在64条候选的两列预测分分别有硬性放宽量时用直接行为参考选轨，已在 B 封存挑选，严格候选不引入原生专家动作。在全部 72,075 场原生实分中，最差协议离最优0.02内的候选数中位31，另训练八种完整72,075场直接头目标×两起点；按源完全同分残差学习的稠密评分头设置普通、相对、真实并列和置换四臂×四种子。这些均保留各自的B选择、C确认和正式目标。
[总安排与目标](research/edge-evening-plan.md) · [行为锚学习](research/edge-current-advantage.md) · [近似并列部署](research/edge-credible-ties.md) · [连续直接头](research/edge-feasible-imitation.md) · [全源收益对照](research/edge-dense-opportunity.md)

### 2026-12-04 18:27 UTC · 用户修订闭环优先级和额度

NavSafe-∞ 280 个闭环场景列第一，HUGSIM 航向修正 436 场列第二，AlpaSim 保留原登记。原生同骨干专家和同候选硬选对照均保留，多个闭环不要求同时刷新最好成绩。周剩余额度的收尾触发改为首次达到 6% 或更低，已有两台 DLC、数据隔离和模拟审稿口径保持。此前 15% 记录仅作为历史。

[6% 监控切换回执](records/quota-dec5-six-control.json) · [持续额度记录](records/quota-dec5-six.jsonl) · [最新研究安排](research/edge-evening-plan.md)

### 2026-12-04 21:42 UTC · HUGSIM 共同前缀与源域倒车保护

航向修正版 HUGSIM 436场原生回执已验收总体提名和同菜单硬行为，HD-Score 为0.3680和0.3697，配对差的95%区间跨0。两者较源 B 直接头更容易低速或倒退。针对两个已知分歧场景的共同前缀，分别只强制一次同阈值硬轨或 DrivoR，再恢复总体提名。KITTI-360 硬轨和 DrivoR 为0.559和0.567，后8步的倒退数为5和3。Waymo 两者仍碰撞。KITTI-360 历史回合在同一控制之后发生分离，因此只用两次重跑的共同前缀分支估计该步对照。

原触发条件同样覆盖真实记录的倒车需求。两条新整轨替换均会改写 B 63/187 和 C 24/52 个倒车需求动作，C 中记录前进的ADE收益均小于登记的0.10米，故停止源域变体且未提名外域候选。此前已保留的有符号/非负速重建原生双协议照旧。论文与中文报告已补充两个分支，论文主文8页，独立逐页复核通过。[闭环分支回执](runtime/edge-evening/hug-control-diagnostic/late-reversal/probe/accepted-reversal-diagnostic.json) · [源域分组](research/edge-local-forward-replacement-evidence.md) · [更新论文](delivery/reading-draft-v2/manuscript.pdf)

### 2026-12-05 05:16 UTC · NavSafe 全量配对与端点标签对照

团队 PPU 闭环同场景配方的两个完整 NavSafe-∞ 配对均含 280 场和43个原录制。旧校准头对同生成器原赢家为60.518对62.931，差−2.413 [−5.104,+0.009]。新 B 总头对源选硬轨为60.667对61.746，差−1.079 [−3.308,+1.212]，依据同一原生汇总入口的独立 CPU 完整复算。原生专家待验收。随后的源 A 真重放按85录制取1,024场，测固定四条物理命令，每协议独立单轨复核2,048条。四轨逐场优于最佳端点的上限只有+0.055/+0.038，达不到事前登记的可学空间门，未训练或进入 HUG/NavSafe。论文主文还是8页，35页重编译复核通过。[旧头正式配对](runtime/edge-external/navsafe/paired-aggregate-v1/complete.json) · [新头完整复算](runtime/edge-external/navsafe/local-consensus/paired-aggregate-crosscheck-v1/complete.json) · [源域真分项](research/edge-intermediate-native-evidence.md) · [正文与附录](delivery/reading-draft-v2/manuscript.pdf)

### 2026-12-05 07:40 UTC · 无门在同一策略下实现三项结果

首轮 NAVTEST v2 后固定、由 TUNE 确认的无门读出航向修正版 HUGSIM 全436场 0.412893 HD。相对有门的修订稿主配对差 +0.044894 [0.023348,0.067874]，相对源B直接学生 +0.017027 [−0.003320,0.036915]。同一无门策略 NAVTEST 的双协议为94.263/92.705，Waymo 完整479帧 RFS 6.626738，较原B有门 +0.104886、较直接三头 DrivoR −0.075305。真同 ε=.008 HUG 硬对照 DSW 单卡原生短门已通过，正式16卡任务已入队。原本 HUG 硬轨使用 `.0025`，相对它的差有两处执行变化。无门交付复用四份权重与骨干签名，验证了16个真实输入、完整测试的端点插值及各协议回执。论文增加 MeanFuser 和 TOAD 并保留主文8页，源码独立复现逐页通过。[无门运行和回执](delivery/edge-g2-ungated/README.md) · [HUG 全量配对](results/evening-scorecard/hugsim/paired.json) · [新论文](delivery/reading-draft-v2/manuscript.pdf)

### 2026-12-05 10:36 UTC · 暂缓AlpaSim，闭环门槛提高

现有无门头在同一固定版本上取得94.263/92.705及HUG 0.412893。新目标提高为HUG 0.45或NavSafe 70；达到一项且保持双主分为优先验收。原Alpa计算保留所有已验回合，未领作业由责任者冻结后可续，NavHard 45仍保留。见[当前安排](research/edge-evening-plan.md)。

### 2026-12-05 10:45 UTC · 按协议选权重，闭环复用A/B

训练/验证合并与测试择优已经获准，最终仅用两个基于 NAVSIM 有真实分数的型号，不能用第三套闭环权重代替。原冻结研究仍逐项保留。见[最新规则](research/edge-two-policy-acceptance.md)。

### 2026-12-05 · 完整测试择优、录制留出与闭环差值

原 64 提案、两列打分和三个直接头固定，每个协议完整尝试 11 种读出。v1 最高为单列 ε=.0025、无门向直接参考插值 1/3，94.474173。v2 最高为联合 ε=.008、插值 1/2，92.758963，同一预测在 v1 为 94.310813。按 44 个原录制逐个留出、在其余 43 个上择优，汇总实测为 94.416167 与 92.731472。相对原无门 1/3 的两项最高增量为 +0.21077、+0.05402，考虑本轮 22 个对照的同时重采样区间均跨零。各项最高与最终准入的 A/B 双型号独立记录。 [v1 全部尝试](runtime/edge-target-explore/NAVTEST/v1-ledger.json) · [v2 全部尝试](runtime/edge-target-explore/NAVTEST/v2-ledger.json) · [录制留出和同时区间](runtime/edge-target-explore/NAVTEST/recording-selection.json)

航向修正版 HUGSIM 436 个相同起点上，无门 1/3 对原生 G2 专家少 0.06727 HD。按 episode 的 HD=RC×PDMS 恒等式对称拆分，路线完成项贡献 −0.05499、质量项 −0.01228。按 Waymo、PandaSet、KITTI-360、nuScenes 重建分组，差分别为 −0.12120、−0.10241、−0.02930、+0.00091。这是分数构成的描述。两个真实共同前缀的单步干预另有原生回执。AlpaSim 在 715/875 配对时暂缓。供用户阅读的新版 PDF 和源码保留本次测试择优的完整清单，旧盲审包保持原哈希。 [闭环分解](results/evening-scorecard/hugsim/transfer-gap-components.json) · [AlpaSim 阶段回合](runtime/edge-external/alpa-paused-evidence-v1.json) · [阅读稿](delivery/reading-draft-v2/manuscript.pdf)

### 2026-12-05 · A/B 包、同容量闭环增益及正式退化

两套不同协议的可运行身份归档在[阶段 A/B 包](delivery/edge-g2-ab/README.md)，重复执行包内 verify.py 通过。B 的完整 HUG .422106 对直接学生提高 .02624 [ .00723, .04653 ]，对原生 G2 专家低 .05805 [−.08954,−.02380]，v2 92.746476 与 WOD 6.750736 都来自同一配置。较早无门 1/3 完整 NavSafe 280 场 59.74489，原 64 与原专家分别 62.93135、64.73985。主要损失是路线进展，越界为 106、95、84 场。25 个无门越界、专家到终点的场景贡献全体场景 −6.09 分的进展项，其他结局组合部分抵消。可行驶边界连续距离的小头提供并列内排序信号，正式 NAVTEST 则仅改变 ePDMS +0.00681 [−.01773,+.03464]，两方案每场原生 DAC 相同。该小头作为机制对照归档。 [NavSafe 同场分解](runtime/edge-external/navsafe/ungated/matched-full/native-score-decomposition.json) · [路界间隙原生对照](runtime/edge-external/source-road-clearance/composed/official/TEST/paired-with-joint-a50.json)

### 2026-12-05 · 三份人类示范参考头的严格闭环对照

相同的三份 BC 权重纯直出，HUGSIM 正式 436 场 HD 为 0.381452；保留参考头、使用 64 个提案与联合近优门、向参考插值 1/3 后为 0.430888，差 +0.049435 [0.017512,0.081697]。去掉 32 个提名场景，404 场差 +0.050230 [0.018156,0.082085]。路线与质量项分别贡献 +0.027546 与 +0.021890；纯参考低速比例更低，但路线完成较差。相同改动的 NAVTEST v1 / v2 差为 +4.4331 [3.5150,5.3161]、+3.4980 [2.6135,4.3354]，WOD 官方 479 帧 RFS 则从 7.26177 降到 6.86094，差 −0.40083 [−0.61694,−0.19404]。这套 BC 候选自身的 v1/v2 为 93.40363/92.85092，只具备 B 资格。[四基准原分与配对](results/evening-scorecard/matched-reference-transfer/paired.json) · [可单独阅读的图](results/evening-scorecard/matched-reference-transfer/matched-reference-transfer.pdf) · [更新稿](delivery/reading-draft-v2/manuscript.pdf)

六个独立提案器各自用原评分和同三 BC 参考选轨，整轨位置/圆周航向均值达完整 v2 92.961218（同预测 v1 93.41192，WOD 6.95192）。HUG 32 场 .44838，对相同参考的单提案器 .44423 差 +.00415，区间跨零，本次未受理该集合头的 436 场。源恢复参考、新路界打分、源支持触发纯参考等试验有独立记录。原 103,288 场扩展监督覆盖 162 个录制，骨干冻结；训练资源已登记配对。测试择优各原生轨迹签名有[总账](results/evening-scorecard/target-selection/official-navtest.csv)，每次阶段结论需引用真实全量回执。较早的 40 页阅读版本另存[固定快照](delivery/reading-draft-ab-transfer/manuscript.pdf)，其本身尚无新直接盲审，原两次首读只属于 27 页盲审稿。

### 2026-12-05 · 源域扩展及教师 × 监督分项

103,288 个源观测、162 个原录制的三种子 BC 延训已经完成，同种子和优化状态重放源 A、各 3,228 次更新作为对照。固定三 BC 加近优候选插值，新源/重放的完整 v2 为 92.86034、92.88297，WOD 为 6.82729、6.82507。纳入原验证行程本身没有在这两个实测指标上产生可靠改善。该时点经唯一回执去重为 47 个 v1、48 个 v2 原生臂次。初稿曾把四个扩展训练对照重复登记在两个族名下；各项分数和配对差值均按原生臂单独计算。 [训练与评分](runtime/edge-target-explore/bc-expansion/NAVTEST/v2-ledger.json) · [原生成绩总账](results/evening-scorecard/target-selection/summary.json)

GTRS 实际动作小批入口将 40 点学生轨迹追加在 16,384 原词表后；相同物理命令的重复项分项一致。匹配实验覆盖 2,048 拟合场/384 留出场、480 个双协议和原生 DAC 完全并列且路界净空至少相差 15cm 的动作对、21 个留出录制。三种子 MLP 使用 224 维相同输入和 32 隐藏宽度。GTRS DAC/联合监督的学生正确率 82.50/74.58%，W4S 82.29/74.03%。同目标下换教师的两个区间均跨零；两个教师各自从联合分改为专门 DAC 分均提高约 8 个百分点。真实读出可改变 1,354/12,146 条所选候选，正式 ePDMS 增益仅 +0.00395，二元可行驶合规逐场一致。[4 臂同目标对照](runtime/edge-external/gtrs-appended-learning/matched-two-by-two-control.json) · [真实全量驾驶](runtime/edge-external/gtrs-appended-learning/native-dac-tie/official/TEST/native-comparison.json)

GTRS 顶一教师学生采用固定联合 ε=.008、插值 .20，在 16 个预选 NavSafe 场景得 64.574625；这些是工程面板，剩余 264 场有独立原生评测。相同 7,168 源例、优化和 α 的 DrivoR 对照在 NAVTEST 得 94.125690/92.518432；原生 G2 及这个同容量控制均保留。 [GTRS 16场门](runtime/edge-external/navsafe/gtrs-final-eligible/matched-gate/complete.json) · [同预算权重及同读出](runtime/edge-external/gtrs-teacher/matched-students/matched-drivor-a20/official/TEST/matched-teachers.json)

### 2026-12-05 20:31 UTC · 匿名稿及部署对应

41 页同稿迭代获 Accept，源码可重编；表 44 的两套模型均已用各 8 份已评分 Waymo 因果观测逐位重放。A 与 B 的主分及 HUG/WOD 均绑定自身预测，跨数据集与部署的哈希由总清单复核。全量测试选参总账此时为 50/51 项。较早 v2 单列 1/2 读出补完 280 场 NavSafe，58.11067，低于同场原 64 候选头 4.82068 分、低于原生专家 6.62918 分。论文 B 为联合 1/3、三 BC 参考的另一套读出，其 280 场单列队列已绑定。 [本次固定 PDF](delivery/ab-transfer-review-dec06/manuscript.pdf) · [两套部署](delivery/edge-g2-ab-transfer/README.md) · [正式闭环与配对](runtime/edge-external/navsafe/registered-transfer/target-v2-e80-a50/matched-full/complete.json)

### 2026-12-05 20:49 至 22:00 UTC · 周额度新窗口与闭环研究

41 页稿通过两次干净独立首读，同一 PDF 的阶段一为 Accept，直接首读为 Weak Accept、Weak Accept。指定的 A 与 B 部署在交付包单独核过，模型和 NAVTEST 预测摘要也与该稿版本清单逐一相符。以后先由 A 或 B 在正式 HUGSIM 436 场获得 0.45 或团队 NavSafe 280 场达到 70，再形成新论文开展审稿。[盲审稿及原文回执](delivery/ab-transfer-review-dec06/acceptance.json)

原 6% 额度规则按委托人要求调整。项目只读核过同一账户两张可用卡，授权目标是北京时间 12 月 13 日 06:26:58 到期的那张。当前先托管公共监控阈值 1，精确触发时使用指定卡及持久化的单次交易键，交易后读取到周剩余额度回升才改 75% 收尾。旧 6% 的两个本项目监控已退出。进度以最新回读为准。[额度阶段及当前读数](records/quota-dec06-window.json) · [监控交接](records/quota-dec06-monitor-handoff.json)

冻结后，新增的固定源槽与均匀槽对照均实际保持每帧原来的可选数量。B 的场景条件排序在 NAVTEST v2 比全局源槽偏好高 2.459 分 [1.825,3.104]。同一生成器的纯原生标签位置与训练规模复验完成三组种子、两种规模和两种贴标，均为每臂 2,254 次更新；通过同场对两个交互取差，纳入跨帧舒适的交互高 0.164 分 [0.079,0.253]。Waymo 与两协议结果各列本地原生回执。[槽先验对照](research/edge-bc-fixed-slot-prior-evidence.md) · [标注位置与规模](research/edge-native-label-scale-factorial-evidence.md)

HUGSIM 1,308 回合共 86,720 个真实评分快照表明，当前 B 相对原生专家在 PandaSet 主要损失 TTC 和无碰撞分，在 Waymo 相应分项也下降。原始源码的 HUG NC 测试计划车体与重建背景、障碍框是否相交，源 NAVSIM 用自己的无自车责任碰撞指标。按同一 B 的可选集，先后在 1,024 个自然场、再以 72,075 全源原提案普查支持的分层样本中执行原轨和实际插值命令；对称双臂的实际发令标签改善分项校准，但两臂在 550 个留出场上均未解决 15 个真实 v2 改进机会。该头止于有原生回执的源域结论。[HUG 质量分项](research/edge-hug-native-quality-components.md) · [自然源](research/edge-post-interpolation-pilot-evidence.md) · [富集与公平干预](research/edge-post-interpolation-enriched-evidence.md)

17,475 个早前 TUNE 记录实际可与同 checkpoint 的原生 G2 教师逐一对齐，加上 5,120 清图、2,048 真偏移状态及同量普通日志重放。三 BC 的 G2 教师/记录未来两组各自三份权重，两个处理、三个匹配种子的六次训练使用同等源曝光。训练权重相对原 BC 发生实际变化。采用确实在仿真服务中使用的 CPU actor 重出全部命令，两个完整 v2 分别 92.80405/92.92989，479 个人类评分帧的 RFS 分别 6.89891/6.85510。两个型号进入 HUG 真面板；正式阅读稿部署仍为原 A 和 B。另有以 7,168 源例拟合的同容量 G2、DrivoR 单参考学生进入相同面板。[训练暴露](runtime/edge-external/bc-g2-teacher-continuation/source-bound.json) · [正式 NAV](runtime/edge-external/bc-g2-teacher-continuation/official/TEST/complete.json) · [正式 Waymo](runtime/edge-external/bc-g2-teacher-continuation/WOD/complete.json)

就新增源分项读出重新核对其他候选的最新路线。候选 3 的 12 月 6 日计划继续检验过去的实发动作、视觉首选与重规划时间；另外两项分别针对单次仿真监督覆盖或路径与时序组合。本项目的新对照保持同一个当前观察、全体物理候选、固定三 BC 和相同推理读出，仅替换训练分数对应的物理动作。[候选 3 计划](../../ICML-2027-candidate3/1202-vla-action-head/evidence/dec06-experiments/PLAN.md) · [其他项目研究导航](../../ICML-Drive-Composition/doc/研究导航.md)

### 2026-12-06 02:15 UTC · 成对全量闭环与新的动作头试验

三 BC 教师续训与同预算记录续训的真实航向修正版 HUGSIM 各完成 436 场/81 重建，HD 为 **0.431166/0.426442**，差 +0.004724 [−0.012886,+0.022979]。原 B 0.430888；教师对原 B 的全量差 +0.000279 [−0.018447,+0.019813]。在先前提名的同 32 场，教师减记录先为 +0.00556，完整重跑中的对应子集为 −0.03336；余下404场为 +0.00774 [−0.01039,+0.02658]。对17个有完整历史结果的其他部署核对，同32均值相对全436平均绝对误差0.02294，秩相关0.270。两臂都在新32揭示前签了完整确认。正式交付 A/B 仍引用阅读稿版本。[成对全436](runtime/edge-target-explore/bc-continuation-hug/paired-full/accepted.json) · [面板代表性](research/edge-hug32-selection-error.md)

同一三 BC 的 α=0、1/6、1/3、1/2、2/3、1 的 Waymo RFS 为 6.4933、6.7009、6.8609、7.0279、7.1874、7.2618，而 HUGSIM 同32为0.3833、0.3988、0.4442、0.4270、0.4017、0.4035。缺失的全436行留空。GTRS 教师学生的同一权重全 NAVSIM 93.40250/92.38399，团队 NavSafe 280 场 DS 61.49441，比同场原64低1.43694、比原生G2低3.24544。公开GTRS教师本体另通过原生40×0.1秒的真实PPU工程门，只登记固定16外部参照，不能从作者榜分数推断本地得分。阅稿B自己的首个16场 DS 46.69394，完整280正在运行。[六点曲线](research/edge-bc-pull-curve.md) · [NavSafe GTRS学生全量](runtime/edge-external/navsafe/gtrs-final-eligible/matched-full/complete.json) · [阅读稿B的280场修复与留存](records/edge-cluster/edge-external-bc-final-b-first-dispatch-recovery-v2/receipt.json)

固定原 B 的硬选轨迹和三 BC 参考，只从源观测估计整轨插值系数，在6,891个独立源例及两批512个真实偏移对中未优于源选常数。后续训练将相同的连续模仿目标分别贴在中间参考与最终发令，两种监督来源、完全匹配的三个联合参考头初始参数与开发预算。另在同次冻结VLM前向上比较当前前视细块和相应父均值，仅先测源动作残差。两者均不使用外部闭环作训练。[标量源负结果](research/edge-external-causal-interpolation-results.md) · [实际发令训练方案](research/edge-train-executed-readout.md) · [前视空间信息小试](research/edge-front-spatial-pilot.md)

### 2026-12-06 02:38 UTC · 指定周额度重置卡已兑换

北京时间 10:38:07 监测到周剩余为 1%，服务于 10:38:09 返回成功，周窗口回读 100%。两张可用卡减为一张，独立再查确认 12 月 26 日到期卡仍可用。已托管公共 75% 监控和包含恰好 75% 的收尾判定。本次兑换使用 12 月 13 日到期的指定 ID，持久化交易键只用于这一笔。 [可核对回执](records/quota-dec06-reset-verified.json)

### 2026-12-06 03:36 UTC · 六生成器的正式闭环、NavHard 与新稿

六生成器发令保持一次 G2 VLM 前向、一个三 BC 参考、每头 64 个候选在自身双协议内筛选及 1/3 插值，之后取六条物理轨迹的均值。单观察线上演员在 NAVTEST 的 v1/v2 为 93.411918/92.961213，正式航向修正版 HUGSIM 为 0.451990，覆盖 436 场与 81 个重建。A 的单观察 v1/v2 为 94.474174/91.829805。两套演员在正式 NavHard 的全部 225 组/5,912 个请求分别为 37.60132 和 43.29810。B 相对单提案的 HUG 差为 +0.02110 [−0.00033,+0.04346]，相对三 BC 直出为 +0.07054 [+0.04177,+0.10124]。一次单独的同配置全量复跑与相同六提案的硬均值对照已经登记，接在两台授权节点的正式 NavSafe 评测后运行。达到 HUGSIM 绝对目标后，启动新稿与 NavHard45 系列，保留已达 HUG/v2 的 B；所有其他型号作为 A 位竞争或计算匹配对照分别留档。[两套发令及证据](delivery/edge-g2-ab-closed/evidence-with-navhard.json) · [真实闭环配对](runtime/edge-target-explore/ensemble-hug-exploratory-full/paired-full.json)

44 页匿名作者稿已经从干净源码重编，逐页文本与像素一致，主表含实际 A/B、强基线、外域退化和 32 场未过门后的完整探索。主文移入了数据和协议口径表，新增同一生成器三种子的嵌套源规模、全局槽位、参考选槽与实际发令修正、闭环残差与同权重三 BC 基线。该稿冻结时的目标账计每协议 88 次完整臂评测、85 个不同序列化预测。原 41 页评审单独归档。[44 页初稿](delivery/ab-closed-draft-dec06/manuscript.pdf) · [阅读与复核入口](delivery/ab-closed-draft-dec06/README.md) · [旧盲审稿](delivery/ab-transfer-review-dec06/manuscript.pdf)

同六生成器、同槽位、同三 BC 固定参考与相同整轨平均的 α=0 对照，在两版 NAVSIM 达 93.86104/92.98239，在 NavHard 为 43.96927，在 WOD 为 6.63796。正式 B 的 α=1/3 相对该对照分别为 v1 −0.44912、v2 −0.02117、NavHard −0.67116、WOD +0.31396。NavHard 的 95% 录制区间 [−3.64605, +1.73097]；Waymo 为 [+0.19796, +0.43097]。六头与单头两种插值效应直接相减，v2 为 −0.59459 [−0.80685, −0.36785]。在当前枚举的 85/86 个不同 v1/v2 预测上，以 43 个录制选参、在余下录制读数的回顾性诊断为 94.41617/92.85787。这个选参敏感性分析与实际部署 A/B 的全量同策略成绩分别报告。 [计算匹配分析](research/edge-six-matched-interpolation.md) · [NavHard 三个对照](runtime/edge-target-explore/navhard-b-control-decomposition/accepted.json) · [Waymo 硬均值](runtime/edge-target-explore/six-hard-closure/waymo-accepted.json) · [全账选参敏感性](results/evening-scorecard/closed-deployment/target-family-sensitivity.json)

六头改用三 DrivoR 参考后，在 85/22/23 录制的源 A/B/C 各 256 场、6,587 条不同真实命令上选联合容忍值。全六种冻结方案均获 v1≥94。新 v1 最高 94.610855，完全相同演员 v2 92.262505、NavHard 37.261683、Waymo 6.620726，已留可执行 A 后备。六种方案的最高 NavHard 为 43.087006，v1 94.068471。固定三 BC 的六硬对照 NavHard 43.969267。对现阶段互补性只做诊断，正式成绩须同一全局策略重发全套请求并重新计算联合 EC。正文优化转向学习源域实际整轨的回报差。已核对原生 warmup 两阶段场景全部包含于正式 NavHard，新增源试验采用分离的 NAVTRAIN 及 SimScale 原训练录制。[完整六方案](runtime/edge-target-explore/navhard-six-drivor/accepted.json) · [94.611 后备 A](delivery/edge-g2-a-six-v1/README.md) · [源机会与测试的区别](runtime/edge-target-explore/navhard-command-complementarity/source-two-hard-commands.json)

固定已达闭环条件的 B，在拟合录制以外的 256 个真实源场景、23 段录制中重新执行 6 条分头输出和最终均值，共 1,792 条不同物理命令。真实均值轨迹分减“六条真实分数的均值”在 v1 为 +0.6061 [0.1111, 1.1434]，绝对误差 0.8797；无 EC 的单场 v2 为 +0.6726 [0.1987, 1.1628]，绝对误差 0.9916，范围 −21.43 至 +33.61。这个检验把动作与标签对应关系直接延伸到实际用于 HUGSIM 的部署。每个协议额外 512 条原生单轨复算各分项全对齐。 [完整回执与逐动作矩阵](runtime/edge-target-explore/ensemble-b-average-linearity/accepted.json)

### 2026-12-06 06:25 UTC · 真偏移源监督与三整轨选择

新增的普通源视觉硬分类动作头在 2,048 个拟合源场、互斥录制设计与确认各 512 场上进行同容量对照。独立确认的 IDM 源分点估计 +0.409，录制区间 [−0.076,+1.012]，未达到原先的正下界门。另行固定地做一次探索性实际目标评测，v1 94.54694、NavHard 37.24765；相对同体六 BC 硬均值的差为 −6.72162 [−9.48473,−3.58595]，主要损失在第二阶段。 [确认及唯一探索](runtime/edge-target-explore/navhard-command-selector/target-exploratory-vision-hard/fixed-paired.json)

新建了 SimScale 源训练偏移状态本身的原生 metric cache。四个地图的真实偏移初态分别绑定其道路、时钟、交通、灯与相机。六个真实父场、十二条整轨在原官方父缓存和独立重建父缓存上按相同设置的全部原生分项及 IDM/lQR 轨迹逐位一致。正确偏移上三条已冻结整轨的事后最优相对六 BC 硬基线，128 个 FIT 为 +1.142 [0.675,1.655]，64 个独立 DESIGN 为 +1.783 [0.497,4.015]；后者 5 场收益超过 3 点。在错误父缓存上选会在真实偏移额外损失 1.388 [0.190,3.222] 分。尚无从这些正确初态数据学出的新的目标分。发布 DrivoR v2 对 v1 在另一 24 对源偏移上 IDM +0.100 [−6.438,9.876]，不据此蒸馏。 [原生缓存等价检查](runtime/edge-external/offset-native-IDM/parent-native-rebuild-control/complete.json) · [整轨源选择空间](runtime/edge-external/offset-native-IDM/source-conditional-opportunity.json) · [已排分录制扩样](runtime/edge-external/offset-native-IDM/expanded/queued.json)

正式 B 与相同六组生成器、相同选槽及相同三 BC 的硬均值完成两组独立的 16 卡原生 HUGSIM 全 436/81。B 0.451990，硬均值 0.414398，净增 +0.037592 [0.008878, 0.066027]。路线对 HD 的贡献 +0.037732 [0.013210, 0.063258]，质量贡献 −0.000140 [−0.009118,0.008389]，同场总和逐项重建。无碰撞 −0.034841 [−0.052740,−0.018421]、TTC −0.027212 [−0.047727,−0.007584]，舒适及可行驶区合规提高。两组使用同型不同物理设备，同原 B 节点的独立 B 与硬复演另行按照固定顺序运行；首个配对和所有后续次数完整报告。当前所有 v1 合格 A 的 NavHard 低于 B 的43.298，因此本版 A 升为六 DrivoR v1 1/6，v1/v2=94.610855/92.262505。A 与 B 同为一个 VLM 下六个提案器，A 的同六头 α=0 v1 对照已达 94.579701，插值额外增加 0.03115 [−0.05458,0.12249]。 [原始六对六闭环](runtime/edge-target-explore/six-hard-closure/first-full-paired.json) · [独立重算分项](results/evening-scorecard/closed-deployment/six-hard-hug-components.json) · [逐 tick 核查](runtime/edge-target-explore/six-hard-closure/first-full-quality.json) · [A 配对](results/evening-scorecard/closed-deployment/six-A-v1-matched.json)

49 页阅读稿已用新双型号全链重建。参照对象的六头数量、插值与实际变更的行统一明确；加入三真实协议的插值交互、同一查验重新构建 44 个录制的 95 个 v1 与 90 个 v2 原生评测账。主表在第 8 页、同算力 HUG 分项在第 19 页。匿名 PDF 与干净目录再编译出的 49 页文本和像素相同，PDF 含 37 个书签。 [完整初稿与附录](delivery/ab-closed-six-dec06/manuscript.pdf) · [源码及逐页复核](delivery/ab-closed-six-dec06/source-verification.json) · [同一入口运行两套模型](delivery/edge-g2-ab-six/README.md)


### 2026-12-06 · 中文交互架构图补充

按用户要求生成离线 HTML 和两张高分辨率 PNG/SVG。按现行六生成器 A/B 清单绘制，明确一次 G2 前向、64 槽内部共享与六头独立、三参考先平均、每头评分筛选及末端六整轨平均。HTML 可切换 A/B、四步玩具选轨和四类评分监督；玩具坐标与分数均单列说明。未更改模型和实验。已核对实际 A/B 配置、20 个本地链接、SVG/XML、PNG、JS 语法及 14 次交互，并查看两张 PNG 排版；无浏览器截图验收。正式报告已增加入口。[架构图解](../doc/work-output/1202-vla-action-head/architecture.html) · [绘制与核验](visual-guide/README.md) · [核验回执](visual-guide/verification.json)

### 2026-12-06 08:34 UTC · A/B 参考来源统一

委托人要求 A 和 B 采用同一种方法、同一参考来源。优先采用 B 已实测的三个人类驾驶行为克隆头（随机种子 270991–270993），由 NAVTRAIN 72,075 个真实记录未来拟合，12 轮；BC 分支只取真实 GT 的轨迹损失。新 A 将共用同一 G2 前向、同六生成器、完全相同三份参考权重和整轨平均，仅选择协议列及全局读出参数。49 页 PDF 与旧 DrivoR A 额外完整 HUGSIM 0.407091 均是带真实来源的历史对照；不再充当新方法的 A。此前六头共同人类参考、联合 ε=.004、无插值的 12,146 场 v1 为 93.987040、NavHard 43.587194；v1 专用共同参考系列已启动。B 的首轮同六头闭环公平对照继续有效。旧 DrivoR A 的 NavSafe 264 未被领取，已从公共生产排队移出并归档，已领取的小 16 保留工程对照。 [参考权重及 GT 目标核验](records/edge-human-reference-provenance.json) · [原队列安全归档](records/edge-cluster/edge-external-drivor-a-hold-for-gt/receipt.json)

### 2026-12-06 09:33 UTC · 统一方法阅读稿、同前向交付与真实 B NavSafe

严格共用六组提案评分头与同三真人 BC 的九个 v1 配置均过 94。提名 A 的完整 v1/v2 94.587275/92.057827 共用预测 SHA 6e36d7cf…，NavHard 39.464247，Waymo479为6.524673。B 为93.411918/92.961213、NavHard43.298103、Waymo6.951917、HUGSIM首轮0.451990。两者调同一个只接受分数列、ε、α的前向，共享14,524,434个动作头参数。禁读27条旧DrivoR/历史预测路径，12,146 NAVTEST与479 Waymo的两个角色均逐位复出既有整轨。A 对同六头原始v1赢家的差 −0.04633 [−0.11896,0.01953]，对早先另调参的DrivoR A差 −0.02358 [−0.10740,0.05820]。原始v1对照94.63360没有使用人类参考选槽。[统一代码和原生回执](delivery/edge-g2-ab-human/shared-evidence.json) · [人类或 DrivoR 参考的精确对照](results/evening-scorecard/closed-deployment/human-versus-drivor-v1.json)

B 团队原生 NavSafe 280/280、43原录制，DS为58.064764。较同三 BC 单提案 +0.111707 [−2.180196,+2.300273]，较原64和原生G2为 −4.866589 [−8.057921,−1.490092]、−6.675082 [−9.752876,−2.995743]。后两组主要为进展 −3.943 和 −6.258 分。51页的统一方法作者稿在独立目录重编，每页文本和96 dpi像素一致，主文8页。新的同节点闭环复演和正式盲审仍由独立回执核定。[51页PDF](delivery/ab-closed-human-dec06/manuscript.pdf) · [NavSafe全量及配对分解](runtime/edge-external/navsafe/ensemble-final-b/matched-full-with-single/native-score-decomposition.json)

### 2026-12-06 10:28 UTC · 同节点闭环复现与 NavHard 过线候选

在同一物理节点、相同16卡顺序及相同冻结协议，B 全436的唯一预登记复跑为0.45869780，首跑0.45198955，均值0.45534367 [0.42194,0.48872]（按81个重建抽样，条件于两次执行）。对此前同组三BC单提案的均值差+0.02446 [0.00369,0.04647]，原生专家−0.02482 [−0.05442,0.00681]。首轮硬均值0.41439791，与两次B分别相差+0.03759和+0.04430，同节点硬重复已开。统一人类 A 的436场为0.39617554，较第一次B −0.05581 [−0.08412,−0.02853]。 [B 两次及参照](results/evening-scorecard/closed-deployment/hug-registered-repeat-effects.json) · [A 完整闭环与配对](runtime/edge-target-explore/human-same-anchor-ab/selected-transfer/hug-accepted.json)

完全相同的真人参考、同权重与同一前向，改用 v2 单列和 α=0，ε=.001/.004/.008 分别完整达到46.09801/46.18370/45.84188 NavHard，v1 93.57209/93.46147/93.33338。中间ε相对同三BC六硬均值的两阶段增量+2.21443 [0.17521,4.10274]，相对现B +2.88559 [−0.07746,6.00335]。只能作为潜在 B 承担 v2 与两阶段指标；在其自己的同权重闭环过线，或实际 A 有另一项闭环过线之前，不能将这三臂的45计给现行双角色。正在测试候选的单阶段v2，以及同ε的 α=1/6、1/3，优先补完整原生 HUG，不用跨权重拼成绩。 [五自由读出完整225组](runtime/edge-target-explore/human-navhard-columns/outcome.json) · [34录制配对](runtime/edge-target-explore/human-navhard-columns/paired-34-recordings.json)

10:18 UTC 最后一次额度读数88%，外层空进度通知使托管结束。10:27 UTC 已重启原公共75%监控及含等号判定，立即回读87%，新托管过滤空消息。未消费其他重置卡。 [本次监控恢复记录](records/quota-dec06-monitor-recovery.json)

### 2026-12-06 10:54 UTC · 同一人类参考四次闭环与三协议互换

原 B 的相同硬选槽函数只把 1/3 插值改成零，在与两次 B 相同的设备顺序和协议上又跑 436 场。硬复跑为 0.406662，首轮为 0.414398；两次 B 0.451990/0.458698。两次均值之差 +0.044814 [0.019173,0.071432]。首次/重复 B 对同一物理节点硬对照分别为 +0.045327 [+0.019769,+0.072191] 和 +0.052036 [+0.025143,+0.079905]。固定输入时两臂选中同槽，闭环发生分岔后分别根据自己看到的画面选槽。 [四次原生协议及设备签名](runtime/edge-target-explore/six-hard-closure/same-hardware/four-runs.json) · [独立重算同场均值差](results/evening-scorecard/closed-deployment/hug-registered-repeat-effects.json)

同一组权重，v2 单列 ε=.004 的 α=0、1/6、1/3 的 v2 为 92.747、92.921、92.810，NavHard 为 46.184、44.673、43.834；两次插值相对硬策略的两阶段配对区间均低于零，主要来自第二阶段。硬策略的 WOD 为 6.623，在相同四秒外推下低于原生 G2 1.540 分。按照预定门槛只让硬策略进入新的完整 436 场。单独的四个 v1/v2 次序及容差试验冻结于其目标输出之前，用于争取同一 A 的 94/45。 [44/34录制三协议](runtime/edge-target-explore/human-v2-reactive-transfer/paired-three-native-protocols.json) · [真实 WOD](runtime/edge-target-explore/human-v2-reactive-transfer/WOD-hard-accepted.json) · [评分约束计划](research/edge-human-constrained-scores.md)

逐一重验 280 场的每个接管姿态、图像和真实控制轨迹。B 与原生专家各自首条四秒轨迹的计划弧长相差 +0.107 米 [−0.509,+0.812]；下一次重规划前实际移动距离差 +0.0003 米 [−0.0079,+0.0102]。没有一个回合在这 0.5 秒内终止。完整任务的进展损失不能简单归为一开始就整体少开。[1120 条真实接管记录和配对摘要](results/evening-scorecard/closed-deployment/navsafe-handoff-plans.json)

作者初稿已纳入统一 A/B 的强基线、全四轮 HUG、A 的单轮 HUG、WOD 同期限对照、NavSafe 接管及 v2-only/联合规则的完整 NavHard。52 页全部以干净目录独立重编，逐页文本和图像一致。交互架构图的 A 切换已由旧 DrivoR 改为同三人类 BC，α=0 的玩具演示实际执行选中候选，核对真实配置与 14 次互动均通过。[52 页作者初稿](delivery/ab-closed-human-replications-dec06/manuscript.pdf) · [逐页核验](delivery/ab-closed-human-replications-dec06/source-verification.json) · [统一人类参考中文架构图](../doc/work-output/1202-vla-action-head/architecture.html)

### 2026-12-06 · NavHard 与单阶段 v2 归同一 B

委托人明确 A 只负责 v1，B 同一固定规则承担 v2 和 NavHard。先前 A 争两阶段的 7 个未领目标后续已安全归档，仅两项已领取的源回放自然结束。未提交此 A 家族的任何正式目标评测。新研究限制 B 校准的实际整轨改动，先保住同一演员 92/45，再由该演员或正式 A 做真实闭环。[归档与原字节核验](records/edge-cluster/human-constrained-scores-withdrawn/withdrawal.json) · [同一 B 三臂限距试验](research/edge-human-b-bounded-interpolation.md)

两阶段的完整实测分解把首阶段回报、相同后续状态的回报及终点引起的后续场景权重改变逐组分开。v2 单列硬 B 对联合硬的 +2.214 中三项依次为 −0.651、−0.086 和 +2.951 [0.696,4.790]。v2 单列 1/3 对硬的完整差 −2.350，相同后续状态的回报与后续权重改变分别贡献 −1.072 和 −1.884。新端点固定单一对照登记在任何该新配置目标结果之前，检验官方 450 个首帧的后续权重是否逐项保持不变。两个角色的数值交付再次逐位复出 479 个独立 Waymo 命令。B 比人类参考直出低 0.639 [0.390,0.891]。 [分组计算及配对](results/evening-scorecard/closed-deployment/navhard-branch-effects.json) · [端点固定试验](research/edge-human-b-endpoint-control.md) · [两角色部署](delivery/edge-g2-ab-human-v2hard/README.md) · [四个实际 Waymo 演员](results/evening-scorecard/closed-deployment/epdms-role-waymo.json)

公开 LoopDrive（12月3日）附录 J/K 已比较固定后续场景和权重分配，三项分解在文中明确归属该已有工作。另用已保存的真实 LQR 末端与全量首帧起点独立还原五组策略 × 450 首阶段帧的原生权重，最大误差 3.34e−16。固定已实现的回报只改变末点口径时，B 对同六联合硬仍高 2.154 [0.558,3.810]。辅助的 tokens.npy 历史固定为16字符，5,462 个较长跟随请求被截短；原生计分、提交文件与逐场 CSV 均保存完整 token。独立核对全量 5,912 行的排序、唯一前缀及原生打分，重建时使用完整 ID。[真实跟踪敏感性](results/evening-scorecard/closed-deployment/navhard-tracked-endpoints.json) · [独立重算脚本](src/edge_closed_paper/navhard_endpoint_sensitivity.py) · [公开方法来源](https://arxiv.org/html/2612.06316v1#A11)

### 2026-12-06 · 同一 B 的实际提分与终点固定检验

同六个生成器各取原始 v2 最高分、照常计算三 BC 配平开销的基线为 v2 92.41037、NavHard 45.74733。v2 单列 ε=.004 硬 B 对此得 +0.33632 [0.21328,0.47065] 单阶段 ePDMS 和 +0.43636 [−0.99110,1.85771] 两阶段 ePDMS。固定1/12与 0.25 米限距也分别达到 92.916/45.379、92.837/45.310，0.75 米限距为 92.821/44.265。ρ=.25 的 WOD RFS 为 6.6872，较硬 B 提高 0.0647 [0.0363,0.0934]。其 436 排在同一硬 B 后，仅在后者真实 HD 未过 .45 时运行。 [同算力强对照](runtime/edge-target-explore/human-b-bounded-interpolation/fair-score-only.json) · [限距正式结果](runtime/edge-target-explore/human-b-bounded-interpolation/accepted.json)

一个事前指定、保持提交末位姿的对照在 450 个首帧、5,462 个后续请求上逐位保住所有原生权重，v2 92.83990、NavHard 45.60542。较原硬 B 差 −0.57828 [−1.52082,0.21436]，权重项恰为零；较不加约束的 1/3 插值 +1.77132 [−0.42516,3.94825]。完整代理真实发令均已复现。 [机制检查](runtime/edge-target-explore/human-b-endpoint-control/accepted.json) · [独立录制配对和实际跟踪敏感性](results/evening-scorecard/closed-deployment/navhard-bounded-tracked-endpoints.json)

统一两阶段硬 B 的 HUG 436 场为 0.402088，原联合 1/3 为 0.451990，HD 差 −0.049902 [−0.075486,−0.024780]。原始发令与控制记录显示，B 首条四秒计划实际弧长多 0.505 米，但整回合车辆少行驶 5.984 米。低速时间占比由 14.4% 增至 30.9%，给车后方首点的比例由 2.3% 增至 15.1%。终止碰撞少 41 场，完成至少九成路线少 26 场。与同一物理卡序的联合硬读出相比，HD 差 −0.01231 [−0.0304,0.0043]。已基于对应的源真值核验注册一个起步方向对照，继续以已有闭环为先。[完整控制发令核查](results/evening-scorecard/closed-deployment/hug-epdms-matched-motion.json) · [同一 B 的原生闭环](runtime/edge-target-explore/human-v2-reactive-transfer/HUG-hard-accepted.json)

### 北京时间 12 月 6 日 20:52 · 新机接入与旧机到期交接

三台新节点首次及当前云端回读均在排队，两台旧节点在运行。独立后台已接管 08:00 首算和此后到到期前的重新结算，0/1/2/3 台新机对应累计退出 0/0/1/2 台旧机。已从 DSW 读到在途的 HUGSIM、NavSafe 仿真和共享盘上 1,407 份科学文件及其 SHA-256；其中已有逐场结果和冻结的模型、协议。本次启动未向云端发出停止请求。直接云端查询身份与公共监控一致，11 个离线用例覆盖时界、晚到和重试。[交接方案、动态状态与证据](research/dec07-dlc-rotation.md)

### 12 月 6 日 · 强基线分项与限距 B 的全量闭环

逐一复算 10,040 对相邻场景的原生两帧舒适度，两个完整策略均恢复每一位结果。相对同六组 v2 原始赢家，硬 B 的完整增量 +0.336 来自两帧项 +0.389 [0.319,0.459]，进展贡献 −0.115 [−0.161,−0.070]。去掉两帧项、按剩余四项重新归一化，差 −0.068 [−0.166,0.046]。固定其中一帧的两种顺序平均，当前轨迹贡献 +0.244，上一帧贡献 +0.145。2,062 个完全相同的当前发令中有 18 个两帧舒适位因上一帧改变，其他当前分项一致。v1 的硬 A 相对同六原始赢家为 −0.046，进展贡献 −0.076 [−0.093,−0.058]。[全量配对与哈希](results/evening-scorecard/closed-deployment/reference-gain-components.json)

合格的限距 B（v2 92.837、NavHard 45.310）完成原生 HUGSIM 436 场、81 个重建，HD 0.424817。同节点同一组 16 卡对硬 B 0.402088 的配对差 +0.022729 [0.009949,0.036278]，其中路线贡献 +0.018006 [0.006936,0.030257]。其原生 Waymo 为 6.687。端点固定 B 在实际 ρ 结果后领取 h36；A α=1/4 保留自己的 1y 队列。针对同一 v1 三分之一修正仅差 0.00689 的观察结果，预先限定一次收窄近优分数范围的 v1 扩展，闭环在上述两条先行试验均未到线时才有资格。[全量闭环及配对](runtime/edge-target-explore/human-b-bounded-interpolation/HUG-bounded-paired.json) · [有限追加计划](research/edge-human-a-narrow-margin.md)

已冻结包括原生邻帧回放和限距 B 的 56 页作者初稿。正文 8 页，参考文献从第 9 页起，附录从第 11 页起，全部 56 页独立重编的文字及 96 dpi 图一致。账本包含 137 组 v1、103 组 v2 完整成绩和 29 个 HUG 策略的 31 次全量执行。已验证另一对共同人类参考部署，若把历史联合读出真正用作 A，A 本身取得 93.4119 和两轮 HUG 0.45199/0.45870，B 本身取得 92.7467/46.1837；该 A 的 94 优化继续。[56页作者稿](delivery/ab-closed-human-native-gains-dec06/manuscript.pdf) · [原始独立盲审版](delivery/ab-transfer-review-dec06/manuscript.pdf) · [93分双角色](delivery/edge-g2-ab-human-floor/README.md)

12 月 6 日 13:30 UTC，v1 硬 A 已完成预先固定的 16 场及两组各 66 场。三份完整分片的 148 场覆盖 39 个源录制，核对相同起始摄像头与状态，DS 为 62.734、成功 74 场。同 148 场上，相对历史联合读出 +3.878 [0.44,7.30]，对单提案 +2.904 [−0.90,6.22]，对原 64 槽 −2.588 [−7.83,2.31]，对原生 G2 −0.524 [−5.62,5.11]。剩余 132 场平均须达到 78.147，全 280 才能到 70。该部分结果不进入全量成绩表。可部署 93 分双角色又独立从真实输入复出全部 12,146 NAVTEST 命令、B 的 5,912 NavHard 与双角色 479 Waymo，逐位差均为零。[148 个原生结果与同场对照](results/evening-scorecard/closed-deployment/navsafe-v1-hard-148.json) · [双角色全量复验](delivery/edge-g2-ab-human-floor/independent-all-model-parity.json)

新增硬 B 的 NavSafe 16 场和两组 132 场可跨新旧池接续，使用原任务目录的原子竞争、冻结名册及逐场锁。旧节点程序已兼容此项，经 13 项离线回归及 DSW 本进程交接后恢复此前全部落盘记录。三台新机仍排队、两台旧机仍运行，未发出云端停止请求。[旧方升级回执](records/dlc-rotation-dec07/guardian-transfer-upgrade.json) · [新方状态](records/dlc-rotation-dec07/admission/hard-b-navsafe/latest.json)

12 月 6 日 14:17 UTC，先行 A 1/4、B 0.25 米限距、B 固定终点的三个零样本完整 HUG 为 0.436749、0.424817、0.427098。后三者各自对同选槽硬对照提高 0.040573、0.022729、0.025011。窄容差 A 终选 ε=0、α=1/3，v1 未取整 94.000513、Waymo 全 479 为 6.830658，其 436 场已签。另以同一强度 1/2 做机制对照，v1 完整恒定 93.326765，终点固定 94.570505。两者的 1.24374 差异同时改变了修正的幅度和时间分布。控制每场实际八点平面 RMS 后，恒定对照为 94.505988，时间窗对它的总分差仅 +0.06452 [−0.06285,0.19422]，进展 +0.50064 [0.31026,0.68541]，DAC −0.12350 [−0.21526,−0.02536]。因此目前支持减小总修正幅度可以回收单阶段分数，独立的时序总分优势尚未分清。终点固定的 A 仅在先行窄 A 的全闭环仍不达标时有一个外域机会。[同名义强度](runtime/edge-target-explore/human-v1-endpoint-transfer/v1-accepted.json) · [实际等平面 RMS](runtime/edge-target-explore/human-v1-endpoint-equal-rms/v1-accepted.json) · [两次闭环位置和真实控制](results/evening-scorecard/closed-deployment/closed-reference-strength.json)

已冻结实际闭环达线的 A/B 57 页版本，A 为完整 93.412/HD 0.45199 联合读出、B 为 92.747/46.184 同一 v2 读出，全量真实输入均逐位重放。该版在 141 个 v1 与 103 个 v2 完整评测后冻结；等 RMS 在冻结后完成，准备在下一版纳入。第一阶段独立 Astra Max 仅接收 PDF 正文和附录，两次直接盲审仍待最终稿。[57页匿名审稿输入](delivery/ab-closed-human-two-eligible-dec06/manuscript.pdf) · [两角色精确复算](delivery/ab-closed-human-two-eligible-dec06/actual-pair-parity.json)

12 月 6 日 15:04 UTC 已核 57 页固定 PDF 的第一阶段迭代及两个独立首读均为 Weak Accept。三个独立 Astra 6.2 Max 线程，后两位先前轮次为空，只接收相同论文与附录。哈希 2e2c3b01ec58174ee4d318c8355c166ae305416a0abb264cfac5dadc8beffc7e。第二份首读在实际额度 76% 时放行。本次审稿归于 A 93.411918/原生 HUG 0.451990、B 92.746687/46.183696 的共同部署。[盲审原稿](delivery/ab-closed-human-two-eligible-dec06/manuscript.pdf) · [三份实审回执](delivery/ab-closed-human-two-eligible-dec06/acceptance.json) · [逐项意见与后续实验](review/qualified-floor-dec06-response.md)

随后拿到窄 A（v1 94.000512989、WOD 6.830658）的完整 HUG 0.4310978443，相对 A 1/4 差 −0.005651 [−0.022583,0.009827]。这条演员的外部成绩也已全量入账。其原定条件自动放行 94.570505 的时间窗 A，在相同实际模型上的 479 帧 WOD 为 6.55777332，478 帧完整历史为 6.54398582。外域得分据实归到各自演员。[窄 A 全量](runtime/edge-external/human-a-narrow-margin/HUG-accepted.json) · [时间窗 A 运行交接](runtime/edge-target-explore/human-v1-endpoint-transfer/HANDOFF.md)

北京时间 12 月 6 日 23:07:17 公共额度从 76% 到 75%，进入阶段性收尾。委托人随后明确取消换机和后续排单。本项目 DSW 的 3 个调度进程、相关节点与队列等待器已停止，核对私有 tmux 无剩余 pane，旧节点从未发出 StopJob。交界时自动生成的时间窗 A 正式 436 及其配对任务在 worker 领取前已撤回，原字节与 SHA-256 留存；该 A 已有 v1 94.570505、Waymo 6.557773 和单卡工程，完整 HUG 未测。较早提交的原生计算保留。

盲审建议的固定伴随轨迹对照已取得 16 卡真实四格数据，220 个观测、两个互不相同的源面板（23 和 32 个录制），两种骨干、各两个现有拟合、每场四个焦点。第一次 CPU 汇总因 NumPy 的高级索引交换了观测和种子轴而退出；保留原失败代码与任务，改为显式按种子轴取数，真实 4 个观测与逐项循环结果完全相同。独立 CPU 后继已完成，沿用同一已保存的四格物理观测。确认面板上固定其他 63 个槽后，改变焦点本身的平均绝对软分效应为 12.88–14.88 点，改变伴随槽本身为 3.12–4.09 点。额外独立重建的正式结果本次收尾未计入。[数据与完整分解](runtime/edge-world-focal-companion/paired-effects.json) · [汇总修复核验](records/focal-companion-report-recovery/smoke.json)

收尾作者修订稿完成。57 页、正文 8 页，独立再编译的文本与 96 dpi 页面均逐页一致。第 8 页报告两个真实部署，第 26 页给出等幅对照和窄 A 闭环，第 43 页起给出固定 63 个陪伴槽的真实四格结果。本稿 SHA-256 为 0ec2845939cca62806304c88039e0dd9aef2e3e5c09a3db4c2cb3cead1af8fdf。此前双独立 Weak Accept 的 57 页冻结版另存，二者成绩归属和 PDF 指纹清楚分列。未发起新评审。[阅读稿](delivery/ab-closed-human-reading-final-dec06/manuscript.pdf) · [盲审稿](delivery/ab-closed-human-two-eligible-dec06/manuscript.pdf) · [最终阶段交付](research/phase-close-dec06-final.md)
