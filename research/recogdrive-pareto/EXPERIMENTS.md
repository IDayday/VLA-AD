# ReCogDrive 实验记录

[原研究综述](README.md) · [初始模型与复现环境](docs/reproduction.md)

| 日期 | 实验和开发代码 | 数据与范围 | 结论 |
|---|---|---|---|
| 2026-12-29 | [R39 端到端多解 SFT 与分层 RL 重设计](noisemap39-rebuild/README.md) · [数据证据](noisemap39-results/semantic-evidence.json) | 复用 SJC Alpamayo 2 Edge；全量候选/跟踪证据复算、可训练视觉语言与原生 flow 专家适配 | CPU 旧库证据复算已完成；10 Hz 状态与原生控制复测运行中；全主干 20 轮 SFT 已持久化排队，RL 接入继续，无新模型成绩。 |
| 2026-12-27 | [第 32 轮 DIAL 方案](noisemap32-dial/README.md) · [执行单](noisemap32-dial/SERVER_CODEX.md) · [六组训练](noisemap32-dial/train32.py) · [参考文献](noisemap32-dial/DIAL_ICML_2027.bib) | D0-200 上每场景 8×2 在线反馈，A–F 六组并行排队。单轨、联合兑现、改选与保留分别计数 | 已提供研究方案、算法与执行入口，服务器实测待提交。 |
| 2026-12-27 | [第 31 轮研究方案](noisemap31-conditional-choice/README.md) · [训练与蒸馏](noisemap31-conditional-choice/TRAINING.md) · [约束变化任务](noisemap31-conditional-choice/PAIRS.md) · [执行单](noisemap31-conditional-choice/SERVER_CODEX.md) | 复用 oracle26、P1、VLM 特征与第 200 轮参照。直接择优单轨与分层多解对照，真实日志及同源条件变化评测，蒸馏到单轨学生 | 预先固定 O2 强基线、I2 对 M1 的受阻事件成功率与稳定性保护。三组新实验待执行。 |
| 2026-12-27 | [第 30 轮研究判断](noisemap30-native-choice/README.md) · [执行单](noisemap30-native-choice/SERVER_CODEX.md) · [固定参数](noisemap30-native-choice/protocol.json) | f3def11 的原生请求与跨帧结果，计划复用第 200 轮执行器和缓存 | 选择 GT 类的特权参照比 D0 原生高 8.06 分。保留逐帧执行类仍获得 89.47% 的额外联合收益。先做 C/D0 交叉替换，再以 GT 头为基线检验多解纠偏和后备选择。新实验待执行。 |
| 2026-12-27 | [两项缓存诊断运行记录](noisemap29-native-results/README.md) · [native](noisemap29-native-results/native.json) · [ties](noisemap29-native-results/ties.json) | D0-200 的 48 键归档及 oracle26 跨帧缓存 | 仅归档原始汇总，未作分析。 |
| 2026-12-26 | [课题一从可控生成到自主决策](noisemap29-native-intent/README.md) · [两项只读诊断](noisemap29-native-intent/SERVER_CODEX.md) | ddb1a9f 模型结果与 ef8f8cc 候选库分列，复算原生头和标签，新增缓存诊断 | 82.12% 训练帧有多个等权见证类。先区分可调用性与默认选择，再检验跨帧调整是否需要切换意图。尚无新模型成绩。 |
| 2026-12-26 | [多轨迹监督上限](oracle26/README.md) · [复核](oracle26/REPRODUCE.md) | 八类轨迹库 103,288 帧，按日志片段联合选轨，比较同帧筛选损失 | 完整库 PDMS 98.5050，单阶段 EPDMS 96.8764，两项分别取优。固定逐帧 PDMS 上限后 EPDMS 93.9599。 |
| 2026-12-22 | [单轨提分与长程强化学习](noisemap28-research/README.md) · [执行单](noisemap28-research/SERVER_CODEX.md) | ddb1a9f 复算、两组监督路由、固定池复评、旧策略诊断及六组在线训练入口 | 三键重复兑现相对均值 S −0.03，WS +7.88，依赖当前场景真值。旧 P4 对 Top-3 新键 +0.08。下一轮以真实单轨、20 轮后段及旧好解保留验证。新训练待执行。 |
| 2026-12-21 | [课题一单轨路由和执行](noisemap27-intent-results/README.md) · [单轨实测](noisemap27-intent-results/delivery.md) · [课题二反馈预算](noisemap27-intent-results/budget.md) | 3 组路由、2 组适配器、30,720 次单轨生成，课题二新增 524,288 次训练表评分，单种子 | 六新键旧 V 比原生 D0 高 6.59 分，新路由未超越。课题二定向探索 81.99，Top-3 为 81.91，降低梯度方差未带来稳定领先。 |
| 2026-12-21 | [选轨瓶颈与单次意图策略](noisemap27-intent-policy/README.md) · [服务器执行单](noisemap27-intent-policy/SERVER_CODEX.md) · [复算](noisemap27-intent-policy/evidence27.json) | 复核视觉评分和 48 键单轨参考，新增三组同预算路由及配对执行训练 | 当前前视在旧池净增 0.21，区间跨零。保留 Dense4096，先验证好请求的可重复性和单次生成。新策略待实测 |
| 2026-12-21 | [D0 视觉单种子主实验与开发复验](noisemap26-visual-results/README.md) · [六组主实验](noisemap26-visual-results/dense.md) | 32,768 场训练、1,646 帧内验证、256 帧旧开发池。固定八类共 16 条，种子 19 | 当前帧组内验证 91.53，开发 89.02（+0.21），历史组开发 88.84。TTC 判对改善，F、W、WS 下降，保留 Dense4096。 |
| 2026-12-21 | [D0 视觉对照基线与单种子先导](noisemap26-visual-results/README.md) · [输入审计](noisemap26-visual-results/REPRODUCE.md) | 固定 16 条，开发池及两档内验证 | 开发池随机 54.84、Dense4096 选轨 88.80、同池最优 96.56。高估值大分差候选判对 69.36%。[先导](noisemap26-visual-results/pilot.md) 历史比当前帧 +0.16 分，TTC 未改善。 |
| 2026-12-21 | [视觉与多模态评分器](noisemap26-visual-scorer/README.md) · [服务器任务单](noisemap26-visual-scorer/SERVER_CODEX.md) · [公开复算](noisemap26-visual-scorer/evidence26.json) | 608420f 重分析，固定八类共 16 条，测试末层表征、真实前视历史和左右视角 | Dense4096 粗选有效，严重错选约 90% 的赢家预测仍 ≥80。四个 25 校正臂未获准扩评。新独立评分器与视觉对照待服务器实测。 |
| 2026-12-21 | [冻结 D0 的赢家并集与评分器读出实测](noisemap25-decision-results/README.md) · [分量诊断](noisemap25-decision-results/DIAGNOSTICS.md) · [三种子](noisemap25-decision-results/INNER-FULL.md) · [复核](noisemap25-decision-results/verify.py) | ee33304，旧十份赢家、32 个真值替换子集，12 次拟合，1,646 帧内验证 | 旧赢家事后上限 89.59。三种子主方案内验证 90.60，相对 Dense4096 为 −0.28 [−0.65, 0.05]，W90 提高 1.35 个百分点。四臂未过扩评门槛，未启动新回放。 |
| 2026-12-21 | [高分候选为何落选](noisemap25-decision-audit/README.md) · [服务器任务单](noisemap25-decision-audit/SERVER_CODEX.md) · [公开复算](noisemap25-decision-audit/evidence.json) | 复核 11967f0，冻结 D0 和候选，拆分旧评分依赖和选轨损失 | 严重漏选占 5.47%，贡献 47.59% 选轨损失。各种子父模型加三个新赢家的事后择优均值至多 90.27。新诊断、训练及现场评测待服务器执行。 |
| 2026-12-21 | [意图评分和硬路由实测](noisemap24-intent-results/README.md) · [三种子与回放](noisemap24-intent-results/TABLES.md) · [裁剪](noisemap24-intent-results/ROUTING.md) · [复核](noisemap24-intent-results/verify.py) | 026590e，新采 16,384 帧，6 组先导、9 组主实验，256 帧 13 条开发日志 | 16 条最高 96.56，每类一个代表仍有 96.08。全局评分 88.83，配对 88.65，配对加 ID 88.66，均未稳定超过父模型 88.80。未达 93，保留基线。 |
| 2026-12-21 | [从 88.80 到 93 的选轨诊断与意图评分](noisemap24-intent-scorer/README.md) · [服务器任务单](noisemap24-intent-scorer/SERVER_CODEX.md) · [复算](noisemap24-intent-scorer/evidence.json) | 复核 1c8aeb4，冻结 D0，先量化意图裁剪代价，再对比全局、配对、显式请求 | Dense4096 在 91/137 池内最高 96.56。只纠正已选类内排序只能到 89.79。新评分器和硬筛选尚待实测。 |
| 2026-12-21 | [固定 D0 的场景评分与分布内扩量](noisemap23-scorer-results/README.md) · [真实交付](noisemap23-scorer-results/TABLES.md) · [三个种子](noisemap23-scorer-results/seeds.json) · [复核](noisemap23-scorer-results/verify.py) | 325dc02，14 组评分器，256 帧 13 条开发日志，2 档预算。复原旧池，新增 26,222 帧监督 | 同预算扩量的三个评分器种子平均增益为单轨 +1.08 [0.36, 1.75]、十六选一 +1.37 [0.56, 2.35]。尚未通过相对 D0 的全部保护条件，未证实超过 A。 |
| 2026-12-21 | [Edge 高分复盘与 D0 评分器新方案](noisemap23-scorer/README.md) · [历史复核](noisemap23-scorer/edge.json) · [优先执行单](noisemap23-scorer/SERVER_CODEX.md) | 取代 22 的首轮训练矩阵。先冻结 D0，比场景读取、评分目标、独立标签与重复更新，再分层干预低分监督 | 归档 Edge GA1 在 NAVTEST 上 V1 为 95.55，D0 用不同数据和预算。新算法尚无实测成绩。 |
| 2026-12-21 | [K=1 与 K=16 漏选分析](noisemap22-scene-value/README.md) · [复算](noisemap22-scene-value/evidence.json) · [服务器执行单](noisemap22-scene-value/SERVER_CODEX.md) | 复核 2cf6a9b，补现场全池重建、分段查询与目标交叉实验 | 现场 Direct-16 比 MSE-1 高 1.09 [−0.71, 2.79]。独立缓存中 Direct 漏掉 28.49% 有 W90 解的机会。新权重与现场全池待复验。 |
| 2026-12-20 UTC | [固定 D0 的价值选类与交付 PDMS](noisemap21-direct-results/README.md) · [配对统计](noisemap21-direct-results/paired.json) · [复核](noisemap21-direct-results/verify.py) | 639d833 与 b73b3ac，18 次主拟合，256 帧 13 条日志，38,400 次生成、4,608 次交付回放 | 单轨 MSE 84.42，比 D0 高 5.63 [1.79, 9.74]，仍低于 A 2.91 分。十六选一 direct 85.51，相对同预算 MSE、rank 增益未确认。九组相对 D0 均未通过全部保护条件。 |
| 2026-12-21 | [用最终 PDMS 训练选择策略](noisemap21-direct-value/README.md) · [执行单](noisemap21-direct-value/SERVER_CODEX.md) · [探索理论与反例](noisemap21-direct-value/EXPLORATION.md) | 固定 D0，增加一次生成与多选一的效用损失、双选模、真实调用入口。独立复算 28 对意图的回报差方差 | 训练与执行接口通过合成测试，未产生新模型分数。共享噪声对 D0、打乱组的平均回报差方差分别降低 3.24%、42.48%，换键回报未呈同向提升。 |
| 2026-12-20 | [从多意图覆盖到最终选轨](noisemap20-selector/README.md) · [服务器实验单](noisemap20-selector/SERVER_CODEX.md) · [缓存拟合和回放](noisemap20-selector/run.sh) | fc35ede 第 200 轮单轨与同键复算，新增候选评分、类间与类内损失诊断及价值头对照 | V3 原生增量 +1.86 分，额外风险门槛未启用。同一留出表 V3 81.72，16 次真值反馈选类换键 91.57。新评分器待服务器实测。 |
| 2026-12-20 | [第 200 轮改选和探索](noisemap20-value-results/README.md) · [单轨](noisemap20-value-results/data/single.csv) · [采集](noisemap20-value-results/data/acquisition.csv) · [复核](noisemap20-value-results/verify.py) | 1b3e429 首批 0A–0C。G 归因和重拟合，8,192 帧监督，256 帧单次生成，16 次预算换键评估 | V3 相对原生 PDMS +1.86 [0.61, 3.28]，通过保护条件。对 H2 的增量未确认。D0 引导换键收益 +13.38，对普通前三 +0.48，区间跨零。 |
| 2026-12-20 | [意图兑现、单轨提分与探索基座](noisemap20-value-exploration/README.md) · [实验要求](noisemap20-value-exploration/SERVER_CODEX.md) | H1–H4、G0–G2、200 轮及探索复算，附旧解保留和改选标签工具 | 992 帧 FullFP 提升 2.98 分，其中 2.91 分落在新请求兑现组，兑现率降 1.41 个百分点。G2 比 G0 净增 56 个固定高分命中、至少丢 277 个。G3 未见回传。下一轮分开验证监督改选与等预算探索。 |
| 2026-12-20 | [两个课题第二阶段](noisemap20-stage2/README.md) · [八组 200 轮结果](noisemap20-stage2/sft/RESULTS.md) · [新增 304 帧](noisemap20-stage2/crosslog/README.md) · [复核](noisemap20-stage2/verify.py) | 第 100 至 200 轮每 10 轮配对，选类、同类监督、GRPO 先导，ReCogDrive 与 ManeuverFlow 探索 | D0 稳定双命中 67.17%，打乱配对 1.71%。高分组相对全量进度 +13.77 个百分点，通过率 −9.59 个百分点，单轨 PDMS +2.43 分，区间跨零。均分探索提高池内最佳，单次收益未稳定复现。 |
| 2026-12-20 | [按意图执行的净增分与好解保留](noisemap20-intent-delivery/README.md) · [配对复算与同类排表](noisemap20-intent-delivery/SERVER_CODEX.md) | 第 20、50 轮归档二次分析，未增加训练结果 | 第 50 轮 256 帧 FullFP 的按要求通过进度变化 −0.17 个百分点，D0hr 为 +7.60。旧高分库保留见证子集新增 109 次达标、丢失 138 次。同类训练效果待验。 |
| 2026-12-20 | [单轨选类与同请求执行归因](noisemap20-intent-attribution/README.md) · [缓存复算与下一轮任务](noisemap20-intent-attribution/SERVER_CODEX.md) | 第 50 轮验证，31 条日志单轨与 13 条日志重复生成池，汇总重算 | 固定 D0 换 FullFP 追回相对 IL 缺口的 40.5%，剩余 4.38 分中 3.84 落在通过后的进度。按请求兑现与同类质量仍需配对检验。无新增训练。 |
| 2026-12-20 | [两个课题阶段汇总](noisemap20-stage1/README.md) · [单轨四键](noisemap20-stage1/p1-value/README.md) · [31 条日志复核](noisemap20-stage1/p1-transfer/README.md) · [探索比较](noisemap20-stage1/p2-allocation/README.md) | 第 50 轮完整对照、高分 D0，ManeuverFlow 三种子三套在线训练 | 全量 D0 的受约束进度选类在两批验证日志上分别提高 2.82、2.98 分，相对 B 优势仍不确定。意图控制增强分散搜索效果，未证明单轨 RL 超越基座。 |
| 2026-12-20 | [课题一单轨提分与分数归因](noisemap20-intent-value/README.md) · [执行任务](noisemap20-intent-value/SERVER_CODEX.md) · [GRPO](noisemap20-intent-value/GRPO.md) | 第 20 轮种子 19，复核 256 自然帧、两把控制键及训练表 | 固定全量 D0 改用高分路由，控制键 PDMS +2.50，F −0.78 个百分点。另有 13.90% 原训练槽未过 F。新增独立噪声检验与价值头脚本，尚无新增训练或自主实测。 |
| 2026-12-20 | [课题二噪声导数](noisemap20-mf-noise/README.md) · [运算](noisemap20-mf-noise/code/directions.py) · [完整汇总](noisemap20-mf-noise/summary.json) | 训练折两个独立种子的均分样本，共 819,200 条，未增加训练查询 | 标准噪声处均值方向占交叉内积 93.91%。同请求另一条作连续分量基线，二阶矩降低 72.95%。尚未衡量连续策略的部署收益。 |
| 2026-12-20 | [高分库与原全量 D0 第 20 轮](noisemap20-high-d0-e20/README.md) · [八类变化](noisemap20-high-d0-e20/CLASSES.md) · [配对图](noisemap20-high-d0-e20/paired.svg) | 两组各 13,300 步，沿用原 256 帧自然复测及 64 帧转弯复测 | 自主过 F 且达 80 的比例增加 8.22 个百分点，PDMS 增加 0.95 分，区间跨零。同请求命中且过 F 降低 9.10 个百分点。 |
| 2026-12-20 | [课题二低置信子组](noisemap20-mf-headroom/README.md) · [分层区间](noisemap20-mf-headroom/summary.json) · [计算代码](noisemap20-mf-headroom/code/diagnose.py) | 原池复查。训练折确定阈值，开发 42 与复测 64 个低置信帧 | 低置信复测帧在全池的严格新增上界为零。自然组用另一键带分结果选类后，期望 R 增加 3.87 分，需额外反馈。 |
| 2026-12-20 | [第 20 轮六组与条件干预](noisemap20-sft-controls/README.md) · [配对区间](noisemap20-sft-controls/natural-paired.json) · [最佳权重索引](noisemap20-sft-controls/retained.json) | 原全量库，种子 19 六组、B-37、IL、16 种引导、184 对环境 | D0 双命中比打乱配对高 37.27 个百分点。D10 仅去掉 t=20 条件后双命中从 44.21% 降至 12.65%。 |
| 2026-12-20 | [课题二采样与组优势](noisemap20-mf-estimator/README.md) · [审计](noisemap20-mf-estimator/summary.json) · [独立枚举](noisemap20-mf-estimator/code/group_math.py) | 种子 19 前 800 步，819,200 条新轨迹 | 独立采样到均分，达标匹配类数 0.786 到 1.090，权重 ESS 从 16 到 2.88。仅为训练期诊断。 |
| 2026-12-20 | [课题一全量库第 20 轮主对照](noisemap20-sft-e20/README.md) · [配对区间](noisemap20-sft-e20/natural.json) · [分析](noisemap20-sft-e20/code/primary.py) | 种子 19，B 与 D0 各 13,300 步，自然 256 帧，转弯 64 帧 | 双命中 46.15%，稳定 38.81%。D0 每 64 条多 0.45 类可行且达 90 分，单轨低 5.17 分，进度贡献 1.55 分。 |
| 2026-12-20 | [课题二新采样训练](noisemap20-mf-online/README.md) · [日志摘要](noisemap20-mf-online/summary.json) · [代码](noisemap20-mf-online/code/train_fresh.py) | 冻结 ManeuverFlow-TF，四种分配，种子 19 前 50 步 | 已生成并评分 51,200 条。首批一次严格回退，原版复核 1,024 条评分、F、执行类一致。尚未比较留出效果。 |
| 2026-12-20 | [高分库对原全量 D0 第 5 轮](noisemap20-high-d0-e5/README.md) · [同请求去向](noisemap20-high-d0-e5/retention.json) · [吞吐](noisemap20-high-d0-e5/rates.json) | 种子 19，第 3,325 步。自然复测 256 帧、683 个帧与类别组合 | 共同过 F 的 86 帧 PDMS 提升 7.48 分，全体下降 11.92 分。同请求正确且过 F 并达 80 分的比例从 41.65% 降至 23.05%。 |
| 2026-12-20 | [课题一高分库对原全量 D0](noisemap20-high-d0/README.md) · [配对结果](noisemap20-high-d0/summary.json) · [复跑](noisemap20-high-d0/REPRODUCE.md) | 种子 19，只新增高分组，双方第 1 轮 665 步，32 卡共用核对 | 共同通过 61 帧中低于 80 分由 18 帧降至 3 帧。全体 PDMS 下降 8.59 分，双命中下降 4.26 个百分点。训练中。 |
| 2026-12-20 | [全量库第 5 轮与干预](noisemap20-sft-early/README.md) · [两种子](noisemap20-sft-early/e5-paired-natural.json) · [同意图换环境](noisemap20-sft-early/environment.json) | 原库 8 组、两种子主对照、16 组引导与逐步干预 | D0 比 B 多 0.91 个可行类，候选 F 低 10 个百分点，自主 PDMS 高 0.0316。进度差异仍不明确。 |
| 2026-12-20 | [SFT 默认评测与最佳检查点](noisemap20-sft-eval/README.md) · [配置](noisemap20-sft-eval/code/eval-defaults.json) · [快照](noisemap20-sft-eval/summary.json) | 已核对 8 组在训最佳模型 | 100 轮起每 10 轮正式评测，200 轮共 15 个节点。保留验证损失及开发组各指标最佳权重。 |
| 2026-12-20 | [八类高分监督子集](pdmscut20/README.md) · [复核与读取](pdmscut20/REPRODUCE.md) | 全量 6,361,295 条计划回放 V1，按场景和意图筛选 | 保留 2,885,774 条，覆盖 100,909 帧。同帧 GT 94.95，子集按执行类均匀采样 95.77，混合期望 97.86。仅为离线监督分数。 |
| 2026-12-20 | [课题一全量 Stage 2 首轮](noisemap19-sft-results/README.md) · [训练代码](noisemap19-sft-results/code/train.py) · [配对区间](noisemap19-sft-results/bootstrap-natural.json) | 官方训练 85,109 帧，种子 19 六组第 1/200 轮，原版 IL 12,146 帧测试 | D0 双命中 10.16%，打乱 4.06%。64 条覆盖较 B 多 0.67 类，但候选 F 低 8.95 个百分点。训练进行中。 |
| 2026-12-20 | [课题二 ManeuverFlow 八类分配](noisemap19-mf-results/README.md) · [三种子曲线](noisemap19-mf-results/eval-router.json) | 238,080 条真实基础候选，570 帧训练、167 帧开发、263 帧复测 | 均分类别覆盖提高，五项通过率下降。四臂跨键严格新增均为 1 帧，达到有限池乐观上界。 |
| 2026-12-19 | [NavTrain 八类全量监督](intentcomplete19/README.md) · [复现与读取](intentcomplete19/REPRODUCE.md) | 保留已覆盖场景，补齐 15,319 帧，复核日志分折和轨迹分离 | 6,361,295 条标注计划，103,288 帧均有两条以上，103,286 帧达到 0.25 米分离，81,532 帧有多类。补充来源按 V1 复核，条件变道单列。 |
| 2026-12-20 | [课题一完整规划头 SFT](noisemap19-intent-sft/README.md) · [服务器任务](noisemap19-intent-sft/SERVER_CODEX.md) · [跨领域调研](noisemap19-intent-sft/EVIDENCE.md) · [条件差分原型](noisemap19-intent-sft/CONDITION.md) | 复用已有多解与八类执行库，新增合成诊断和 CPU 自测 | 更新实验设计。冻结 C2 降为历史诊断，先比较多解与多解加显式意图。尚无新 SFT 成绩。 |
| 2026-12-19 | [ManeuverFlow-TF 部署与接口验收](noisemap19-intent-v2-mf-setup/README.md) · [复核](noisemap19-intent-v2-mf-setup/verify.py) | 官方 TF 权重，NavTest 抽测与 NavTrain 两帧三种子 | 116 项测试通过。八类基础候选 768 条均完成回放，首帧与官方基础输出一致。仅验收接口。 |
| 2026-12-19 | [八类标签与训练读取](noisemap19-intent-labels/README.md) · [代码](noisemap19-intent-labels/dataset.py) · [复核](noisemap19-intent-labels/REPRODUCE.md) | NavTrain 103,288 帧，合并历史索引，V1 回放 2,592,449 条记录 | 已屏蔽 147 条借道返回和 2,293 条侧移回正。训练折有 858,914 条执行监督，覆盖 54,385 帧。V2 严格地图视图无左右变道，条件解单列。 |
| 2026-12-19 | [八类意图与轨迹规模](intentcoverage19/README.md) · [复核说明](intentcoverage19/REPRODUCE.md) | NavTrain 103,288 帧，分层比对 DriveSTA targets32 与日志 GT | V2 合并后 6,645,885 条不同计划，6,279,919 条暂赋八类，69,301 帧有多类选择。换道仅有条件候选。 |
| 2026-12-19 | [八类意图 DiT v1 复测](noisemap19-intent-learning-results/README.md) · [等预算探索](noisemap19-intent-learning-results/P2.md) · [代码与复核](noisemap19-intent-learning-results/REPRODUCE.md) | NAVSIM 多可行解及 DriveSTA，718 帧训练、210 帧开发、322 帧复测，七臂三种子及独立键 | 自然组显式意图双命中 3.17%，单轨 PDMS 0.83294，原 C2 为 0.94028。八类均分仅 1/263 帧两键复现严格新增，优先恢复单轨质量。 |
| 2026-12-19 | [有限预算下的驾驶时机探索](noisemap19-exploration-results/README.md) · [梯度与干预](noisemap19-exploration-results/MECHANISM.md) · [复现](noisemap19-exploration-results/REPRODUCE.md) | 162 个来源日志、49,536 次主生成、三流监督与 1,216 个本地损失 | 复测 256 帧新增达标时机为 4 对 1，换键 3 对 3。分支内执行差更大，迁移及两项干预未过门槛，暂缓主试。 |
| 2026-12-19 | [GRPO 真实梯度与多解保留](noisemap19-grpo-results/README.md) · [训练与停训依据](noisemap19-grpo-results/TRAINING.md) · [复核](noisemap19-grpo-results/REPRODUCE.md) | 896 个本地损失、8 个一步起点、128 帧行为采样、275 帧车道合库 | C2 新组仅 4/512 同时命中两端，等成本配对未过门槛。八槽分支优先保住 136 帧条件双选，暂缓短训。 |
| 2026-12-19 | [同一前车下的跟随与换道](interact19/README.md) · [代码与复核](interact19/REPRODUCE.md) | NavTrain 道路样本 640 帧，另取 41 条日志复核 | 161 个留出交互帧中，保持或换道避让从 100 增至 103，原速约束下从 58 增至 63。移动前车组的原速选择持平。 |
| 2026-12-19 | [跨车道选择、借道返回与目标车隙](behavior19/README.md) · [复核方法](behavior19/REPRODUCE.md) | 275 个有邻道机会的留出帧，169 条日志，V2.2 回放 | 同规则原道与换道双选从 93 帧增至 136 帧，限量补测 127 帧。12 帧借道返回。跨线轨迹单列为条件候选。 |
| 2026-12-19 | [连续意图与有限反馈](noisemap19-intent-results/README.md) · [代码与复核](noisemap19-intent-results/REPRODUCE.md) | NAVSIM 多可行解、DriveSTA、Gym Push-T。256 帧多起点求解，512 帧噪声复测 | 16 次反馈下连续意图比回投端点高 0.0832，较直接物理条件低 0.0182。方差筛选未超越直接均值，暂缓扩大训练。 |
| 2026-12-19 | [去噪探索、分支选择与指令控制](noisemap19-icml-results/README.md) · [代码与复核](noisemap19-icml-results/REPRODUCE.md) | NAVSIM 多可行解、DriveSTA、模拟路口与 Push-T。自主复测 512 帧，另有 1,000 帧自然组和 19,056 次指令试验 | 去噪位置筛选比同预算短训高 0.014 个 PDMS 分，两者均略低于未干预策略。真实车隙分岔未决，指令控制净增 0.14 个百分点。暂缓分层 GRPO。 |
| 2026-12-19 | [P1–P3 服务器结果与开发代码](noisemap19-results/README.md) · [复核](noisemap19-results/REPRODUCE.md) | NAVSIM 多可行解与 DriveSTA，2,048 帧主试、91 帧补测，另有历史随机组核查 | 仅切换反向均值，4,087 个反演找回目标全部失去严格命中。低响应下显式和五步共享的五项通过率均为 98.75%。真实交互切换仍缺有效样本。 |
| 2026-12-19 | [初噪、反演、局部扰动与控制训练](code/noisemap19/README.md) · [核验程序](code/noisemap19/validate_public.py) | NAVSIM 多可行解、DriveSTA，3,192 个不同 NavTrain 场景，E1–E4 和补测 | C2 在确定性 DDIM 下反演找回 4,087 个先前漏检目标。切回常规推理后，16 次中至少命中一次的仅 3 个。显式指令改善贴合度，但五项通过率下降。 |

每轮记录实验设计、代码、匿名结果、分析与复核方法。数据和基础权重需要单独准备。

## 652817a 后续研究与服务器任务

[三篇论文的研究依据、材料和实验设计](noisemap19-followup/README.md) · [服务器 Codex 执行入口](noisemap19-followup/SERVER_CODEX.md) · [历史数据二次复算](noisemap19-followup/audit.py)

优先拆分反演迁移中的均值路径与随机增量，另行验证备选决策覆盖和给定意图下的约束保持。新任务与历史实测分开记录。该任务提交提供设计、核验和小试代码。[服务器实测与分析](noisemap19-results/README.md)已单独归档。

## 2764f87 后的研究复盘与实验设计

[三项研究的证据、文献与取舍](noisemap19-icml/README.md) · [服务器 Codex 执行入口](noisemap19-icml/SERVER_CODEX.md) · [匿名汇总复算](noisemap19-icml/derived.json)

先验证去噪探索能否转化为策略收益，再识别行动前可用的信息和控制强度的可达范围。该任务提交提供二次统计、机制检验与旧分片读取程序。[服务器实测和停止判据](noisemap19-icml-results/DECISION.md)已单独归档。

## 82eba6d 后的研究调整

[多可行解先验与有限预算探索](noisemap19-intent/README.md) · [连续意图](noisemap19-intent/P1.md) · [探索理论与受控实验](noisemap19-intent/P2.md) · [服务器任务与复现](noisemap19-intent/SERVER_CODEX.md)

补充分层命中、41 日志损益和 36 项配置的复算。给出控制分辨率上界与有限反馈识别方向的合成检验。P3 暂并入请求验收。该提交为任务设计，[后续服务器试验](noisemap19-intent-results/README.md)已另行归档。

## ea6736a 后的双课题复核与下一轮任务

[结论与复算](noisemap19-grpo/README.md) · [多解数据与连续控制](noisemap19-grpo/P1.md) · [DiT 和 GRPO 探索理论](noisemap19-grpo/P2.md) · [服务器执行清单](noisemap19-grpo/SERVER_CODEX.md)

联合复核 cbeca5b 和 ea6736a。区分条件行为与严格标签，先检验多解先验能否形成可重复的条件执行，再用整批梯度和独立一步更新判断如何分配探索预算。此处只新增归档二次分析和合成检验，真实更新实验待运行。

## 9a02cf5 后的预实验调整

[最新结果与一步试验复盘](noisemap19-exploration/README.md) · [探索效率与梯度方差](noisemap19-exploration/THEORY.md) · [服务器任务书](noisemap19-exploration/SERVER_CODEX.md)

本轮复核 4e964f2 和 9a02cf5，取消一步胜负作为多步试验的前置门槛。先复用现有缓存重标，再比较等预算下遗漏行为的增量价值、同池不同组的信用分配和独立单轨学习曲线。新增公开数据复算与检验程序，未新增模型训练结果。

## 052f87b 后的八类意图 DiT v1

[最新结论](noisemap19-intent-learning/README.md) · [服务器直接运行](noisemap19-intent-learning/SERVER_CODEX.md) · [八类算法与对照](noisemap19-intent-learning/P1.md) · [探索效率与方差](noisemap19-intent-learning/P2.md)

复用两库完整候选、冻结 C2、ManeuverFlow 运动类别与固定高斯，结合 DIAL 的显式意图和每类两次采样。新增同场景按已有类别均衡训练、单轨与等预算评测。含 052f87b 复算和 CPU 测试，[真实 C2 复测已完成](noisemap19-intent-learning-results/README.md)。

## 4e35ca9 后的意图控制与独立探索

[七臂证据与新复算](noisemap19-intent-v2/README.md) · [下一版意图训练](noisemap19-intent-v2/P1.md) · [重试、换类与多步学习](noisemap19-intent-v2/P2.md) · [服务器任务书](noisemap19-intent-v2/SERVER_CODEX.md) · [独立公开基座](noisemap19-intent-v2/MF_SETUP.md)

复核 8dc9d0b、c8412b2、4e35ca9。增加同权重显式条件与初噪干预、旧能力保持训练、旧八折独立重试对照，以及 ManeuverFlow-TF 导出、V1 跟踪、固定预算评测和有限池路由训练。含公开复算和 CPU 自测，本次没有新增真实 GPU 训练结果。
