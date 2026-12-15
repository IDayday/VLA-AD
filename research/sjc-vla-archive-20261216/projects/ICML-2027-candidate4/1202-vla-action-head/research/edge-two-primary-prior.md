# 两项主指标同时过线：先检验教师的候选条件表征

**主试验优先选定 v1 PDMS 与 v2 单阶段 ePDMS 这对指标。** 使用同一 Edge、同一组 64 条学生候选、同一读出和同一条最终命令。固定当前最强常规评分训练，在此基础上只检验一个因素：训练时给评分头看 World4Scorer 对这组学生候选的内部表示，能否同时改善两个协议中的真实选择。现有原生 FIT 记录已证明候选中存在同时得高分的命令。NAVTRAIN 的 reactive IDM 则先做规模有限的机会诊断；目前能确认的是五个教师/示范动作上有排序分歧，尚无学生 64 槽在该交通条件下的全菜单证据。[原动作头与共用读出](edge-world-full-student.md) · [新头候选与计分范围](edge-own-support-oracle.md)

## 已测到的成绩上限在哪里

在已有 5,120 个 FIT 场景，按两个原生表逐项核对 token、种子和槽 ID。每个学生只用自己的 64 条轨迹。前两列分别取各协议事后最优，构成该菜单上每项的单独上限。后两列每场只选一次，取 v1 与 v2 无 EC 原生分算术平均最大的一条，平分取最先槽，再分别读取该**同一条**轨迹的两版分。数据来自原小面板生成器。这是知晓真值的机会值，不能替代完整 NAVTEST v2 的相邻帧聚合或外域成绩。[v1 FIT 原生回执](../runtime/edge-own-support/fit/native-v1/complete.json) · [v2 FIT 原生回执](../runtime/edge-own-support/fit/native-v2/complete.json)

| 冻结学生 | 各选各的 v1 | 各选各的 v2 无 EC | 同一动作 v1 | 同一动作 v2 无 EC |
| --- | ---: | ---: | ---: | ---: |
| release，271011 | 98.54 | 98.40 | 98.46 | 98.17 |
| release，271012 | 98.42 | 98.25 | 98.34 | 98.03 |
| g2，271011 | 98.74 | 98.55 | 98.66 | 98.33 |
| g2，271012 | 98.54 | 98.40 | 98.45 | 98.16 |

这证明**两个单场代理的高分在这批菜单上可以同时实现**。正式“同时 SOTA”需要一个预先冻结的可部署模型在同一批正式提交上实际过两个门，分别核对预设数值与同协议公开比较。不能拿两个优化系数或不同种子各报最好值。若要主张 NavHard，则独立跑两阶段完整成组计分。NavSafe 仍须按预先确定的同输入条件和同一事件分母，报告新头相对原 Edge 动作专家及同容量消融两项配对增量，二者均 ≥3 分，并保留原定绝对门。该外部试验冻结前不得据其结果调权或选模型。[原研究计划](../PLAN.md) · [零样本自身基线与计分口径](edge-zero-transfer-protocol.md)

## 可以取得哪些教师表征

| 资源 | 实际接口与可比范围 |
| --- | --- |
| **World4Scorer，首选** | 本项目已实现四相机观测的 `context()`。视觉骨干产生场景 token；随后将当前完整的学生动作集合编码，执行 `future_predictor(embedded_actions, scene_tokens)`，再加 ego token 计算六个教师分项。可在最后一次加法之前拿到每场 64×256 的动作条件隐状态；网络含候选间自注意力，导出时必须保留同一菜单。现有八个真实 TRAIN 场景已逐值复现作者路径 3,072 个 logits。该回执验证评分入口；新表示的形状、顺序、权重、输出 dtype 及从隐状态还原 logits 仍要另验。教师曾用记录动作的未来图像特征做辅助监督，其他动作的内部表示是模型预测，不能称作已观测未来。[本地入口](../src/edge_world/external_scorer.py) · [等价性与菜单依赖](edge-world-foreign-actions.md) · [作者隐藏层](https://github.com/World4Scorer/World4Scorer/blob/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9/navsim/agents/drivoR/shared_future_predictor.py) |
| **CLOVER，备用** | 作者仓真实发布 stage1/stage2 checkpoint。发布源码的前向/缓存路径中明确有 `scene_features`、`anchor_features` 和可选 `score_features`；`use_external_scene_features` 是读入已有特征的运行配置。不能凭这些字段推断现有权重能无缝接收任意学生候选或提供 W4S 逐槽同义的 256 维表示。HF 的 `clover_navsim_submission` 只有提交 pickle，未提供训练期场景特征。与原代理的真实输入一致性在本项目尚未验证，因此本轮不增加第二教师变量。[固定作者前向及缓存字段](https://github.com/WilliamXuanYu/CLOVER/blob/6aba8b7b08a6b2cdba1ecee9325e51a544dd64c3/navsim/agents/clover/drivor_model.py#L353-L375) · [权重](https://github.com/WilliamXuanYu/CLOVER/releases/tag/ckpt) · [HF 文件清单](https://huggingface.co/XuanYuer/clover_navsim_submission/tree/main) |

从教师迁移规划表示本身已有先例。DistillDrive 蒸馏基于结构化场景的多模态规划实例，Drive-JEPA 将预测表征与多轨迹蒸馏结合，PerceptDrive 已用教师感知先验与训练期规则分项，并在推理时移除特权部件。这里可检验的增量仅限**在学生既有动作支持和相同软分/原生分监督上，多出来的教师候选条件表示是否真正改变同一可执行决策**。W4S 在现场有背视 B0 等与 Edge 不完全相同的信息，学生不可能被假定恢复其中所有细节。[DistillDrive](https://arxiv.org/abs/2508.05402) · [Drive-JEPA](https://arxiv.org/abs/2601.22032) · [PerceptDrive](https://arxiv.org/abs/2607.20175)

## 一项可训练、可推翻的对照

锁定同一冻结 Edge 生成器和部署评分头。两组均用相同训练行程、全 64 槽原生/软分和已经固定的强监督配方、更新步数、参数、教师前向、标签读取和数值精度。现行软标签若只有两个合成分，须先给两臂同样的六个 W4S 分项辅助目标，以排除额外分项监督的作用。共同增加一个只在训练使用的 256 维投影层。教师取每个学生动作的内部状态，取场内候选均值后做差，使单场共享偏置无法单独解题。若容量或盘限需要，可在 FIT 上事先固定投影维数与尺度；5,120 场×64×256 的 BF16 原始张量为 160 MiB。

- **试验臂**在每个槽拟合与本场真实动作集合对应的教师表示。部署删除辅助投影，由 Edge 与自建评分头独立选轨。
- **同容量、同回报监督的消融臂**用 FIT 内固定回归器根据轨迹几何、ego 和已供给两臂的六项教师输出预测表征。保留该可预测部分，在导航、车速、输出相近的独立录制间置换剩余项，令两臂接触相同数量和尺度的辅助目标。预先检查置换的特征分布及目标差异。原强评分头纯无辅助结果另列，避免把干扰伪标签造成的回撤算成研究增益。
- 用内部锁定录制的**同一决定**分别算两项真实收益，逐录制配对；报告同一动作被更换的场景、原生得失与严重失败。若新头只减小隐层误差、只超过受噪声影响的消融、或 v1/v2 无法同时超过强普通头及已有实用门，就终止“教师内部表示改善两项驾驶指标”主张。对外只在冻结的完整正式协议确认。部署图应无 W4S/CLOVER 权重、地图、未来状态、先前动作或额外查询。

## reactive IDM 能支持哪一步

官方 NAVSIM v2 允许在单阶段显式选择 IDM。背景车辆对已提交的 ego 轨迹作出响应；ego 承诺一条四秒计划，没有新图像回送重新规划。这是**反应式交通下的一次原生动作标注**。SimScale 已用反应式环境生成扰动观测和伪专家，DriveZero 已在混合背景交通中用策略 rollout 产生监督；二者不能直接证明“在原始 NAVTRAIN 用这个官方类逐条重放 Edge 的动作”能改善正式 NavHard。[官方交通策略说明](https://github.com/autonomousvision/navsim/blob/v2.2/docs/traffic_agents.md) · [SimScale](https://arxiv.org/abs/2511.23369) · [DriveZero 的教师训练与 rollout](https://arxiv.org/html/2609.06055v1)

本项目已在固定 **512 个 FIT 场景×5 条动作**（人类、DrivoR、PDM-Closed、W4S 两种读出）实际运行官方 IDM，耗时 437.97 秒，抽检倒序误差为 0。按 token 和动作名逐一对齐原生 log replay 的 v2 无 EC 结果：用 replay 真值优选的同一动作在 IDM 上均值 96.36，直接按 IDM 真值选的上限 99.60。平分取最先索引时损失 3.25 分，512 场中 23 场严格有损；在 replay 并列动作中均匀选择为 3.46 分。它是五个既有动作的后验机会，不能当作 64 个学生槽、NavHard 或 NavSafe 的可得增量。[IDM 回执与逐场数据](../runtime/edge-world-teacher/reactive/fit-world-menu/complete.json) · [相同 FIT 动作的回放回执](../runtime/edge-world-teacher/native/fit-world-menu/v2/complete.json) · [真实入口](../src/edge_world/reactive.py)

**第二阶段的停止点**可先冻结未用于选题的内部导航/录制面板，在不挑事故、不选极端例的前提下，只取一种生成器、同一随机种子的完整 64 个动作，用同一批输入同时计算 log replay 和 IDM 真分。先报告真正的 IDM 菜单上限、两协议对同一原生选择的差距以及是否靠少数场景支撑。没有可学习的配对机会，停止扩算；若有机会，一次只改变训练监督中的交通模型，保证每臂同动作同模拟次数。该实验和教师内部表示试验各自回答一个问题，两个变量不在一轮一起改。
