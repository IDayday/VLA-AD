# 主实验复核入口

路径相对于本任务包。各项正式评分输入都是模型实际输出的八个后轴位姿。复核某个表格时，先对照该行的样本分母、冻结策略和数据划分，再查原始回执。公共来源的名称及版本见各行所列清单。

| 要复核的结论 | 正式输入、实现及证据 |
| --- | --- |
| 自建动作库只由 TRAIN 示范拟合，4,096 训练场和 512 开发场各重放 64 条命令 | [动作库与面板清单](../manifests/score-clean-4096-512/complete.json) · [单条与批量仿真校验](../results/clean-labels/complete.json) |
| 8,192 动作库的两个公开监督源如何对应，v2 训练代理有何差异 | [源数据与代理定义](scoring.md) · [逐 token、版本与数组身份](../records/score-external-alignment.json) |
| 同一物理点能否拟合动作排序，拟合后会不会只能选择低分动作 | [固定及可变度量](adaptive-metric.md) · [有限命令逐项复核](../runtime/ranking_decision_full/verified.json) · [连续空间与闭 Voronoi 格](../runtime/continuous-ranking-cell-full/summary.json) |
| 用已测命令预测未见命令时的后悔 | [八套预测的盲态封存](../runtime/heldout_action_full_blind/complete.json) · [等数量已见/未见动作](../results/heldout-action-full/equal32.json) |
| 真正部署的头、物理积分器和损失如何实现 | [连续解码器](../src/continuous.py) · [轨迹积分和度量](../src/direct_actor.py) · [分层及单阈损失](../src/level_loss.py) · [训练步骤](../src/level_train.py) |
| 主要策略是否得到同样的数据、容量和优化预算 | [完整训练配置](../config/level-confirm.json) · [16 卡任务单、代码指纹与命令](../records/tasks/c4-1202-level-confirm.json) · [按原生开发结果选出的代表](../weights/frozen-primary-v1/selection.json) · [所有冻结权重 SHA](../weights/frozen-primary-v1/models.json) |
| 新头和对照在真正的单阶段与两阶段数据上得多少分 | [逐场策略差与行程区间](../records/frozen-navsim-paired.json) · [NavHard 全键复核](../runtime/corpus-lossless/NAVHARD/complete.json) · [两阶段官方回执](../results/frozen-primary-v1/navhard/complete.json) |
| 外域闭环的传感器、控制器、事件与分母 | [HUGSIM 严格控制器的冻结配对](../records/frozen-hug-strict.json) · [AlpaSim 875 配置](alpasim.md) · [NavSafe 280 团队 PPU 配置](navsafe-team-ppu.md) |
| Qwen 复现、公开强教师和 TUNE 重叠如何处理 | [第二骨干代表冻结规则](qwen-final-evaluation.md) · [强教师数据重叠](../records/public-planner-teacher-split-crosswalk-v2.json) · [教师训练与正式测试的身份核对](../records/extra_teacher_test_identity.json) |
| 数值精度、运行环境与实际资源 | [光滑目标合成及真实 Torch 验证](../records/smooth-choice-functional-gate.json) · [独立无优化器复算](../runtime/smooth-choice-dsw-refined/shard-000-verified.json) · [真实单步时延](../records/online-latency.json) · [计算池已结束任务资源账本](../records/compute-ledger.json) |

训练任务单的 argv、源文件指纹、节点资源与依赖可逐项查看。运行时的实际节点、开始/结束时间留在计算池；模型配置、逐场预测、正式分数和检查点位于本任务目录。资源账本按任务完整占用时长乘以获配卡数，只累计已经结束的本项目计算；上游模型预训练、复用标签的历史生成、DSW、正在运行的任务另计。云端算力利用率另查节点的实际分钟采样。[两段闭环的分钟采样](../records/cloud-closed-loop-engineering/summary.json)

下面两条是小规模复核入口。第一条只读取既有训练输入并把技术回执写入指定位置。第二条从当前匿名正文与附录重建论文 PDF。重做完整训练应使用任务单里的相同配置，并置于独立输出目录。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B src/smooth_choice_gate.py --out records/smooth-choice-local-recheck.json
bash paper/build.sh
```

## 追加的正式证据

| 可以核查的问题 | 入口 |
| --- | --- |
| 同一个动作头确实能到达高分最近项时，损失是否仍排除它 | [160,750 条实际读出回放和全部 2,048 场统计](../runtime/executable-witness/panel-2048/summary-verified.json) · [独立核验方式](executable-witness-verifier.md) · [宽盒三种光滑损失](../runtime/smooth-choice-full2048/summary-verified.json) |
| 简单三个动作的矛盾能解释多少真实场景，能否迁移到另一组命令 | [2,048 场严格分类](../runtime/high-low-witness-full/groups-04/summary.json) · [中位数例图来源](../records/high-low-witness-illustration.json) · [跨菜单全部与独立追加样本](../runtime/cross-menu-expand2048/revealed/summary.json) |
| 新监督延伸为什么停止 | [训练低分标签的九臂三种子](../results/aux-preference-tune/paired.json) · [开发集条件分配及预测误差](../results/conditional-supervision/statistics.json) · [独立词表高分区域的预登记判据](../runtime/high-return-graph-public/revealed/complete.json) |
| 闭环执行的设置是否可重复 | [HUGSIM 3,488 个控制器配对回合](../results/hugsim-controller-sensitivity/complete.json) · [NavSafe 16 卡两流逐步等价](../runtime/navsafe_senior_ppu/runs/engineering-concurrency-dlc-v1/gate/complete.json) · [AlpaSim 三个单流与一个双流](../records/alpasim-parallel-numeric.json) |
| 下一阶段的模型如何冻结和验收 | [第一骨干八种配方完整确认](first-backbone-objective-confirmation.md) · [原图全量在线训练及恢复](online-levels-engineering.md) · [两阶段开发门与评分](online-levels-eval-engineering.md) · [原生观测和公开教师交叉比较](native-teacher-factorial.md) |
