# World4Scorer 对学生自己的连续规划集合评分

真实 DSW PPU 上，外部评分入口对八个不同日志的原生 World4Scorer 候选集合逐项复现原入口。每场的 64 条轨迹、每条的六个 logits 共 3,072 个数逐位相同，v1 与作者 v2 权重下的完整排序和首选均相同。该结果允许用同一套已冻结评分模块比较教师的 64 条轨迹与学生自己生成的 64 条轨迹。 [真实逐场对照](../runtime/edge-own-support/teacher-on-student/gate/DSW/complete.json)

## 接口与实验口径

作者前向从四路当前相机和可见自车状态编码场景。评分步骤用路线生成器输出的物理轨迹构造位置嵌入，将嵌入和场景 token 送入 `future_predictor`，加上对应自车 token，再读取六项 `scorer` 输出。外部入口复用这条与作者 `clover_aux_loss` 的候选库评分相同的路径，以给定物理轨迹直接进入位置嵌入。生成器的候选 query 或末层隐状态不进入 scorer。发布检查点实际的 `num_poses` 为 8，训练入口里只有在候选短于模型 `num_poses` 时才会线性外推。当前学生的 8 个后轴相对位姿直接与原生 scorer 输入对齐。

每条轨迹的分数依赖所在候选集合。`future_predictor` 对 64 个位置嵌入做自注意力，也读取相同的场景 token。实测固定槽 0 的轨迹和观测并去掉其他 63 个候选，该槽六项 logits 的最大变化达到 2.07018。比较因此按完整 64 槽的菜单进行。当前无须为学生轨迹做额外时间外推，对原动作的外部复评已经纳入上面的等价核对。

输出 `values[N,64,2]` 的两列使用与现有 `W4S(T)` 一致的归一化打分。v1 为作者 `(1,1,0,5,5,2)`，v2 为作者单帧 `(10,13,6,14,15,2.1)`。单场输出是冻结网络预测值，原生仿真评分来自独立评分器。本研究每臂只纳入此前已登记的 5,120 个 FIT 场景，使用冻结学生的动作文件。正式推理结果的解释须标明集合条件和输入来源。 [外部评分器](../src/edge_world/external_scorer.py) · [归一化与物理打分配方](../src/edge_world/official_selection.py)

## 已绑定输出

发布版和 g2 学生都使用两个已预登记种子 `271011`、`271012`。领取条件包括对应两份 `actions.npz` 和 `complete.json` 可读。程序逐个验证输入 SHA-256、5,120 个唯一 FIT 键和 `N×64×8×3` 动作轴，然后在分配的 16 枚物理 PPU 上重放 DSW 的八场原候选逐位门，同一观测只编码一次并依次使用两个冻结动作集合评分。

输出为 `runtime/edge-own-support/teacher-on-student/{release,sft-g2}/winner-{271011,271012}/values.npz`，使用对应输入的 token 行顺序。接受回执 `complete.json` 记录 `values_sha256`、学生动作 SHA、评分器规模、场景覆盖和两版排序对照。g2 学生评分从尚未领取的 g2 节点迁至发布版节点，等待该节点的教师第 3 段后以优先级 1 领取。原实验的候选与原生仿真四格可独立进行。 [发布版任务定义](../runtime/edge-own-support/teacher-on-student/release-work/dispatch.json) · [g2 任务定义](../records/edge-cluster/tasks/c4-1202-edge-world4scorer-on-student-sft-g2-release-v2.json) · [g2 任务迁移回执](../runtime/edge-own-support/teacher-on-student/sft-g2-work/redispatch.json) · [16 卡导出器](../src/edge_world/external_export.py)

发布版两臂于 05:27 UTC 接受，均提交 5,120 × 64 × 2 个数值，耗时 194.86 秒。16 枚物理 PPU 上的八场重复对照逐位相同，两个口径的首选各 16/16 一致。 [种子 271011 回执](../runtime/edge-own-support/teacher-on-student/release/winner-271011/complete.json) · [种子 271012 回执](../runtime/edge-own-support/teacher-on-student/release/winner-271012/complete.json)

g2 两臂也已接受，均提交 5,120 × 64 × 2 个数值，耗时 161.88 秒。发布版节点的 16 枚物理 PPU 复验原候选 logits 逐位相同，作者两个口径的首选各 16/16 一致。 [种子 271011 回执](../runtime/edge-own-support/teacher-on-student/sft-g2/winner-271011/complete.json) · [种子 271012 回执](../runtime/edge-own-support/teacher-on-student/sft-g2/winner-271012/complete.json)
