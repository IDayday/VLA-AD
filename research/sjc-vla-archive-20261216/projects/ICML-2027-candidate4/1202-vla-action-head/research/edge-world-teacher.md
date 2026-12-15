# 额外公开教师与完整监督集扩展

2026-12-04 04:12 UTC，登记于 World4Scorer 在新训练行程的实际前向和新学生原生结果之前。该公开模型为单帧四相机规划器，在作者协议中同时达到 94.0 PDMS 和 91.4 单阶段 ePDMS。其发布训练脚本把作者的训练、验证日志并入拟合集，检查点按作者验证选择。所有使用它的实验均作为额外监督研究。项目的 1,536 场内部确认只对新学生头隔离，正式 NAVTEST 才能检验额外资源的跨测试表现。

从发布的 DINOv2、公开规划器和 NAVSIM 每场锚帧四路当前图像及可见自车状态导出一次原生模型前向，保留 64 条实际生成的轨迹、六项原始 logits 和两个固定打分组合的单帧 top-1。v1 排序逐项取作者配方。当前早期 v2 缓存沿用项目 DrivoR 选择设置，舒适权为 2.0；作者 World4Scorer `lam0` 单帧选择的舒适权为 2.1。这一区别影响选择列，保留的候选和 logits 可直接用 2.1 重排。训练读取范围固定在项目 TRAIN。一次步的边界样本须与相应参数下的作者原生 `predict_step` 在实际 PPU 上对齐。将 8 个原生 0.5 秒位姿交给下游模型，保留并核验原始候选轴。教师的可见输入以当时相机和自车观测为限。团队已有的公开权重文件与作者散列逐字节一致；本次额外网络下载为 0 字节。

先用 5,120 个真实学生拟合场景完整复算两位已有教师、日志动作及两套 World4Scorer 决策的单轨原生 TRAIN 分和分歧。若至少一套选择在对应原生 v1 或 v2 单场分上比 DrivoR-v1 或示范提高 0.30 分，且按源录制配对的区间下界为正，则继续扩展该额外教师。若两种选择本身数值接近，保留两个选择的相同前向，只提名预设 v2 单帧权重的世界模型轨迹与 DrivoR-v1 做两教师替换。纯模仿、固定教师以及依据源场原生分的逐样本择优均为对照。任何强教师单独实测的成绩只记到教师行。

本轮的全量神经头首先在 72,075 个源录制拟合场景训练。所用教师及是否使用公开候选累计分别记录。内部选模维持 22 个录制的设计集，原先 23 个确认录制用于报告固定方法，新的正式代表在进入 NAVTEST、NavHard 与外部零泛化测试前封存。 [作者模型与原生执行入口](https://github.com/World4Scorer/World4Scorer/tree/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9) · [公开权重与来源](../runtime/edge-world-teacher/source.json)

## 真实硬件与逐场导出

DSW 单卡的 4 个 FIT 场景里，两套固定排序权重从同一前向候选中取出的轨迹均与相同参数下的作者 `predict_step` 逐位相等。单帧批大小 1 与批大小 4 分别在真实 PPU 通过此检查，正式短窗采用与现有单场归档完全相同的批大小 1。

DLC 实机比较同 4 场的 CPU 与 PPU 输出。CPU 的 1、2、4、8 线程均复现两套 top-1 索引。全 64 轨的最大位姿分量差为 0.00177，六项 logits 的最大差为 0.00460。各线程配置在 48 核上乐观线性外推 5,120 场需要 28.8–39.5 分钟。CPU 未通过预登记的数值与 15 分钟预算；正式 5,120 场仍采用原生 PPU。 [CPU 和 PPU 原始数值回执](../runtime/edge-world-teacher/exports/cpu-parity-v1/cpu-vs-ppu.json) · [DSW 联合作者轨迹逐位验证](../runtime/edge-world-teacher/smoke-cuda-b1/complete.json)

在 `dlc1y655hnd6ohva` 上每卡常驻 1 进程，进程先独立比较与 DSW 相同的四场、两版作者预测和全部 64 轨与六项 logits，并用真实 UUID 核对 16 卡覆盖。工程门通过后复用常驻进程，从绑定的 FIT 原日志按录制和帧号分块导出。`teacher.npz` 中 `tokens` 为行标识，`token_sort_idx` 可直接用于排序查找，`proposals[N,64,8,3]`、`logits[N,64,6]` 和 `selected[N,2]` 保留完整候选轴。`v1_plan`、`v2_plan` 逐项从同一候选表以索引提取。逐块回执锁定 token 顺序、文件 SHA 和物理设备。只有总收据发布后才接受全 5,120 场。

World4Scorer 短窗优先级 −1，等待本项目第二次 G2 受控检查点完成。CPU 窗口监控等待 16 卡导出退出，随后 G2 从同一输出根开始正常结束的分阶段续算。每阶段每进程最多 12 个现有 64 场分块，按当时实际剩余分片数确定阶段总数。release 资源安排独立。 [固定 FIT 清单](../runtime/edge-world-teacher/exports/priority-fit/plan.json) · [正式 16 卡任务](../records/edge-cluster/tasks/c4-1202-edge-world4scorer-fit-v1.json) · [G2 正常分阶段入口](../src/edge_backbone/stages.py)

04:28 UTC 完成 5,120 场、80 个分块的正式导出，覆盖 740 个原始日志。计入启动、真实 16 卡逐位门和最终合表，耗时 154.93 秒，吞吐 33.05 场/秒；单进程峰值 PPU 已分配显存 460.50 MiB。两版选中同一候选的有 2,104 场，选中不同候选的有 3,016 场。重新核对 NPZ SHA、全部 FIT 场景键顺序及 v1/v2 向量对候选索引的逐位一致性。该表用于随后原生闭环代理分复算，教师选择的真实分数和置信区间仍由原生评价回执给出。 [真实 16 卡一致性门](../runtime/edge-world-teacher/exports/priority-fit/gate/accepted.json) · [接受回执](../runtime/edge-world-teacher/exports/priority-fit/complete.json) · [按 token 可索引轨迹表](../runtime/edge-world-teacher/exports/priority-fit/teacher.npz)

## 通过原生门后的完整 FIT 扩展

预登记面板的 v1 原生评分中，World4Scorer-v1 为 97.2110，DrivoR-v1 为 96.8358，按行程配对提高约 0.375 分，95% 区间 [0.170, 0.588]。随后按约扩展到 85 个录制的 72,075 个 FIT 场景。完整教师的既有 5,120 场原样沿用。剩余 66,955 个场景按日志边界排为三个独立任务，三个清单互不重叠，也都与优先面板无交集。

| 独立任务 | 新场景 | 启动先后 |
| --- | ---: | --- |
| `c4-1202-edge-world4scorer-full-fit-part1-v1` | 22,333 | G2 第 1 阶段后。届时已就绪的多候选学生优先领卡 |
| `c4-1202-edge-world4scorer-full-fit-part2-v1` | 22,148 | G2 第 2 阶段后 |
| `c4-1202-edge-world4scorer-full-fit-part3-release-v2` | 22,474 | 发布版节点空闲时，与 G2 第 2 阶段并行 |

各段目录 `exports/full-fit-part-{1,2,3}` 包含锁定的 `rows.json`、`plan.json`、逐块 `chunks/chunkNNNNN.npz` 和同名 `.json` 回执。每块最多 64 场。分段总表与验收固定为同目录 `teacher.npz` 和 `complete.json`。第三段先在同级 `full-fit-part-3-release-node` 写入隔离结果，检查计划、逐场 token、块 SHA 及总表后发布到原标准目录，最后写入接受回执。最终 CPU 合表重新按日志、帧号和 token 排序。验收覆盖全部 72,075 个索引，且逐位对照原 5,120 个样本的每个原字段，验证复用数组。 [第一段计划](../runtime/edge-world-teacher/exports/full-fit-part-1/plan.json) · [第二段计划](../runtime/edge-world-teacher/exports/full-fit-part-2/plan.json) · [第三段计划](../runtime/edge-world-teacher/exports/full-fit-part-3/plan.json) · [第三段迁移记录](../runtime/edge-world-teacher/exports/world-gpu-window/part3-redispatch.json) · [全表合并任务](../records/edge-cluster/tasks/c4-1202-edge-world4scorer-full-fit-merge-v2.json)

第一段于 04:59 UTC 接受全部 22,333 场，349 个文件块。包含交接后的启动、四场 DSW 逐位复验和合表，总耗时 650.10 秒，34.35 场/秒。 [第一段正式接受](../runtime/edge-world-teacher/exports/full-fit-part-1/complete.json)

作者 v2 单帧 2.1 权重的选择保存在独立 `author-selection/<阶段名或full-fit>/{selected.npz,complete.json}`。16 卡短任务先用原冻结公式逐场复现 `v1` 和 `v2-2.0` 的已存索引，再从同一份 logits 读取 `v2-2.1`，复用未改变的 64 条前向轨迹。后续学生和正式论文的作者选择列以这个独立接受回执为准。第三段读出随本段 PPU 作业完成。G2 节点训练原对照时，第二段与全表作者读出迁至空闲的发布版节点。 [第一段作者读出](../records/edge-cluster/tasks/c4-1202-edge-world4scorer-author-part1-v1.json) · [第三段导出和作者读出](../records/edge-cluster/tasks/c4-1202-edge-world4scorer-full-fit-part3-release-v2.json) · [第二段和全表读出任务](../records/edge-cluster/tasks/c4-1202-edge-world4scorer-author-part2-full-release-v3.json) · [两份未领取定义迁移](../runtime/edge-world-teacher/exports/world-gpu-window/author-part2-redispatch.json)

优先 FIT 面板的作者校正产生 7 个不同的 v2 选择，8 个真实场景另经作者原 `predict_step` 重放逐位一致。校正后的 v2 原生单场训练指标 `score_no_ec` 为 95.60984，相对 DrivoR-v1 增加 0.126 分，95% 区间 [−0.222, +0.483]，未通过该项扩展门。同一批原始候选和六项 logits 的 SHA 保持一致。 [5,120 场作者选择验收](../runtime/edge-world-teacher/author-selection/priority-fit/complete.json) · [对应原生训练分](../runtime/edge-world-teacher/author-selection/priority-fit/native-summary.json)

第一段作者读出于 05:00 UTC 接受。16 个物理 PPU 在 3.19 秒内逐项复现 22,333 个既存 v1 与 v2-2.0 选择，并得到 52 个采用作者 2.1 后改变的 v2 选择。[第一段作者单帧选择回执](../runtime/edge-world-teacher/author-selection/full-fit-part-1/complete.json)

第三段于 05:42 UTC 接受 22,474 场、352 块。发布版节点的 16 物理 PPU 用 542.78 秒完成，与 DSW 的四场复验逐位一致。发布计划和行表与最初冻结版 SHA 相同。随后同节点用 3.45 秒逐场复现原存 v1 和 v2-2.0，并得到 50 个采用作者 2.1 后改变的 v2 选择。[第三段原始回执](../runtime/edge-world-teacher/exports/full-fit-part-3/complete.json) · [隔离成果发布凭证](../runtime/edge-world-teacher/exports/full-fit-part-3-release-node/publication.json) · [第三段作者单帧选择回执](../runtime/edge-world-teacher/author-selection/full-fit-part-3/complete.json)

第二段接受 22,148 场、347 块，耗时 563.13 秒，随后全部 72,075 场合表接受。按 token 重排后，原 5,120 场的所有候选、原选择和分项 logits 逐位相同。发布版节点的 16 物理 PPU 对第二段重读发现 43 个作者 v2 选择变化，完整合表重读发现 152 个变化。两次重读均逐场复现原存两列。[第二段原始回执](../runtime/edge-world-teacher/exports/full-fit-part-2/complete.json) · [72,075 原始合表](../runtime/edge-world-teacher/exports/full-fit/complete.json) · [第二段作者单帧选择回执](../runtime/edge-world-teacher/author-selection/full-fit-part-2/complete.json) · [统一作者选择回执](../runtime/edge-world-teacher/author-selection/full-fit/complete.json)
