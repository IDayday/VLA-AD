# WOD-E2E 冻结模型外域评测

2026-12-04 · 使用 WOD-E2E v1.0.0 官方公开验证集，评测所有具备有效人类偏好标签的目标帧。已验收的 93 个 TFRecord 分片提供 479 个标签帧，来自 478 个场景。一个场景有两帧标签，另一个场景无标签。公开分类表有 10 个实际类别，Spotlight 不在该集出现，结果记 NA，Overall 按实际出现类别等权宏平均。单帧 RFS 使用官方代码 revision 99a4cb3ff07e2fe06c2ce73da001f850f628e45a。比较区间在实际类别内，以源场景为配对抽样单位，同一场景多帧同时抽入。没有使用测试集，没有 Waymo 训练、权重选择、适配参数调优或榜单提交。

首要比较固定论文主头 native-soft-mix-271011、同一生成器的原始 winner、同容量 teacher-native-soft-mix-271011。补充报告全 A 六分项辅助读出与同 G2 e004 骨干的原生专家（单轨迹，20261122）；全头共享同一个工程适配和同一批视觉/姿态输入，每帧只提取一次主干特征。前三个头和六分项共用已核验的同一 64 轨迹候选几何，沿用已有的两个 sigmoid 分量均值 readout。冻结记录固定骨干、模型与代码 SHA、标签和样本清单。

Waymo 提交网格为 0.25–5.00 秒的 20 个点，当前后轴原点，x 向前、y 向左。原生 RFS 使用 3 秒及 5 秒两个位置。G2 定制头产出 0.5–4 秒的 8 个位置。共同 4 秒结果通过原点和轨迹点作线性插值，计算与最高评分参考的 ADE 和 FDE。共同 5 秒对照同时纳入原生专家的前四秒，所有臂均用最后半秒的 XY 位移作为固定速度推到 5 秒，再在 4Hz 网格使用官方评分器。该结果度量「冻结策略 + 统一预测末速度补齐」在公开验证集的表现。单列原生 G2 的原始 6.4 秒轨迹按真实 10Hz 时间插值取前 5 秒。两种专家结果同时保留，便于量化共同补齐的影响。人工参考只供 CPU 评分，预测代码不读取偏好标签。

复用团队从官方原件提取的因果 JPEG 和镜头标定，按现有 Waymo→Edge 路径从 8 路源图重投影到 6 路 Edge rig，继承固定射线映射、边缘补齐和目标 rig 标定。对齐 G2 已有 HUGSIM 入口的 22 个观察槽及 camera_pixel_bounds；从 Waymo 因果状态按历史速度估计历史航向，当前时刻按 Waymo 定义取零，导航取当前官方指令，未知映射 G2 第四状态并沿用该状态的提示。前向与长焦取 −2、−1、−0.5、−0.1、0 秒，其他四路取 −1、−0.1、0 秒。匿名使用 10Hz 帧号计时。一条目标帧官方图像场景仅在 −0.3 秒起可用，沿用 G2 HUGSIM 已有的因果首帧填充，并保留真实捕获时刻。该帧有真实当前图像、偏好标签及过去自车状态；同时给出 478 条完整历史子集的敏感性。

资料：[官方挑战协议](https://waymo.com/open/challenges/2025/e2e-driving/) · [官方数据说明](https://waymo.com/open/data/e2e/) · [官方提交结构](https://github.com/waymo-research/waymo-open-dataset/blob/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src/waymo_open_dataset/protos/end_to_end_driving_submission.proto) · [官方评分定义](https://github.com/waymo-research/waymo-open-dataset/blob/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src/waymo_open_dataset/protos/end_to_end_driving_metrics.proto)
