# SimScale GTRS 离线教师的源域验证

本项检查 SimScale VoV 伪专家是否提供了与 G2 和 DrivoR-85k 不同的可学行为。教师只读取已获准的 NAVSIM TRAIN 真值场和 SimScale 源训练偏移观测。正式部署仍是同一 G2 VLM、自训参考头和已有多候选读出。若进入训练，先在 NAVSIM 核查 A 的 v1 ≥94 或 B 的 v2 ≥92，再用同一权重、打分、阈值和插值设置评 NavSafe 280。

[NavSafe 作者榜](https://navsafe-vail.github.io/#leaderboard)给 GTRS-Dense-V2-99 标注 DS 74.25 ± 0.07。其[论文 v2](https://arxiv.org/html/2609.26618v2)报告不同汇总的三种子结果 73.54 ± 0.84，并描述 16,384 条轨迹。公开资料未将榜单项与某个权重的 SHA-256 对应，项目的 PPU 280 名册与作者榜也各有自己的评测版本。此处选定的是 [SimScale VoV 伪专家 NAVHARD 公开权重](https://huggingface.co/datasets/OpenDriveLab/SimScale/blob/97db3f9/SimScale_ckpts/GTRS_Dense/gtrs_dense_vov_sim_expert_navhard.ckpt)。[SimScale 作者模型表](https://github.com/OpenDriveLab/SimScale#%EF%B8%8F-model-zoo)分别列出伪专家与纯奖励权重，不能合并引用。代码和公开权重仓库列 Apache-2.0，公开的 SimScale 衍生数据列 CC-BY-NC-SA 4.0。现有源资产只读，未新增数据下载。

下载采用历史获准的师兄美国 DMIT HY2 跳跃出口。工作区将该线路登记为 `DMIT-HY2`，`/mnt/workspace/net-run DMIT-HY2 --check` 核验实际 HTTPS 出口后，权重和词表的请求分别由同名的单命令固定线路执行，作用域限该命令及其子进程。下载回执留校验结果、字节数和公开来源。下载前项目台账为 2,857,168,977 字节。本次新增 340,212,603 字节，合计 3,197,381,580 字节，低于许可上限 500 GB。[工作区线路与预检说明](../../../ENVIRONMENT.md#代理与独立-curl)

冻结比较使用 24 个不同源记录的 TRAIN 真实原帧，以及 12 个不同源记录的 SimScale 已存 clean/offset 对。筛选依据为文件齐备、来源、偏移所在四分位和固定哈希顺序。真实 TRAIN 三个计划分别交给项目使用的 NAVSIM v1/v2 原生评分器，保留进展、碰撞、可行驶区域、方向和信号灯，不把单场 `score_no_ec` 当完整 v2。偏移对只评价原始摄像机和自车状态下的四秒计划及记录轨迹变化，因为此批帧没有相应原生度量缓存。两面板均保存 8 个 2 Hz 相对 SE(2) 位置、轨迹距离与初步速度/转向差异。数据入口、抽样与模式写在项目 `runtime/edge-external/gtrs-teacher/source-roster.json`，模型输出另签。

24 个真实原帧上，GTRS、DrivoR-85k、原生 G2 的 v1 分别为 92.71、92.55、88.77，v2 去跨帧舒适分别为 94.00、88.80、88.92。各 24 条里碰撞合规均为 24，行驶区域合规为 24、23、23。GTRS 的 v2 进展 0.8655 介于两参照的 0.9135、0.8166。四秒整轨与 DrivoR、G2 的平均位置差为 1.73 m、1.12 m，分别在 17/24 和 10/24 的场景上达到 1 m。原生评分逐场逐臂单条复验共 96 次／版本。

12 个源偏移对上，GTRS 相对两参照的偏移输入轨迹差为 2.31 m、1.91 m。三个教师对同一 clean/offset 变化的平均轨迹响应为 2.36 m、2.03 m、1.39 m，源记录为 1.35 m。GTRS 在偏移场的记录轨迹 ADE 为 2.29 m，两参照为 1.62 m、1.53 m。它提供了不同的响应，但对记录轨迹的贴合度较低，需要由同输入、同容量的学习对照和完整原生 v2 验证其用途。[逐场结果和原生回执绑定](../runtime/edge-external/gtrs-teacher/comparison.json)

参考头对照固定使用同一 192 宽 `TrajectoryHead`、初始化、训练顺序、轮数与损失。三个学生只替换离线行为目标，分别来自 GTRS、公开 DrivoR-85k 和原生 G2。原始 5,120 个 TRAIN 行和偏移输入中三个教师都具备的行共同使用，偏移只取 `fit`。使用既有 G2 因果输入。部署保留共同的 G2 多候选生成器、两路打分、ε=.008 与 1/3 插值，仅以各自学习的直接参考头替换原直接均值。完整 NAVTEST v2 达 92 的冻结 GTRS 读出才进入同一 280 闭环；两个同曝光学生首先作为完整 v2 归因对照。
