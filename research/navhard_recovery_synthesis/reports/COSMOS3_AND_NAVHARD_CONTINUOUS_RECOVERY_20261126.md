# Cosmos 3 与 NavHard 风格连续恢复样例

## 已核实的 NavHard 设置

论文在专家记录四秒终点附近预先采样：横向以 0.5 m 为间距覆盖到 ±2 m，纵向以 5 m 为间距且在 ±4 m/s² 四秒可达范围内；从人类轨迹集合匹配合理航向与历史，并过滤动力学差异及 NC/DAC/DDC/TLC 约束。Stage 2 在预生成的偏移观测上再次规划四秒；总分按第一阶段终点对各预生成场景进行邻近加权。引用 [Pseudo-Simulation for Autonomous Driving](https://raw.githubusercontent.com/mlresearch/v305/main/assets/cao25a/cao25a.pdf)。

本研究当前从训练集同一场景出发，用平滑目标和 LQR 执行逼近目标横向网格，**没有复现官方人类轨迹检索，不能声称完整复现 NavHard**；记录的 0 m 和 −0.5 m 实际横向分别为 −0.0000033 m 与 −0.5000454 m，纵向均约 +0.2 m。两个执行前缀均未出现自定义几何交叠；native PDM 恢复未来均出现前车交叠，未通过自定义门槛。结果：`operations/navhard_grid_world_62c1_20261126/results/summary.json`、`operations/navhard_grid_plan_62c1_20261126/results/summary.json`。

## SimScale

SimScale 论文描述两段式 LQR + IDM 响应仿真，结合 3DGS 多视角序列，恢复专家有基于人类轨迹检索与 PDM-Closed 两类。官方仓库 main 的已检出 revision `07c3305c5cd4c4d517ce913749bb6f713b81e9b1` 提供既有合成数据、训练及评测脚本，尚未找到用于从原始场景重建与生成整条合成序列的完整一键生成入口。这里的实现属于依论文原则组合已有公开模块的工程近似，不应称官方代码已跑通。论文：https://openaccess.thecvf.com/content/CVPR2026/papers/Tian_SimScale_Learning_to_Drive_via_Real-World_Simulation_at_Scale_CVPR_2026_paper.pdf

## Cosmos 3

已从 NVIDIA 官方 model card 确认 `nvidia/Cosmos3-Nano-Sim-Auto` 是 16B 模型，以每相机世界场景图（WSM）控制视频、文字以及可选初始 RGB 为条件，能够按时间块生成多视角视频；可联合 LiDAR。HF API 查询返回 `gated=false`、`private=false`、revision `bea7452062866fdd8eebe4c38f305d02baed3699`。权重未下载、推理未成功运行，不能声称生成效果或 A800 可用。https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Auto

代码核查用 `NVIDIA/cosmos-framework` HEAD `a3fb34690e157972a9d04244c11b16022c9d6479`。Git LFS 自动拉取无关示例较慢，已中止并尝试禁用 smudge 恢复；checkout/index 恢复尚未完全成功，现仅视为源码检查。`ddp` 现有环境的 `python -m cosmos_framework.scripts.inference --help` 首个报错缺 `tyro`；后续依赖尚未验证。官方示例默认四 GPU、CP=4，示例的 Sim-Auto 要 FlashAttention-4；原模型卡列 Hopper/Blackwell，用户可用机器目前检查到 A800（Ampere），因此**标准路径兼容性与共享卡显存预算均未证明**，需要隔离环境、兼容后端和限额小样本。通用 Cosmos 框架支持 Ampere 不等于该模型示例已在 Ampere 上验证。

首次 `uv sync` 因 Megatron-LM 拉取网络中断失败；HTTP/1.1 与降低并发的第二次尝试已拉取两个 Git 依赖，但在限定 600 秒内未完成依赖构建/下载，被 timeout 终止。原始日志为 `operations/cosmos3_runtime_setup_20261126.log` 与 `operations/cosmos3_runtime_setup_retry_20261126.log`；未完成安装，也未加载模型运行。缓存和任务内隔离环境均保留以供恢复。

转换同一场景需要先把时间同步的 ego/actor pose、相机标定和地图导出为 RDS-HQ，再用官方 WSM4 生成控制视频；仅有 RGB 视频无法唯一还原这些控制，不能伪造信号灯与地图。官方 renderer 需要独立 Python ≥3.11、EGL 和视频依赖。保留未知场景字段，不视其为空白真值。

## 已完成的前一个视频

`operations/recovery_video_pair_62c1_20261126/comparison/recovery_pair.mp4` 为先前模型行为触发状态，不是上述 NavHard 网格样例；−2 至 +4 秒按 5 Hz 采样，文件为 31 帧、播放 6.2 秒。两分支决策画面逐像素一致；ChainFlow 与前车几何交叠后末帧穿入车辆导致前车不再可见，不能称安全通过。缺少部分对象独立渲染资产，禁止进入训练池。

## IDM 与自车历史新样例

训练场景 `be72645dc38f5056` 依 t4 横向终点比较0米与−0.5米；PDM两条轨迹在各自响应式世界通过当前自定义未来 gate 且前缀无碰撞，不能扩大为官方 NavHard 分数。−0.5米的实际横偏−0.500016m、纵偏+0.244m；两分支决策朝向相差约4.8°，不是纯位置平移。两分支的唯一 IDM 车辆决策时在后方约43米，没有观察到近距离的响应；其他参与者按日志回放。视频 `operations/be726_idm_recovery_render_20261126/comparison/recovery_pair.mp4`，每分支前视5Hz、−2至+4秒，四个历史时刻另存四相机。

视觉复核失败：决策后视卡车明显半透明重影，左视树木杆体涂抹；最近没有独立资产的世界车辆约7.26m。仅凭当前图无法判定前视黑色部分是否渲染空洞。不可用于训练。

模型历史来自同一10Hz执行世界的step25/30/35/40，间隔0.5秒。ChainFlow实际特征为4×11（相对当前位姿3、速度2、加速度2、导航指令4），该配置仅使用决策时刻的四路相机图；两个分支的CPU特征形状、车体速度差分和追加伪造未来帧不改变输入的检查均通过。该投毒测试不证明重建资产本身未使用未来信息。参见 `operations/be726_history_input_check_20261126/`。

ChainFlow在−0.5米样例上已做一次真实前向：原生64候选中选30；相同初态、同一反应式交通与LQR执行，双方均无碰撞记录，PDM通过自定义gate，ChainFlow因车道保持分量未通过。详见 `operations/be726_chainflow_selected_score_20261126/results/summary.json`。仅单个TRAIN场景、画面质量有缺陷、PDM使用特权地图/actor；不支持整体排名或训练效果结论。

该同一偏移状态下的PDM与VLA执行前视比较视频为 `operations/be726_chainflow_future_render_20261126/comparison/pdm_vs_vla.mp4`。两方法接管状态及决策图像完全一致；复用同一段输入历史，各自回放其执行未来。IDM参与者较远，未观察到后续因这两种ego动作产生响应差异，不说明复杂交互已被验证。
