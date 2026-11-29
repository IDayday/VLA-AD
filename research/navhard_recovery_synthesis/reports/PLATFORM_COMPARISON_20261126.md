# 自主恢复数据链路：组件比较记录

截至 2026-11-26，本研究将画面渲染与规划/交通响应独立评测。所有以下新渲染均为组件诊断，尚无训练数据准入结论；不以单个场景排名整个平台。实验协议见 `FACTORIAL_SYNTHESIS_BENCH_PROTOCOL_20261126.md`。

| 模块/平台 | 本地状态 | 本次证据与主要限制 |
|---|---|---|
| SimScale | 已使用公开恢复样本及混训配方做 FPD 单种子试点；该 FPD 初始化本身已接触 SimScale | 在单帧自定义恢复组件指标上，recovery-G 与 baseline 的 session 配对差约 +0.146，区间跨零；recovery-S 为 +2.481。不是官方 NavHard 改善、不是针对当前 VLA 自行生成数据的结论。原始报告 `results/p1_single_seed_20261124T1850_v2/REPORT.md`。 |
| WorldEngine | 本地能用模型动作、联合 ego/NPC 状态渲染多相机并构建教师；形成单源工程样例 | 近距离新视角有形变，若干行人和其他对象无独立资产；目前缺完整参与者和视觉真实性资格。`WORLDENGINE_62C1_CHAINFLOW_SINGLE_CASE_DIAGNOSTIC_20261125.md`。 |
| HUGSIM | 官方场景与独立车辆组件已实际渲染，也完成了受控前车试验和局部未来输入毒化 | 不是完全未调通；但官方 scene-0071 对原始数据精确时序、坐标尺度及接地尚未验证，旧动力学中的场景单位不能直接视为米。`operations/hugsim_nuscenes_calibration_20261125/INTERPRETATION.md`。 |
| StreetWorld | CUDA–EGL 问题已修复；真实场景前景运动、A-B-A、单对象移除、所有对象移除和 sky 消融完成 | 固定画面可重复，但 SUV 与工程车样残影在无动态资产、无 sky 时仍出现在静态高斯栅格输出。不能直接移动前景后用于训练。初次模型加载约133s，后续 800×450 单视角帧约0.03–0.12s；单次共享卡测试，含不同 actor 数量，不是跨平台基准。`operations/streetworld_0071_nosky_probe_20261126/results/`。 |
| AlpaSim MTGS | 直接组件使用 WorldEngine 的同一份 nuPlan 资产和同一状态成功渲染；任务内修复同时间 actor 位姿缓存并通过 GPU A-B-B-A | 原始组件在相同时间/actor ID 但位姿变化时错误复用缓存。guard 限单线程、固定资产及相机；完整 AlpaSim runtime、交通闭环与其默认 NuRec 后端尚未跑通。`operations/alpasim_mtgs_cache_guard_20261126/results/summary.json`。 |
| PDM-Closed | 已导出原生 35-grid 的一次选中轨迹并与模型/离线网格教师同快照执行 | 对 step30 单例，PDM 通过自定义 gate、原始进度31.80m；teacher通过、33.33m；ChainFlow 选中未通过、43.70m。PDM有地图与精确模拟 actor 等特权输入；样本经过结果引导选择。归一化进度依赖候选，不能用它比较绝对进度。`operations/pdm_native_same_snapshot_20261126/EXPERIMENT_AUDIT.md`。 |

StreetWorld 额外尝试对 SUV 包围盒附近的静态高斯做透明度屏蔽：共屏蔽 1,676 / 1,656,666 个中心，残影依然存在且出现新的纹理空洞，因此这个简易修复失败；撤销后画面恢复。详见 `operations/streetworld_0071_bbox_mask_probe_20261126/results/summary.json` 与该目录下视觉诊断图。

PDM-Closed 也完成了 step25 对照（自定义 gate 通过，原始路线投影进展 32.71m；ChainFlow 选中轨迹未通过），与 step30 来自同一 TRAIN 场景且后一状态由前一模型轨迹推进得到，因此这两个快照不独立。交叠计数是同一前车的连续逐帧记录，不是事故次数。PDM 使用特权地图与 tracked actors，离线网格 teacher 还会访问各候选未来；这不是公平的感知基准排名，也不是官方 NavHard 评测。

为补充标注筛选，对 3 个候选场景各取一张前视原图，使用 COCO SSDLite320 整图和 6 个重叠裁窗做探索性 person 筛查（阈值 0.20），三张均无检出。其尺寸、遮挡和域偏差可能导致漏检；这既不能证明画面无人，也不能证明序列、其他相机或背景资产合格。人工还需检查画面中的疑似小目标。完整结果与权重哈希见 `operations/front_person_screen_20261126/results/summary.json`。

视觉对照：`operations/streetworld_0071_hug_anchor_20261126/results/source_hugsim_streetworld_qualitative.png` 是原始 nuScenes、HUGSIM 与 StreetWorld 的同地点时间邻域图，HUGSIM 尚未完整配准；`operations/alpasim_mtgs_same_world_v2_20261126/results/same_asset_worldengine_alpasim.png` 是 AlpaSim MTGS 与 WorldEngine 在同一份资产、同一状态、同一前视相机的组件比较。前者不是可量化的同相机对齐，后者不是两套独立重建。

在任何 VLA 训练前，还需同一世界状态下逐 actor/相机/时间戳一致性、背景去残影及被遮挡区域恢复、全参与者支持、恢复轨迹复执行、资产时间因果性和真实训练/最终测试隔离。失败和不支持的情况应保留，不能靠放宽门槛宣称完整数据链路。
