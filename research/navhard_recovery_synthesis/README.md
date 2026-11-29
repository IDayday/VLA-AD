# 自驾场景恢复数据：现有构建链路与尝试

这是截至 2026-11-26 的研究快照，目标是在训练集场景中修改自车或关键交通参与者，构造匹配的历史观测、反应式交通和高质量恢复轨迹，再用于驾驶模型的轨迹生成训练。**目前没有通过完整视觉和对象一致性门槛的恢复训练数据集，也没有证据表明合成数据改善了 VLA。**

## 已验证到哪里

| 路线 | 已完成 | 主要限制 |
|---|---|---|
| WorldEngine / MTGS | 训练场景中的模型动作、自车与周车联合状态、多相机渲染、PDM/网格候选和自定义物理检查；一例生成连续前视画面 | 近视角形变、背景重影与未建模交通参与者；模型驱动样例为诊断，不能用于训练 |
| AlpaSim MTGS | 与 WorldEngine 共享场景资产和状态的渲染组件对照；本地 actor 位姿缓存保护通过 A→B→B→A CPU 和 GPU 检查 | 两者使用同一资产，并非独立重建比较；不等于完整 AlpaSim 服务或交通闭环。保护仅适用于固定资产、固定相机、单线程 |
| HUGSIM | 原生场景、车辆移动、多相机及受控前车组件渲染 | nuScenes 的时间、米制尺度、道路接地与后轴对齐尚未完全验证，不能直接使用生成标签 |
| StreetWorld | CUDA–EGL 修复与动态对象渲染；背景和天空消融 | 前景对象移除后背景仍有车影；简单高斯屏蔽也产生空洞，尚不具备训练画面质量 |
| SimScale | 公开恢复样本及混训配方的单种子试点 | 使用已有公开数据；没有打通官方原始场景到完整恢复序列的生成器 |
| Cosmos 3 | 模型卡与场景控制接口检查 | 环境安装未完成，尚未做模型推理 |

关键交通参与者的受控实验需要特别区分：早期 `probe_worldengine_lead_braking.py` 直接修改私有 IDM 状态的数值结果已因缓存和占据几何同步问题撤回，**不得用于训练或效果结论**。后续 `probe_62c1_controlled_lead_v2.py` 在原生传播和占据更新路径中施加控制，并检查占据几何；其场景仍存在未建模行人、信号绑定和重建因果性等问题，尚不能升级为合格样本。参见原记录 `refine-logs/WORLDENGINE_CONTROLLED_LEAD_PROBES_20261125.md`。

## 数据流程

1. 从训练集挑选具有足够时间跨度、原始日志、地图、相机和可编辑对象资产的源场景；同一原始 session 及所有衍生样本必须放在同一数据分组。
2. 在同一个世界中生成可执行的 ego 历史与受控交通参与者历史。受支持车辆可按 IDM 响应，其余参与者显式回放；必须记录未支持对象，不能把它们当成不存在。
3. 在决策时刻从同一物理状态生成连续图像、模型所需历史与相机标定。ChainFlow 示例从 10 Hz 世界取 −1.5、−1.0、−0.5、0 秒，构成 `4×11` ego 状态；该模型配置使用决策时刻四相机画面。
4. 用 PDM-Closed、候选网格或其他规划器生成并复执行恢复候选，对碰撞、可行驶区域、航向、信号、TTC、舒适性和进展逐项筛查。候选需要在相应的交通响应下评分；这些自定义检查不等于官方 NavHard/EPDMS。
5. 检查每个时间、相机和 actor 的像素与物理状态、动态背景、缺失对象及资产因果性；所有检查通过后才可以写入训练清单。已失败的尝试保留失败原因，不放宽门槛。

`reports/` 保存原始平台比较、连续恢复、对照协议和单案例记录。它们引用的 `operations/` 文件属于原研究目录，未放入本仓库。

2026-11-29 的新尝试及 3×3 轨迹交叉评分见 [前车反事实与规划交叉筛选](reports/COUNTERFACTUAL_LEAD_20261129.md)；这是单场景物理诊断，尚未完成视觉准入。

## 示例与证据

- 本地原始研究目录：`/mnt/project/navhard-recovery-research-20261124T170555Z`。原始日志、素材、环境、checkpoint 和结果仍在该目录，未包含于本仓库。
- 同场景 0 m 与 −0.5 m 偏移、PDM 恢复视频：`operations/be726_idm_recovery_render_20261126/comparison/recovery_pair.mp4`；PDM 与 ChainFlow 同状态比较：`operations/be726_chainflow_future_render_20261126/comparison/pdm_vs_vla.mp4`。这两个视频只是训练场景诊断，视觉质量未通过，IDM 车辆较远且未观察到近距离响应。
- 链路调用入口：`tools/qualify_joint_traffic.py`、`tools/joint_world.py`、`tools/qualify_joint_snapshot_teacher.py`、`tools/render_joint_world_probe.py`、`tools/render_be726_idm_recovery_pair.py`、`tools/build_be726_chainflow_histories.py`、`tools/check_joint_observation_inputs.py`。具体参数与当时的资源配置保存在原始 `operations/*/commands.log`。
- AlpaSim 单实例缓存保护：`tools/alpasim_mtgs_cache_guard.py`，验证代码为 `tools/test_alpasim_mtgs_cache_guard_cpu.py`；StreetWorld EGL 保护及验证分别为 `tools/streetworld_egl_guard.py` 与 `tools/test_streetworld_egl_guard_cpu.py`。

`tools/` 是研究目录中全部顶层 Python 脚本的原样快照，包含探索性、历史和失败分支，**不是经过重构的统一生产流水线**。`tools/SHA256.json` 保存快照哈希；部分脚本把研究根目录、主机或中间产物写死，且部分历史结果已被后续纠正。要复现实际实验须使用对应的原始数据、环境、命令、源码和记录，不要直接批量运行这些脚本。原始 `operations/` 和数据资产不在 Git 中，单独 checkout 不构成完整可复现环境。

## 外部代码与本地改动

实验调用的上游仓库与 revision 如下；未将其源码或模型权重提交到这里。`patches/` 记录当时外部工作树的本地 diff，需在对应 revision 上检查适用性；它们是任务内改动，不声称已被上游采纳。

| 项目 | revision |
|---|---|
| [WorldEngine](https://github.com/OpenDriveLab/WorldEngine) | `13463cf1cbf83823578ba255f533cfce33bf3ced` |
| [AlpaSim](https://github.com/NVlabs/alpasim) | `b965462a95d8c942a5fd78f7429d764a6d43c182`（MTGS 组件检查版本） |
| [HUGSIM](https://github.com/hyzhou404/HUGSIM) | `62c690d39fd90020e68a196bd8bcc1c4d4191f2e` |
| [StreetWorld](https://github.com/zju3dv/StreetWorld) | `73846ed44eadf3767f59d4fd08a7e6ef86f91d0b` |
| [SimScale](https://github.com/OpenDriveLab/SimScale) | `07c3305c5cd4c4d517ce913749bb6f713b81e9b1` |
| [ChainFlow-VLA](https://github.com/AFARI-Research/ChainFlow-VLA) | `0f3565f66546139a0183bc5807d5f7234ae2d4b0` |
| [NAVSIM](https://github.com/autonomousvision/navsim) | `0a380a9063d7162ec93d0f51e9990ebac585f720` |

HUGSIM 补丁把 Open3D 改成按需导入，并补充 CUDA 编译所需头文件；ChainFlow 补丁保留默认 detach 行为，同时支持研究用在线梯度、UNKNOWN 导航命令和按需加载 LMDeploy。它们不代表单靠这些补丁即可复现原实验。

可以在具备 NumPy 的 Python 环境运行两项无 GPU 组件回归：

```bash
cd research/navhard_recovery_synthesis/tools
python test_alpasim_mtgs_cache_guard_cpu.py
python test_streetworld_egl_guard_cpu.py
```
