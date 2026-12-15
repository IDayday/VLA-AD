# HUGSIM 同背景交通作用配对

冻结的 436 个场景配置按重建场景配对，共得到 1,056 个同重建的候选对。主库有 **286 个严格的空 plan 对单车配置**，来自 78 个独立重建。196 个新增车由 `ConstantPlanner` 驱动，首帧三视角至少一个可看到变化。90 个新增车由 `AttackPlanner` 驱动，其中 86 对首帧有明显变化、4 对 RGB 完全相同。固定动作交换主组使用 196 个可见、交通外生的恒速对，共覆盖 78 个独立重建。KITTI-360、nuScenes、PandaSet、Waymo 分别有 53、22、60、61 对。[样本验收](../inputs/world-pairs/acceptance.json)

| 数据 | 位置 | 说明 |
| --- | --- | --- |
| 场景输入与来源 | [worlds.json](../inputs/world-pairs/worlds.json) | 完整冻结 YAML、重建与相机配置、初始非视觉输入、交通体资产与尺寸、六个动作/相机/交通轨迹的原始引用。 |
| 配对和排除 | [pairs.json](../inputs/world-pairs/pairs.json) | 全部 1,056 对。每对附差异字段、计划分类、噪声配对与主组首帧差分。 |
| 原生首步 action bank | [first_actions.npz](../inputs/world-pairs/first_actions.npz) | 依次为 pair、world（空场／有车）、head（IL／RL）、seed（21／22／23）、time、coordinate。原生 `native` 形状 `(286,2,2,3,50,3)`，`submitted` 为 2 Hz 八点。另含文本和同种子噪声摘要。 |
| 可见性与物体轨迹 | [visual_and_actor_evidence.json](../inputs/world-pairs/visual_and_actor_evidence.json) | 校准投影、实际像素支持、两重置后首图时刻物体状态和历史闭环的姿态来源。 |
| 外生对象时序 | [constant_actor_traces.npz](../inputs/world-pairs/constant_actor_traces.npz) | 196 个主对从首图到 5 秒、每 0.25 秒的新增车框。以 `pair_id` 对齐。 |

## 配对与可见性

- 按同一静态重建、同一相机配置，在 YAML 中逐字段比较。仅将名称标签 `mode` 和研究所操纵的 `plan_list` 排除在背景比较外。再逐项比较首步实际自车框、速度、加速度、导航命令、历史帧时刻和相机成员。三种子在两世界间的动作噪声摘要全部逐槽一致。仿真种子由场景 ID 产生，文件中保留差异。恒速交通与场景种子独立，首帧比较直接使用既有画面。
- 316 对同重建空对单车候选中，有 30 对因 `start_ab`、HD map 开关或 SH 阶数差异排除。扩展配置保留 2 对同序共同车辆之上加一车、7 对同车辆资产仅一条 actor 计划变化，以及 673 对复杂多变化。复杂变体不进入单车因果对照。
- 采用 seed 20261122 的 IL 首步记录，逐像素比较 Qwen 实际使用的三个视角。每视角统计 RGB MAE、任意变化像素、通道差大于 2 的像素、最大连通区、边框及 8×12 空间网格内四个最密格的比例。可见阈值为同视角至少 32 个通道差大于 2 的像素，且最大连通区至少 16 像素。样例面板为按类别和数据集散列选择，左列空场、中列有车、右列为差分，保留 15 个世界的跨 seed 重复 RGB 审计。[可见对示例](../inputs/world-pairs/panels/08b79efb58325349.jpg) · [首帧不可见对示例](../inputs/world-pairs/panels/2e0997ea32c94d3a.jpg)
- 主组使用实际新增车辆的高斯点位置、光学相机标定和首帧实测位姿计算独立矩形投影，再加 8 像素边距。受影响视角的投影区占画面面积中位数为 2.45%，包含全部通道差大于 2 像素的 98.73%。162/196 对投影外三视角逐像素完全相同，180/196 对投影外没有通道差大于 2 的像素。15 个同一世界跨模型和种子的首图全像素一致。应使用每对的实测投影外数值陈述像素级一致性。[RGB 与物体来源验收](../inputs/world-pairs/visual_and_actor_evidence.json)
- 物理 actor 轨迹使用 `plan_list` 的 `a,b,height,yaw,v`、`3DRealCar/*/wlh.json` 和同重建地面参考。归档 `data.pkl` 对应事实闭环，提取字段仅限时钟和物体框。AttackPlanner 的首个可用物体框在首步执行后的 0.25 秒，并随自车状态响应。它的时序仅作来源证据。独立变量锁定、打包、RGB 检验均不读取成绩。

## CPU 两世界动作评估

```python
from world_pair_physics import evaluate_pair, controls_for_native

controls = controls_for_native(native_50x3, ego_common, horizon_s=4.0)
result = evaluate_pair(pair_id, controls, ego_common, t0_s=0.0,
                       include_route=True, include_background=False)
```

`ego_common` 为世界坐标 `[x_forward_m, y_left_m, yaw_ccw_rad, velocity_mps, steer_right_rad]`，缺省使用实际首帧。每行 `controls` 是 `[acc_mps2, steer_rate_right_radps]`，一行 0.25 秒，`t0_s` 相对首图且必须取整步。模型输出的 50 点是相对初始自车的 x 前、y 左、yaw，0.1–5.0 秒。`controls_for_native` 把 x/y 锚在同一世界后用原修正控制器跟踪，延长至原计划末端之外的查询使用末点保持。首个控制与实际首步比较，接下来的控制来自固定首步参考轨迹的跟踪。

- 对一个动作仅积分一次 HUGSIM 自行车方程，并把同一个运动状态序列交给两个世界。前景框使用分离轴余量，非正表示接触。空世界余量为正无穷。返回完整共同运动、纵向位移、路程、每个世界的前景首碰时刻和停止前实际路程。接触检查在 0.25 秒网格上，也检测首图是否已相交。
- 原执行入口重置两次，每次都推进规划器一次。HUGSIM 首图实际显示的是恒速 actor 推进两步后的状态，循环从该状态继续。恒速规划器只接收自己的状态和步长。对所有主对两世界可复用相同自车动作。交通参与者做紧急避让、让行或反应时，需要另行渲染和闭环模拟。
- `include_route=True` 额外使用原环境的离最近重建相机参考轨迹距离与原进度阈值。它给出路线偏离代理。可选 `include_background=True` 从静态场景权重用原语义和不透明度条件恢复障碍点，以同样的自车体积与 >100 点判定检查背景接触。背景开关已通过实际 checkpoint 冒烟。
- 12 个固定配对、24 条实际 IL 首步记录通过数值验收。平面位置和航向的最大绝对偏差为 4.82×10⁻⁷ m 或 rad，前景框各列含航向的最大绝对偏差为 1.76×10⁻⁷ m 或 rad。[首步对齐](../inputs/world-pairs/physics-parity.json) · [原生动作和显式控制四格冒烟](../inputs/world-pairs/physics-smoke.json)
- 196 条恒速新增车轨迹已与事实回合首 5 秒可用时间步逐步核对。标注框中心位置最大差值为 0 m，航向最大差值为 2.02×10⁻⁷ rad。[物体时序核验](../inputs/world-pairs/visual_and_actor_evidence.json)

正式闭环包含后续模型重规划、渲染和独立评分。本接口衡量同一初始参考轨迹或显式控制下的短窗物理接触和运动。

```bash
OPENBLAS_NUM_THREADS=1 python -B src/world_pair_build.py
OPENBLAS_NUM_THREADS=1 python -B src/world_pair_physics.py --parity-count 12
OPENBLAS_NUM_THREADS=1 python -B src/world_pair_evidence.py
```
