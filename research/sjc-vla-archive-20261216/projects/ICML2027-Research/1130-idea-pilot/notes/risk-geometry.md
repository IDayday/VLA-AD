# 仿真反馈预算实验的候选轨迹几何特征

每条轨迹有 30 个特征，包含与当前可见障碍物的最小间距、恒速近似下的首次可能接触时刻、静态道路边界余量，以及由候选轨迹估计的速度和加速度。几何特征仅用于离线评分代理、残差二阶矩与配对送评。输入包含当前及历史时刻的人工标注框与静态高清地图，属于离线可用的增强观测。部署动作头选择器仍使用原有前置场景特征。

## 时间与来源

- 候选为 `inputs/candidate-bank/candidates/{TRAIN,TUNE}/*.npz` 的 Qwen-Drive 已提交 2 Hz 轨迹，时刻为决策后的 0.5 至 4 秒。读取且校验候选分片 SHA-256、token、log 和两头三种子顺序。场景的原始日志路径及当前帧索引来自 [NAVSIM 数据清单](../../../ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json) 的 TRAIN/TUNE 索引。
- 每个 token 只将 `[frame_index-3:frame_index+1]` 送入几何计算并绑定当前 token。原始 NAVSIM pickle 的存储单元是完整日志，读取整文件时会解序列化同日志记录。该 token 的后续帧不会被索引或用于计算。白名单为当前/历史时间戳、自车平移和四元数、当前自车速度和地图 ID，以及标注的 `gt_boxes`、`gt_names`、`track_tokens`。记录中的 `gt_velocity_3d`、人工未来路线、评分文件、缓存和锁箱标签均未作为输入。
- x 向前、y 向左、yaw 逆时针，原点为当前后轴。报送轨迹的取样口径见 [候选库代码](../src/build_candidate_bank.py)，公开历史与同轴关系见 [Qwen 输入代码](../../../Qwen-Drive/1126-batch1-baseline/code/nav_input.py) 和 [NAVSIM 物体框坐标转换](../../../ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/planning/scenario_builder/navsim_scenario_utils.py)。
- 同一物体由 `track_tokens` 关联。历史检测中心转到当前后轴坐标，以真实时间做过当前检测点的线性拟合。在视野中首次出现、无可用匹配或速度超过 55 m/s 的动态物体保留当前框，速度按零外推并单独留下邻近特征。静态类别同样以零速度外推。只外推当前帧已出现的障碍，朝向和尺寸固定。
- 四城地图来自 `/mnt/data/navsim/maps/*/*/map.gpkg`。道路、车道、车道连接器、路口和停车区域投影到地图 UTM 网格并栅格化为 0.5 m 单元。对图层并集计算带符号的边界距离，截断在 ±20 m。地图用候选自车四角和车身中心查询。地图位置以当前后轴绝对坐标锚定。构建来源、EPSG、图层及文件元数据写在每张栅格内。[地图构建](../src/risk_map.py)

## 特征定义与适用范围

- 物体框与自车框使用两个矩形各自的朝向轴计算分离余量。余量非正表示接触或重叠。正值为分离轴投影而非欧氏最短距离，统一截断到 25 m。后轴到自车车身中心取 1.461 m，车身轮廓长 5.176 m、宽 2.297 m。
- 轨迹按最密 0.25 秒重采样，同时记录每秒时间窗余量、重叠时刻和比例。在每个采样位置，按候选的局部速度及物体恒速进行 1 秒的平移扫掠，计算局部预碰撞时间和相对决策时刻的首次可能接触。类别余量含同向领先、横向移动、静止、行人或自行车、缺历史速度五组。一个障碍物可属于多组。
- 静态道路特征记录候选四角余量、车身中心余量、四角出界比例和首次出界时刻。无满足条件的物体用 25 m 表示，无首次事件用 6 s 表示。长窗恒速预测容易和实际转弯、遮挡后出现、停车或交通交互分离。静态地图有 0.5 m 栅格误差。动力学特征从原候选采样间隔估计，以当前速度为其起点，未经过闭环跟踪。以上均为仿真前代理输入。

## 读取与复核

```python
from risk_geometry import load_risk, risk_features, scene_from_log

token, geometry, columns = load_risk("TRAIN")
# geometry[scene, head=(il, rl), seed=(20261121, 20261122, 20261123), column]
assert (token == candidate_bank.token).all()

scene = scene_from_log(frames, case["frame_index"], case["token"])
new_geometry = risk_features(new_candidates, scene)
# 输入轴 (..., time, (x, y, yaw))，输出轴 (..., column)。
```

默认输入为从 0.5 秒开始的 2 Hz 候选。非默认采样可以传 `times=`，时刻必须严格递增并在 5 秒内。新种子使用相同几何版本、坐标、4 秒报送轨迹和列序。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B src/risk_map.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python -B src/risk_geometry.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python -B src/verify_risk_geometry.py
```

[全量验收](../results/risk-geometry/acceptance.json)记录输入分片版本、源码和地图摘要、实际覆盖及候选顺序。[真实场景与合成检查](../results/risk-geometry/verification.json)记录各样本的时间、坐标与对象类别，并核验直行碰撞示例和侧移无接触示例。

## 源数据验收

单个 CPU 进程耗时 197.3 秒。全量复核候选 token 与原库逐行一致，103,288 个 token 无重复，619,728 条候选的全部特征有限，四城地图覆盖完整。

| 划分 | 场景 | 候选 | 有历史速度的动态框 | 至少一次投影重叠的候选 | 至少一角地图出界的候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TRAIN | 85,813 | 514,878 | 3,254,781 / 3,418,455 | 59,323 | 18,161 |
| TUNE | 17,475 | 104,850 | 678,446 / 712,601 | 11,890 | 3,561 |

几何计数为代理触发次数。它们的判别力由单独冻结的评分代理与预算试验验证。

## 新种子输入

`python -B src/build_lockbox_risk.py --follow` 从冻结的 128 场景清单与逐场景预测回执得到 `results/risk-geometry/lockbox.npz`。它按 manifest 的索引排场景，按 `il_greedy`、`rl_greedy`、`rl_sampled` 排分支，按回执的 32 个固定候选槽位排动作种子。同一 NPZ 包含 `token`、`branch`、`action_seed`、`risk`、`feature_names` 和采样时刻。伴随的 `lockbox.json` 保存 manifest、预测回执、地图和源码的 SHA-256。该入口只读当前/过去的原始观测和 score-free 预测回执，无评分依赖。[新种子构建](../src/build_lockbox_risk.py)

新种子几何已验收。形状为 `(128, 3, 32, 30)`，12,288 条轨迹的特征均为有限值，token、分支和种子逐项对齐冻结清单。四城地图均可用，地图和代码摘要与 TRAIN/TUNE 一致。[新种子验收](../results/risk-geometry/lockbox.json)
