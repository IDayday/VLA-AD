# NAVSIM 原生执行几何

固定 DriveSuprim 发布的 8,192 条 10 Hz 候选。使用 NAVSIM 原生 `PDMSimulator` 的 `BatchLQRTracker` 和 `BatchKinematicBicycleModel`，在当前后轴局部坐标重放每条命令。每条轨迹保留 0.1 至 4.0 s 的 40 个 `(x, y, yaw)`，单位为 m、m、rad，候选索引沿用发布词表。训练和推理可用执行几何查场景特征，提交至评分器的动作仍用选中候选的原命令坐标，避免重复跟踪。[执行编译和查询](../src/tracking_geometry.py) · [表来源与哈希](../cache/tracking-native-v22/TABLE.json)

两个固定评测版本均用 40 步、0.1 s 的同一 tracker 和 bicycle 公式。原生场景构建器显式初始化方向盘角为 0，速度和加速度来自当前场景自车状态。本表使用观测向量的有符号纵向速度 `aux[...,16]` 和纵向加速度 `aux[...,18]`。横向速度和加速度不影响 10 Hz bicycle 后续坐标演化。对实际物理研究另提供用四个已观测位姿估转角的诊断函数，和原生协议的零转角保持口径一致时不启用。表没有读取地图、未来状态、支路评分或测试集分数。[v1.1 场景初值](/mnt/workspace/ReCogDrive/1015-query_fp32_baseline/runtime/navsim/planning/scenario_builder/navsim_scenario.py:173) · [v2.2 场景初值](/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/planning/scenario_builder/navsim_scenario_utils.py:39)

## 查询

表在 `cache/tracking-native-v22`，41 个速度格点覆盖 −2 至 32 m/s，低速区加密，并交叉 −6、−3、0、3、6 m/s² 五个加速度。沿两维插值，角度用最短角差插值。超出网格时按边界夹取。可单独读取候选和时间索引。`COARSE_STEPS=[4,9,...,39]` 取 0.5 至 4.0 s 的八个查询点。若需按 0.5 s 命令提交，重新按 `--interval 0.5` 编译，因为评分器从稀疏命令再插值的路径不同。对于本表，正式评分传 `--interval 0.1`，提交 40×3 原命令。

```python
import numpy as np
from tracking_geometry import TrackingLookup, COARSE_STEPS

tracking = TrackingLookup(task / 'cache/tracking-native-v22')
poses = tracking.query(vx, ax, ids=np.array([42, 105]), steps=COARSE_STEPS)
lookup = tracking.as_torch(device)
executed = lookup(aux[:, 16], aux[:, 18], candidate_ids)
```

Torch 返回 `[B,K,8,3]`，支持共享 `[K]` 候选或逐样本 `[B,K]`。DSW 单线程 CPU 下 Torch 和 NumPy 查询最大差 1.91×10⁻⁶。64 动作、单场景 NumPy 中位 0.159 ms，8,192 动作中位 14.1 ms。Torch 四场景批、64 动作中位 0.562 ms，8,192 动作中位 30.4 ms。四 CPU 编译 69.3 s，文件 806 MB。速度/曲率拟合按候选重复使用，实测与未修改的原生模拟器逐位一致。[编译记录](../evidence/tracking/build.log) · [CPU 查询性能](../evidence/tracking/lookup-benchmark.log)

## TRAIN 真值验证

从原始训练日志读当前纵向/侧向速度和加速度，和指标缓存的 `ego_state` 核对。原生验证在同一候选上执行 `transform_trajectory` → `get_trajectory_as_array` → `PDMSimulator`，再将全球坐标回转到自车后轴。两协议验证使用独立进程与各自固定原生实现。普通面板等概率选择训练 log、每 log 一条；压力面板从已落盘的 28,096 个训练观测取纵向速度、加速度两端和约 0.2 m/s 的低速分支，保持 15 个不同会话。压力面板的扫描全部在网格范围。

| 协议与面板 | 日志×动作 | 直接局部 native 最大 XY | 查表位置 P95 | 查表位置最大 | 查表 Top-8 邻居召回 | 命令 Top-8 邻居召回 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| v1.1 常规 | 12×69 | 0.170 mm | 4.31 mm | 57.8 mm | 99.77% | 68.61% |
| v2.2 常规 | 16×69 | 0.155 mm | 5.52 mm | 3.83 m | 99.71% | 69.84% |
| v2.2 压力 | 15×69 | 0.191 mm | 12.8 mm | 66.5 mm | 99.35% | 71.70% |

邻居以八个时刻的座标差以及等效 `3.089m×航向差` 平均距离计算。v2.2 常规面板内，在 37,536 个同场景候选对中有 136 对的命令平均位置差至少 0.5 m，而执行平均位置差至多 0.2 m。用偏移 3 m/s 的状态查询，位置误差 P95 升至 3.275 m，Top-8 召回为 93.29%。仅去掉加速度条件，位置误差 P95 升至 0.376 m。以上是几何误差和邻居一致性，不含评分收益。[v1.1 逐例证据](../evidence/tracking/native-v11-grid.json) · [v2.2 逐例证据](../evidence/tracking/native-v22-grid.json) · [压力面板](../evidence/tracking/native-v22-grid-stress.json)

单个已定位的最大误差来自候选 5305。该条命令几乎静止，原生控制器在约 8.0–8.1 m/s 的窄区间出现突然分支，网格角点对应终点横向约 +5 m 和 −3.8 m。连续插值在分支切换处不能还原真实终点，直接用 `NativeExecution(load_vocabulary()[ids]).run(vx, ax)` 可对指定候选作精确审计。历史航向估转角也不是原生初始化的替代，v2.2 常规面板使用该估计的点误差 P95 为 0.581 m。[离群动作与局部速度扫查](../evidence/tracking/outlier.log)
