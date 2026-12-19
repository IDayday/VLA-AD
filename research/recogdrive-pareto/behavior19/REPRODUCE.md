# 复核与重跑

## 公开数字核对

在本目录运行 `python3 verify.py`，仅用 Python 标准库核对样本规模、行为计数、配对差值、分项和各试验的逻辑一致性。公开统计已匿名化。场景级重放需具备对应的授权数据与既有 ReCogDrive 仿真环境。

## 环境和输入

- 使用 Python 3.10、NumPy 1.26.4、SciPy 1.11.4、Shapely 2.1.2、CasADi 3.7.2 与 pandas 2.3.3。日志回放使用 NAVSIM V2.2 的单阶段控制器和原始指标。
- 本轮代码是工作区增量。将本目录置于与 `directed19`、`recover18`、`grow18`、`gridstart18`、`full19`、`prior17` 和 `intentfull17` 同级的空目录。既有依赖包括冻结的 gridstart18/snapshot 内的跟踪器、指标与二次规划模块，directed19 的路网检查及相似道路先验，以及 full19 的分层候选。上游路径按实际安装位置配置。没有这些上游模块和原始缓存时只能运行汇总核验。
- 数据为 103,288 帧 NavTrain、18,072 个连续片段、四座城市的 nuPlan 地图、NavTrain V2 指标缓存、DriveSTA targets32 与扩展先验。旧库 full19 有解 89,341 帧、684,604 条候选。选样用 prior17/census 的固定 4,096 帧，训练日志按种子 190610 切分。整体扩展另用 intentfull17/shards 的位姿和速度预筛。轨迹、逐场景编号、演员标识、模型、日志与集群配置未上传。
- 本轮为离线 CPU 求解。轨迹每 0.5 秒一个位姿，共 8 个位姿。跟踪器每 0.1 秒采样。计算量比较使用进入有效性过滤前的候选数，旧粗候选在原有组合函数输出端计数，不含生成过程中已丢弃的样本。候选数不能代替实测耗时。

## 顺序

请在新的运行目录重放。输出目录支持跳过已完成的片段，修改算法后应使用新的输出目录。下列命令会重建同名汇总。

```bash
bash run.sh context19.py
bash run.sh pilots19.py
bash run.sh test19.py dev dev3 72 7
bash run.sh test19.py hold hold3 0 8
bash run.sh interactions19.py hold3 275
bash run.sh comparison19.py
bash run.sh budget19.py
bash run.sh gap19.py
bash run.sh goal19.py --check
bash run.sh stats19b.py
bash run.sh matched19.py
bash run.sh checkbudget.py
python3 verify.py
```

- `pilot_v1.py` 与 `pilot_v2.py` 保留开发阶段设计。`diagnosis19.py` 是相位诊断工具。使用最初版本的提案函数才能复现早期跟踪滞后。最终版额外核对共享线类型，开发批所有通过记录的边界类型均为 0。
- `comparison19.py` 重新构造原 GT、DriveSTA、网格以及粗参考变体，用与新方法相同的行为和执行检查。未运行旧库的回放反馈、二次优化或限额选轨。直接候选组只取来源 81、82。对照组每个来源和每种行为抽首个有效代表做单条回放，新方法对全部保留结果做单条复核。
- `budget19.py` 只读取每帧粗候选池的数量作为上限。它使用三个切入时长和相邻车道采样，按目标距离交替覆盖分支。该补测在看到主结果后设计，属于事后分析。主实验与补测均按日志整簇有放回抽样 5,000 次，种子 190624，分位数区间只用于描述当前场景选择下的差值。
- `gap19.py` 的 107 个通过场景中，统计组合前后同一辆车的相对顺序。107 帧之外没有新增轨迹。第一阶段的周车分析针对 154 个存在非保持行为的帧，旧库和新库的互动结果只在该子集比较。没有借此估计整个 NavTrain 的交通行为概率。
- 用 `bash run.sh goal19.py --row ROW --xy X Y --tolerance 0.75` 指定后轴中心的自车坐标终点，单位为米，前方为正 x，左侧为正 y。替换 ROW、X、Y。无可行解时返回空列表。
- `bash run.sh expand19.py` 另建补充库。按事件日志断点续跑，运行中查看 expansion/status.json。创建 expansion/STOP 可暂停。输出中 old_pair 为旧库同一指标，keep_switch 为本轮独立结果，标签仍有重叠，未执行合并、去重或跨帧选轨。
