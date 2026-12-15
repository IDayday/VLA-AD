# nuScenes 原始视觉候选与逐拍标注框

**6 个新开发行程中，60 条 Qwen 直接解码轨迹均成功取得真实几何评分。** 每个场景的十条轨迹都不同，4 秒最大端点差距从 0.524 到 1.212 米。五场十条都通过，另一场十条都在 3.501 秒与同一辆带真实标注的车重叠；该场的真实日志自车轨迹没有重叠。原生首条、按路线进度挑选、几何共识、最强固定生成方式与可读取整张标签表的后备选择均为 5/6。以公开交通体日志为准，这 6 组中没有通过更换候选即可消除的碰撞。24 个不同记录的确认输入已冻结，开发场结果只能说明当前六例。[开发逐场策略及候选差异](../results/nuscenes/development-decisions.json) · [逐条发生时刻与实例](../results/nuscenes/development-native-scores.json)

| 开发行程的场景 | 每组不同轨迹 / 10 | 4 秒最大端点差，米 | 停留在官方路线上的投影进度范围，米 | 八个标注时刻均无接触的条数 / 10 |
| --- | ---: | ---: | ---: | ---: |
| scene-0848 | 10 | 0.840 | 38.55–39.35 | 10 |
| scene-0031 | 10 | 0.813 | 23.99–24.77 | 10 |
| scene-1109 | 10 | 1.212 | 13.61–14.82 | 0 |
| scene-0331 | 10 | 0.596 | 18.73–19.32 | 10 |
| scene-0221 | 10 | 0.524 | 5.97–6.50 | 10 |
| scene-0298 | 10 | 0.820 | 32.89–33.70 | 10 |

六例的贪心和正常采样语言，搭配 IL、RL 动作头与预先锁定的专家噪声，组成每场十个原生动作。候选没有做几何扰动。以同一噪声单独解码和按注册菜单批量解码，开发板最大 XY 差为 0.081 米；确认 PC/加速器配置固定相同批大小。开发第一例真实 12 张图经 QwenDriveProcessor 生成四拍三视图图像张量和 16 点自车历史。六次推理合计 53.23 秒，中位每例 7.74 秒，含开发单条一致性重跑，排除权重加载。[开发预测及种子](../results/nuscenes/development-infer/rank-0.json) · [CPU 原生处理器回执](../results/nuscenes/smoke-preflight/b17cedb711dc49098c519ef8280d005b.json)

## 场景是否独立

团队盘的 nuScenes trainval 有 850 个场景、68 个原始 log。先排除全部 19 个已能重放的 HUGSIM nuScenes 重建、官方 mini 以及团队已有两窗冒烟（合计 31 个已知场景、23 个原始 log），再从剩余 45 个 log 中每个最多取一例，以固定哈希冻结 6 个开发及 24 个确认场景。确认中 Boston Seaport 有 10 例，Singapore One North、Queenstown、Holland Village 分别有 7、5、2 例。30 个锚点在同一地图上的最小两两距离 75.56 米，离上述已知场景的抽样行驶中心线至少 80.26 米。各锚点都位于 v1.3 官方扩展图的 drivable_area 多边形内。此处“新”指本项目已查对的记录，无法由此证明基础模型的预训练从未接触对应公开数据。[冻结规则](interface-nuscenes-freeze.md) · [冻结名单](../inputs/nuscenes/roster.json) · [输入/地图复核](../results/nuscenes/input-audit.json)

三种曝光均取不晚于相应输入时钟的最后一帧，共核过 360 张真实图、尺寸和 SHA256。曝光比目标时钟早 25.702–79.867 毫秒。相对运动用 CAN 50 Hz 自车坐标系中的速度和加速度，过去 1.5 秒重采样至 10 Hz；决策时刻最多保持一个短的未到达 CAN 插值段，未来材料没有进入输入。对照同一时刻官方 LiDAR_TOP 对应的 ego pose，30 例最大平移差 0.1695 米、偏航差 0.00444 弧度。转向命令只读采集前规定的 CAN 推荐路线，在局部路线向前约 30 米处判断转向。原生相机的视场、镜头与训练域存在差异。[官方时间与标注定义](https://www.nuscenes.org/data-format) · [官方 CAN、车辆姿态和推荐路线](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/can_bus/README.md)

## 直接几何与反应式反馈的用途

逐帧监督使用原始 sample_annotation 的世界坐标中心、物体朝向和宽长。每条候选的原生输出有 50 个 10 Hz 位姿，以真实 8 个后续标注键帧时间插值，做四轴鸟瞰矩形相交，保留物体身份、类型与时间。标准自车评价轮廓为长 4.084 米、宽 1.85 米、中心前移 1 米。这个指标仅检查所选八个 2 Hz 时刻是否与已标注物体的鸟瞰框重叠，不包含责任归属、两帧之间的漏检或任何高度分离。官方 3D 框保留在真值文件，可核查这些边界。[CPU 评分实现](../src/nuscenes/geometry.py) · [真实开发标注](../inputs/nuscenes/development-boxes.json)

开发板共有 1,348 个逐帧对象框。用真实日志自车和单独的强制重合夹具先对照 Shapely 的多边形相交，共 2,696 个矩形对逐项一致。再对 60 条原生候选进行 13,480 次矩形对判断，读取、解析和准备开发文件实测 18.5 毫秒，整板向量几何 17.8 毫秒，额外仿真或外部询问为零。这些计时是在本机文件已就绪时取得，原始大表的一次性提取应另计。逐项封存后重放查询数可作为研究抽象，不能将它解释成此接口产生的真实付费请求。[独立几何夹具](../results/nuscenes/development-geometry-smoke.json) · [原生计时](../results/nuscenes/development-native-scores.json)

本板的交通未来取自原始行驶日志，其他车辆不会因提交不同轨迹而改变。项目另用 nuPlan 原生 IDM 检验交通响应。若将来需要在相同 nuScenes 记录上验证学习式交通，NVLabs 的 TBSim/BITS 明确发布了 nuScenes 数据接入、v1.3 地图组织、空间规划器、多车预测器及预训练 checkpoint 入口。需要另核对 trajdata 预处理、时间标尺、受控自车写入、训练是否泄漏、未执行分支的响应和原生权重；当前没有在本板运行该交通模型。[TBSim 官方代码与实作示例](https://github.com/NVlabs/traffic-behavior-simulation) · [BITS 作者论文](https://arxiv.org/abs/2208.12403)

## 确认板入口

24 个确认输入已完成相机、CAN 与地图核验，真实模型与未来框结合后的正式成绩需在指定 DLC 实验后生成。工程验收的 16 卡各自从同一原始开发案例重解 10 条，与 DSW 对照分词哈希、噪声种子、轨迹形状与逐分支最大偏差。正式 24 景按照第 i、i+16 个记录分派给第 i 个加速器，rank 0–7 各两景，rank 8–15 各一景。两个命令由已绑定同一公共计算池的指定 16 卡作业调用。节点内动作保持一次提交、每卡模型常驻。确认原生轨迹形成回执后再提取该板未来标注、执行 CPU 几何与策略比较，保留实发/几何/结果三类成本人口径。[DLC 启动与身份核对](../src/nuscenes/dlc_node.py) · [每卡复算](../src/nuscenes/dlc_worker.py) · [预算与进度基线](interface-nuscenes-progress-rule.md)

```bash
python -B src/nuscenes/dlc_node.py smoke
python -B src/nuscenes/dlc_node.py confirm
python -B src/nuscenes/prepare.py boxes --split confirmation
python -B src/nuscenes/geometry.py --split confirmation
python -B src/nuscenes/decisions.py --split confirmation
python -B src/nuscenes/choices.py
```
