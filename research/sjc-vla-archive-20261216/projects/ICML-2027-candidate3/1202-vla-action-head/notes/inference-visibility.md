# NAVSIM 运行时可用量及历史记忆口径

16:42 UTC 核对公开接口并在新验证中追踪。官方文档把每个请求的相机、可选激光与自车历史限制为四帧。EgoStatus 的位姿是当前自车坐标系中的 x、y、yaw，另含速度、加速度与路线命令；Camera 提供 sensor→lidar 外参、成像内参/畸变和图像。AgentInput 没有全局绝对姿态、原日志绝对时间或行程标识。代码可用原始文件定位所需观测，但一项“可完全通过官方AgentInput完成”的性能主张还需要消除这些变量对最终动作的影响。四帧观测内的补齐也必须与跨请求保存真正上一计划的状态版分开。

- 已冻结原始传感器窗利用每帧姿态四元数和时间，以识别相邻数据并在控制器中模拟候选。在完整NAVTEST与NavHard上得到的模型原生分按该输入协议保存。
- 独立持久记忆对照在每条真实有序行程或NavHard各自合法分支内读取自己上一次发出的命令。NAVTEST ePDMS为90.842，超过委托给定的90.7。这个原生分属于有状态协议，需要同时给出每个请求独立处理的结果。
- 正式AgentInput对照将采用官方对象、局部平面位姿和固定0.5秒间隔，禁止用log/token/timestamp或绝对姿态选择动作。Lidar→ego变换在官方相机对象之外，采用预定公开固定单位标定并审计覆盖。已有TRAIN工程样本中8辆车/160帧都精确为单位矩阵，工程结果只说明其覆盖范围。正式版重新对齐VLM菜单、重建上一条命令、K64舒适位和最终原生分。此前四帧原始窗的验证不替代该复验。
- World4Scorer 的惯性重排序已有公开方法与数值。本文记录的阈值是委托人定义的绝对目标，需另外证明新动作头对强同输入对照的增量和真实迁移。

[官方 AgentInput 说明](https://github.com/autonomousvision/navsim/blob/main/docs/agents.md) · [官方数据结构](https://github.com/autonomousvision/navsim/blob/main/navsim/common/dataclasses.py) · [公开 World4Scorer](https://arxiv.org/abs/2609.36438)
