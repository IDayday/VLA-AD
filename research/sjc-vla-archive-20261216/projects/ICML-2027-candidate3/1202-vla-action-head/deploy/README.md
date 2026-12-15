# 运行单次四帧规划

从任务包目录加载官方 v2.2 环境，动作头使用冻结的 ReCogDrive-2B 视觉语言模型和三组独立训练的空间评分权重。模型清单在本目录的 spatial-policy.json，权重和输入库路径保留为共享工作区的真实位置。

```python
from standard_driving_agent import FourFrameDrivingAgent

agent = FourFrameDrivingAgent()
agent.initialize()
trajectory = agent.compute_trajectory(agent_input)
```

将本任务包的 src 加入 PYTHONPATH。agent_input 为官方 AgentInput，get_sensor_config() 指定所需相机槽。模型在收到当前前视缺失时报告输入错误，前一图缺失时沿用当前视觉基分。模型输出四秒、每 0.1 秒一个自车相对位姿，可送进原生评分入口。

## 复核获得两个主指标的在线策略

连续调用 [StreamingDrivingAgent](../src/streaming_driving_agent.py) 即可直接运行开发集选择的 β=0.04。每个独立场景或仿真分支使用一份状态。跨越观测缺口或切换场景时调用 `reset()`。模型读取本次请求的当前前视图、四个本地 ego 状态以及上次返回的动作，输出四秒 40 点轨迹。调用方负责按半秒控制时钟交付请求。

~~~python
from streaming_driving_agent import StreamingDrivingAgent

agent = StreamingDrivingAgent()
agent.initialize()
for branch in branches:
    agent.reset()
    for agent_input in branch:
        trajectory = agent.compute_trajectory(agent_input)
~~~

DSW 密集选轨一致性、多卡真实顺序调用和原生复评分记录在[流式运行目录](../evidence/resume-1204/stream-agent/)。

成绩对应同一个空间三成员集成和 β=.04。实际单请求入口是 [StreamingDrivingAgent](../src/streaming_driving_agent.py)，每次调用都运行当前帧的真实 VLM，保存本分支上一次**自己实际选中**的动作。调用方在新录制、新分支或非连续时钟开始时执行 reset()。原有[分批回放入口](../src/metric_first_history.py)用于复查固定输入下的统计。评分器单独在提交的完整轨迹上计算所有指标。正式输出分别在 [NAVTEST](../runs/metric-first-history-v1/TEST/online-metric-first.npz) 与 [NavHard](../runs/metric-first-history-v1/NAVHARD/online-metric-first.npz)，包含 token、动作 ID、原始40个位姿。开分与声明输入哈希见 [NAVTEST 结果](../results/metric-first-history-v1/TEST/summary.json) 和 [NavHard 结果](../results/metric-first-history-v1/NAVHARD/summary.json)。以上独立四帧类的默认 β=.005 与这个有状态配置各有相应完整结果。实际连续发令并跟踪上次命令的单请求执行例见 [流式计时入口](../src/actual_stream_latency.py)。

## 单次官方请求上的扰动训练模型

[PerturbationFourFrameAgent](../src/augmented_driving_agent.py) 载入原三成员空间头和通过训练侧扰动观测拟合的三个残差读出。原训练帧、25,606 个训练父时刻、残差权重哈希与注册强度见[训练与正式分审计](../evidence/resume-1204/augmented-history-audit.json)。该类只用当前请求，不保留上一份请求的输出。NAVSIM 第四类路线指令使用 UNKNOWN，四维输入向量原样传给动作头。已有的全量纠正文本评分包括 [5,912 条 NavHard 请求](../evidence/resume-1204/augmented-unknown/opened-NAVHARD.json)。

~~~python
from augmented_driving_agent import PerturbationFourFrameAgent

agent = PerturbationFourFrameAgent()
agent.initialize()
trajectory = agent.compute_trajectory(agent_input)
~~~

[检查当前请求的可认证动作](../src/request_certificate_api.py)适用于上节的原空间在线策略。给定原空间 agent 和当前官方请求，返回视觉首选及各注册强度下的验证结果。肯定结果覆盖整个 8,192 条动作词表和重置动作；否定结果返回一个旧动作 ID 和它引出的不同选轨。[完整 NAVTEST 数据](../evidence/resume-1204/request-certificate/test-full.json)


## 连续发令和状态丢失

以下例子中的每个服务实例对应一条独立时间流。输入须是当前请求的官方 AgentInput，前视相机由 agent 自身的传感器配置指定。真实单次调用在 β=.04 时的[完整 NAVTEST 原生评分](../evidence/resume-1204/stream-agent/TEST/opened.json)和[完整 NavHard 原生评分](../evidence/resume-1204/stream-agent/NAVHARD/opened.json)分别为 90.99947 和 45.80113 点。

~~~python
from streaming_driving_agent import StreamingDrivingAgent

planner = StreamingDrivingAgent(beta=0.04)
planner.initialize()
planner.reset()
for request in one_continuous_branch:
    trajectory = planner.compute_trajectory(request)
~~~

[RecoveringDrivingAgent](../src/recovering_driving_agent.py) 在服务能够检测到上一次发令丢失时支持两种回退。创建时选 recovery 为 base 或 reconstruct。两种配置均在真正的分支开始时调用 reset()，已启动分支内的状态丢失使用 discard_memory()。这能使两份相邻发令在原生评分器侧保持连续。对实现的[逐请求 DSW 验证](../evidence/resume-1204/interrupted-memory/api-dsw/PASS.json)、[按时限实际发令的小试](../evidence/resume-1204/recovery-issued-deadline/PASS.json)及[不同合法起点的真实轨迹](../evidence/resume-1204/reachable-starts/real-requests/PASS.json)均附逐步证据。

~~~python
from recovering_driving_agent import RecoveringDrivingAgent

planner = RecoveringDrivingAgent(beta=0.01, recovery="reconstruct")
planner.initialize()
planner.reset()
first = planner.compute_trajectory(first_request)
planner.discard_memory()
second = planner.compute_trajectory(next_request)
~~~

交付前逐文件重算了冻结 VLM、三个空间头、三个扰动读出与三个软历史读出的 SHA-256，均与封存值一致。[十个权重文件的核对回执](../evidence/resume-1204/final-model-checkpoints.json)
