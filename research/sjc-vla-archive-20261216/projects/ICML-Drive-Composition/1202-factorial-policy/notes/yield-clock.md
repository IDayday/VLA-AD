# 在冻结的时间律中保留驾驶指令所表达的减速

这项补充在检查原 NAVTEST 中的碰撞变化后提出。冻结规则时只读了校准集 TUNE 的模型文本和输入来源。TUNE 和 NAVHARD 的评分用于独立检验这一规则。已暴露的 NAVTEST 用于探索性复核。全部对照使用公开 Qwen IL 与 RL，主种子 20261122，保留两种原生轨迹。

从 TUNE 按固定哈希选 256 条 RL 规划文本。56 条以 “slow down” 开头，36 条以 “decelerate” 开头，16 条以 “stop” 开头，2 条以 “yield” 开头。样本中没有以 “wait” 或 “brake” 开头的文本，规则仍保留这两个明确命令。只匹配去掉首部 Markdown 符号后的第一个动作词组，忽略大小写。词在第二分句或物体名称中的出现不触发规则。完整逐条文本保存在 [只读 TUNE 审计](../logs/yield-language-tune-sample.log)。本规则未使用评分、碰撞或人工标签拟合。

- “Yield to the pedestrian crossing the road ahead.” 明确要求让行。
- “Stop for the stop sign and turn right at the intersection.” 要求在特定地点停车，单凭这一句无法判断何时制动。
- “Decelerate and change lane right to exit the left-turn lane at the green traffic light.” 含多个动作，词法开关仅检出开头的减速。
- “Slow down to safely traverse the speed bump ahead.” 明确要求降低速度，语义与碰撞场景无必然关系。
- “Accelerate to target speed after clearing the stop sign.” 的首个动作是加速。“stop” 在路标名称中，开关关闭。
- “Turn left at the junction following the lane markings while adapting speed for the yield sign.” 的首个动作是转向，开关关闭。后续速度或让行含义可能仍重要。

以原 RL 路径本身的 2 Hz 累积行程 $r_j$ 为坐标，用冻结的三次 Bézier 公式求锚定时钟 $q_j$。逐节点令 $s_j=\min(q_j,r_j)$，随后在原路径的弧长上评价 $G_B(s_j)$。两个输入序列非降且端点相同，因此 $s$ 非降且保留 4 秒端点。对于每个约束 $s_j\le r_j$，$\min(q_j,r_j)$ 分别最小化对应平方误差。该逐坐标最优值同时满足单调与端点约束，因此也最小化整个可行集合上的平方误差和。该上界仅施加于原定采样节点的行程，跟踪误差、动态交通体和连续时刻仍由评测衡量。

对照包括原 IL、原 RL、未限幅锚定、全场景限幅、文本开关、运动学开关和等覆盖打乱。运动学开关比较原 RL 四秒平均行程速度和当前实测车身速度。打乱对每个官方划分在固定速度分箱内按 token 哈希重排，严格保留文本命中数。箱切点为 1、2、4、6、8、12 米/秒。保留每例命中字符串、实测速、三个累积行程和每节点减少量。NAVHARD 使用官方 225 组的两阶段加权分数，命中文本的逐帧诊断另报。
