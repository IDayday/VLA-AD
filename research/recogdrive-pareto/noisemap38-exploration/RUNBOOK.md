# R38 执行顺序和结果接口

[服务器指令](SERVER_CODEX.md)负责启动，本文固定任务、产物和字段。服务器不需要解释或加工任何实验结果。所有运行根在 Git 仓库外。

## 并发与依赖

2026-12-29 用户调度更新：先完成种子 901931 的全部在线实验，再启动种子 902381。第二种子的五条曲线首轮均依赖首种子的 200 个在线完成事件，包括两个公共起点评估、18 组各五轮训练与开发评估，以及18项末轮 extra。首种子内部仍并行，既定组别、五轮预算、随机流和指标不变。旧队列进程在下一次调用训练入口时也会受种子准入门控约束，无需中断正在进行的首种子训练。

|任务|数目|依赖|私有复用|匿名产物在 OUT38/public 下|
|---|---:|---|---|---|
|A fast|12|无新任务依赖|R36、R37 实际缓存|cache/fast.MODEL.PART.SHARD.json.gz|
|A comfort|12|无新任务依赖|原父轨与 I、H 计划|cache/comfort.MODEL.PART.SHARD.json.gz|
|B sample|12|每模型首次使用时按锁拟合 cal|原父轨链、A 的舒适缓存若可用|fit/MODEL.json.gz 共三份，另有 sample 完成事件|
|B export|12|同片 sample 完成|原 8 条和预留 4 条，新候选逐轨结果|frozen/MODEL.PART.SHARD.json.gz|
|C 起点|2|无新任务依赖|dev 用 A10 旧分，extra 用 A10 权重生成一次|online/s901931/A10/{dev,extra}00.json.gz|
|C 训练|115|同组同种子的上一轮，首轮无依赖|A10 及 D0，后续 rolling.pt|online/sSEED/ARM/trainNN.json.gz|
|C 开发|115|对应训练结束和公共 dev00|固定快照，不占用训练锁|online/sSEED/ARM/devNN.json.gz|
|C 追加面板|23|同组第 5 轮和公共 extra00|固定快照|online/sSEED/ARM/extra05.json.gz|

MODEL 为 A10、A20、D0。PART 为 cal、rep。SHARD 为 0、1。NN 是 01 至 05。每个任务正常返回才产生一条 jobs/NAME.json。另有三份拟合信息，不单设队列任务。首轮所有训练都可以直接开始，冻结实验不控制线上训练的启动、配额和停止。

- **资源足够**。CPU 2–4 个进程跑 A。可保留 1–3 张卡直接跑 frozen，余卡跑 online，冻结完成后用同一批卡改为 device 补位。也可所有设备统一跑 device。每个进程一张卡。允许在一组训练下一轮的同时评估该组上一轮。
- **资源有限**。CPU 仍和设备并行。单卡用 device 从头运行全部。默认调度先分派两个冻结分片及共用起点，再给核心 C9、C7、C3、C5、C0、C16、C17 第一轮安排位置，穿插其余冻结任务。随后核心优先完成五轮，扩展组按 C13、C14、C15、C12、C6、C2、C4、C10、C1、C11、C8 顺序获得空位，第二种子优先级最后。遇到已被领取或有依赖的任务直接跳过，空闲卡可提前执行所有就绪任务。队列没有按成绩放行的步骤。
- **资源账**。单曲线 6,650 个采样批，每批 1,024 个训练候选，共 6,809,600 个反馈。核心 7 条共 47,667,200，扩展 11 条共 74,905,600，复跑 5 条共 34,048,000。C0 和 C8 各有 13,300 次参数更新，其余每曲线各 6,650 次。上述以原 Plan 的 1,330 批/轮为准。A comfort 复评每次触发的三条旧计划。B 每条触发至少 11 条新候选，几何类最多另 10 条，舒适类最多另 9 条。实际费用按任务的固定计数导出。所有量是实验预算，不能当成已运行的证据。
- **恢复粒度**。A fast 重启一个分片，A comfort 和 B sample 逐场景复用。B export 单独重做汇总。C 每逢原 Plan 绝对步号为 128 的倍数、轮末或收到 YIELD 保存状态。评估中断重启该次评估。归档完成事件由调度器维护，脚本使用原子替换。禁止边运行边变更已有实验语义、覆盖已有结果或混用两个私有运行根。

## A、B 口径

所有 by_log 指标为匿名加和量。每个文件内按 group 聚合，折内同一 group 的两个分片先加和。不同折的整数不跨折匹配。不同标签层有交叉，不能相加。包中自带 arms、pairs、policies 或 axes 的轴顺序。缺失分层与分母为零区分处理，禁止把没有方向者当成已尝试。

- A fast 中 rank/初分/主因/live 的 attempt 区分可用方法，joint_n 是共同父轨数，left_only、right_only、both、either 统计严格修复，权重表第一维是 GAP、标准化、封顶、低分加权。A comfort 的 severity 为阈值利用率，time_hist 按 [0,1)、[1,2)、[2,3)、[3,4)、4 秒分箱。两项 simultaneous 由 coexist 表达。score_shift、bit_shift、bit_disagree 保留接口差异。
- B rank/层/parent 记录触发数和梯度可用数。arms 中 attempt 为实际尝试，delta 是有符号净增，gain、loss 分别为提升和损失的绝对量，strict 要求主因改善、五项不退且全过、提高至少 10 分并到 90。五项为 NC、DAC、TTC、舒适、方向。另有 good 表示子轨五项过且到 90 分。local_strict 追加全程 0.5 m 最大跟踪位移限制。child_match 按实际请求，original_match 按父请求，用于 X。轨迹语义按原分类器定义。
- 代理变化用 proxy_n 作分母，仅对实际计算代理的舒适局部组读取。几何投影用 geo_n。target_delta 是舒适原轴利用率变化，peak_change 是六项最大利用率变化。err10 和 near10 是跟踪投影离 10 cm 的绝对误差及 5–15 cm 命中。预设错时组缺失时使用 pairs 的共同分母。
- B pairs 用 both_n，union、union_II、union_HH 是同一父轨集合上的严格修复并集。best_gain 允许保留父轨，pair_sq_half 记录半平方差。log 层是独立样本的最高层级。isolated、mixed、persistent 用同请求另四条轨迹事后划分，绝不用于在线分配。
- B timing 的 I 和 H 是含上下文计算的配对采样时间，H_reuse 省去了已求出的第 4 步分布，只作下界。首批含初始化，分项时钟包含同步和拷贝。sim 是同场景所有新候选的整体仿真时间。不能按每臂都付了一次整批成本计数。cal 拟合只用原 R37 P 结果，不新增轨迹。

## 30 种配额重放

每种都保留同一批 12 个根。按两个请求分别从 3 个候选根中选至多 2 个，未触发位置使用对应请求的预留独立样本。没有任何分配方式能看到子轨得分。分配时不读预留轨迹得分，统计时才读。无方向时回退 H，双次设计第二位回退 H2，避免重复同一个子轨。缺失方向同时报告 fallback。

|集合|标签|目的|
|---|---|---|
|基础|fresh、I、H、K3、K4、K5、OU35、OU70、X|原始独立填充、缩短重采范围、跨请求|
|分配|coreI、coreH、adaptive、reverse、repeatX、split、worstH、uncoveredH|只对安全和舒适触发的全 I、全 H、按主因分配和反向分配，另试同请求三根有至少两次失败才跨请求、交错分配、优先最低分、已有合格解就回收|
|方向|direct、target、tilt、comfortD、half、halfRandom|前 3 个面向所有触发，目标剂量只在几何可用时使用。后 3 个对安全使用 I、舒适使用对应方向，其他独立补位|
|双次|duo_II、duo_HH、duo_IH、duo_HA、duo_HR、duo_HD、duo_HX|每个请求仅挑一个触发根，分别用 I+I2、H+H2、I+H2、H+HA、H+Reflect、H+D、H2+X|

budget 的 has90/no90 由先行 12 条决定，后续增加高分覆盖看 newly90，升级已有解看 increment，同时读 distinct_strict、new_labels、new_unsafe、mean16 和 best16。这里的最高分是假设能读仿真器结果的候选上界。

## C 字段

- trainNN 的 retries 顺序为主因、I/H、columns。guide 是方向资格、有效、偏好侧、校正系数一阶二阶量和梯度模长之和。paid_steps 为带补齐的模型采样转移条数，vjp_slots 表示方向探针处理的位置数，按位置另需 3 次转移计算及噪声反传。wall、root_seconds、tail_seconds、wait_seconds、update_seconds 记录训练区段。probe 是稀疏梯度探针，sum_grad 为每次更新的全参数裁剪前范数之和。C0 头 12 个位置不构成其余组的同一覆盖集合。
- devNN、extraNN 的 counts 按原日志匿名整数聚合，live 留 6 维共同随机键，带 old、kept、lost、added 及变化字段。low、mid、high 按 A10 另一半键的平均分分层。末轮 dev 的 audit 另保留 8×2 的命中和旧解重合。原生 F 是既有 label.execute 通过位，W 为 F 且执行等于请求，W90 再加 PDMS 至少 90。F 与冻结组自定义的五项 good 分开读。
- 这些字段由实验程序直接输出。禁止服务器另算比率、绘图、排序、显著性检验或生成结论。
