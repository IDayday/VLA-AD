# 结果字段及范围

所有公开结果只含匿名日志编号分层的事件计数、原始和及固定技术字段。真实轨迹、地图、键对照表、场景号、模型、逐帧输出和私有路径均不发布。

## 公共数据结构

`noisemap33-results/data/{kind}-{panel}-{arm}-{epoch}.json.gz` 含 schema、seed、job、data。每个聚合列表元素为 `log, stratum, n, sums`。n 为该行覆盖场景数，sums 只消去场景轴。标量对应场景事件，长度 6 的单轨数组按 LIVE 键排序，8 维向量按请求 0–7，8×2 按请求及该请求的两个键排序。强制面板的 D0 原始分数和门槛来自 a 节点。F 同时可能表示算法臂或 R32 通过门槛，按所属字段区分。

分层 all、multi、single、witnessed_primary_and_backup 互有包含，不跨层累加。不存在的分层跳过空日志。X 还包括路由分歧、路由分歧且多见证、路由相同、路由分歧且屏蔽前有备选。dev 与 extra 各自有独立文件。匿名 log 由 R32 原有完整设计的分组编号得到，仅用于研究端配对。

| kind | 内容 | 计数口径 |
|---|---|---|
| sample | 100 帧样本离线支持数 | 只固定样本，未做轨迹语义复测 |
| swaps | 每个目标生成器两种路由、每种路由两种请求阶段 | joint 是强制库计数，live 含缓存命中的独立键和 observed；source 标明原生、改选与待补项 |
| live | 补齐两种路由和两种请求阶段后的六键 | 取代 swaps 中的局部 live，不累加。supplementary_calls 对场景、请求、键去重，表示补测任务的逻辑调用量 |
| loss | slot 为原 8×2 同键计数，scene 为逐场景集合转移 | actual_j、lost_to_j、lost_high_pass_to_j 标明回放落到的原类别，详见 LOSS.md |
| fresh | 旧 W90 请求的额外两键 | fresh_W90_lost_* 按丢失槽计，eligible、old_repeat、any_loss、blank 各自带 n 和按请求去重的 D0/current 计数，success 为两键各自命中，any、both 分别是至少一次与两次成功 |
| semantic | 100 帧 × 8 请求 × 2 原键 | 旧 W90 和当前 W90 来自 R32 原缓存，独立指标来自同设置重放后的完整轨迹。slot 保留类和键，scene 报告不同请求均成功的上下界 |
| packet | 本地制成的匿名盲审样本对数量 | 不含标注结果，未邀请标注人员，不能把此项当成人工复核完成 |

## 语义交叉事件

`all / lost / kept / added / lost_high_pass / lost_high_fail / lost_score` 表示全体、原 W90 丢失、保留、新增、丢失且高分过门槛但错类、丢失且高分未过门槛、丢失且低分。后面加 `_near / _far` 为原规则边界分层。每层有 n、known、success、unknown、both_known、old_confirmed_known、semantic_kept、semantic_lost、old_unconfirmed、old_unknown。场景级 any、pass、high 依次要求独立命中、再通过门槛、再达到 90 分，no_stop 去掉停车慢行。下界仅计确定命中，上界还包括其余要求成立但独立语义不可判的情况。

## 私有盲审材料

dev 的多见证日志内固定随机排列（330317），在打乱的日志间轮取直到 100 帧。每帧固定从见证类中无放回取两类，每类抽取两个原键中的一个（330318）。依据 330319、330320 打乱左右位置和样本顺序。两名复核者分别记录速度属性、侧向行为、能否区分及不确定原因。每轮含 D0 和 A–F 共 700 对，其中 D0 原始样本跨轮复用，不能当作新增样本。匿名材料位于 `$OUT33/private/review/epochXX`，xy_speed 是两条跟踪轨迹在初始车体轴下的 x、y、速度，第一列向前，第二列向左，单位米、米每秒。lane_outlines 以空值隔开车道与连接线边界。映射表在不同目录，不能交给复核者。只有研究端可根据本地规范组织独立双人标注。服务器 Codex 不标注、不解释、不上传私有材料。


完整范围每个种子有 41 个 cache 任务（1 个 sample、10 个 swaps、30 个 loss），60 个 device 任务（10 个 live、25 个 fresh、25 个 semantic）和 4 个 packet 任务。按已完成任务逐个导出，不把等待任务算作完成。逻辑调用量与故障重试开销不混算。
