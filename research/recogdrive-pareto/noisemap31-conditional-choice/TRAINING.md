# 第 31 轮 · 第一、三组实现规范

[总执行单](SERVER_CODEX.md) · [成对评测](PAIRS.md) · [固定默认值](protocol.json)

## D　构造一次，所有训练臂共享

在独立 OUT31 下写私有派生数组，输入直接读本地可信归档，不走旧启动器。参照 [solve26.py](../oracle26/solve26.py) 的数学、[train.py](../noisemap20-stage2/sft/code/train.py) 的数据和 [intent_model.py](../noisemap20-stage2/sft/code/intent_model.py) 的请求接口。不要直接 import base26、历史数据类或校验入口。

| 数据 | 直接读取约定 |
|---|---|
| 场景及标签 | `$P1/design/{split,group,gt,gt_label,label}.npy`。split=0 的 85,109 行训练，split=1 的 18,179 行仅评估。group 标识日志。label[j] 为跟踪后的八类运动标签。不要换成地图 intent |
| 轨迹 | `$NAV8/{offset,plan,tokens}.npy`。场景 i 的全局候选 j 在 [offset[i],offset[i+1])，plan[j] 为局部自车坐标的 8×3 原始规划，4 秒、2 Hz，航向为弧度。监督该计划，不能监督模拟跟踪后的位姿 |
| 已择优目标 | `$DATA26/oracle26/private/paths.npz`。pdms_first[i,0] 是 O1、balanced[i,0] 是 O2，取整为全局 j，不再加 offset。路径不存在时用 private/dp/{k:05d}.npz 中同名表第 0、1 列的 row 和 j。仍不可得时用下文递推在训练片段回溯 |
| 评分 | `$DATA26/pdmscut20/private/v1.npy` 的七列依次是 S、NC、DAC、EP、TTC、舒适、DDC，0–1。F=第 1、2、4、5、6 列均 ≥0.999999，列号从 0 起。V2 读 `$DATA26/oracle26/private/inputs.npz` 的 M |
| 时序 | `$DATA26/gridstart18/manifest.json` 的 segments，逐段 ids。每 24 段共用 `$DATA26/oracle26/private/edges/{k:05d}.npz` 的 bits，k=0,24,…。按片段顺序逐边读取 ceil(n_prev×n_cur/8) 字节，np.unpackbits(count=n_prev×n_cur) 后 reshape(n_prev,n_cur)。字节补齐按边处理，段首不消耗边。跨段不递推，跳过验证段仍按长度推进游标 |
| 观测 | `$FEATURE_LOCAL/vision.dat` 形状 (103288,2800,1536)，uint16 按位视作 bfloat16，`small.dat` 为 (103288,24) float32，历史 [:12]→4×3、导航 [12:16]、状态 [16:]。按需内存映射，勿复制全库。缺少 memmap 时直接使用 TRAIN_FEATURES 对应 token 的已有特征和有效长度 |

不将候选数量、候选轨迹、离线评分、类别集合、日志索引、GT 或未来状态放入自主预测输入。训练期间的扩散目标、辅助任务、教师条件和评估期间的诊断均分开处理。训练生成的派生数组限训练折，验证择优标签只给离线读数，绝不进入优化器或选模。训练和验证分开落盘。

### D1　计算强制使用某条轨迹的代价

所有分数用 0–1，先在 float64 计算。设当前候选 j 的 m 为 M[j,:4] 的乘积，w 为 M[j,4:] 与 [5,5,2,2] 的内积。第 0 帧 v2(j)=m w/14，之后 v2(i,j)=m(w+2 EC(i,j))/16。i 在公式中代表上一候选。每步效用 u=(V1[j]+v2)/2。常数 1/2 不改变 balanced 的最优路径。

```python
# 每个连续片段单独执行，索引均保持原库顺序
f[0] = u0
for t in range(1, T):
    f[t] = (f[t-1][:, None] + u[t]).max(axis=0)
b[T-1] = zeros_like(f[T-1])
for t in range(T-2, -1, -1):
    b[t] = (u[t+1] + b[t+1][None, :]).max(axis=1)
opt = f[T-1].max()
for t in range(T):
    gap[t] = maximum(0, opt - f[t] - b[t])
```

gap(j) 是强制该帧使用 j、其余帧允许重新优化后的整段机会损失，未除以片段长度。不要把各帧 gap 加起来当作某条新序列的实际损失。按片段流式写出 float32 gap。若需回溯 O2，在前向步保存 argmax 并从末项最大值回溯。O1 在每帧先限 V1 精确最高分的候选，再单用 v2 做上述递推，并列均按原库第一项。不要对近似同分自行设容差。若边表不可读，O1、O2、I1 仍可用现成路径。依赖 gap 的单元标 blocked，不换为逐帧分数。

### D2　把同一个监督日程给 M1 和 I2

对每帧 j*=O2，构造备选集合 J={j≠j*，F[j]=1，m[j]≥0.999999，gap[j]≤0.05}。删去与主轨迹几何上重复的候选。重复定义为 8 点平面 ADE <0.5 米且末点平面距离 <1 米。对 J 先按 (gap,j) 升序，按同一标准去已接纳轨迹的重复。保留最多 16 条。**不按八类抽样或筛选**，避免把类别先验额外给某一组。高分主监督 O2 仍按原索引，不因 F 被重写，另输出主目标未过 F 的计数。

- J 非空时以 0.75 概率采 j*，其余 0.25 分给备选，备选权重正比 exp(−gap/0.02)。为空时只采 j*。每帧每轮仍仅用一条扩散目标，不对不同轨迹求坐标均值。采样概率与阈值为预设值，全程固定。
- 质量辅助任务每次固定 4 槽。依次为 j*、从 J 取一条（沿用本轮备选抽样）、从剩余 F 通过者均匀取一条、从剩余 F 未通过者均匀取一条。缺项填零并用 mask 排除。辅助槽中的差解不进入扩散正例。质量槽只给训练辅助头，输入轨迹均为 plan，不给 j、gap 或排名作为特征。
- 按训练 row 升序，逐轮使用 NumPy default_rng(SeedSequence([31001,seed,epoch0]))，一次生成 [Ntrain,4] 均匀数，顺序对应是否采备选、备选逆 CDF、过检补位、未过检补位。M1/I2 共用该计划，保留中心索引和小型候选表即可，避免复制轨迹。每个 epoch0 从 0 开始。若用分布式补齐，同一行在同轮重复时仍取相同监督。

## G1　训练主矩阵

每个目标处原生扩散损失记 Ldiff，八类目标交叉熵记 Lroute。动作头和原 VLM 缓存接口保持一致。显式意图分支用原 [intent_model](../noisemap20-stage2/sft/code/intent_model.py) 的 timestep embedding 注入、原生 1560→192→8 分类头。原始输入顺序为有效 token 均值、历史、状态、导航。八类 0–7，8 仅作 padding。首选永远按观测 logits 最大项，平局取小编号。

| 组 | 扩散训练目标 | 训练时 DiT 条件 | 首选监督 | 质量辅助 |
|---|---|---|---|---|
| A、B、C、D0 | 直接复评旧 200 轮权重 | 保持旧接口 | 不更新 | 无 |
| O1 | pdms_first | 无 | 无 | 无 |
| O2 | balanced | 无 | 无 | 无 |
| I1 | 与 O2 同一条 | label[j*] | label[j*] | 无 |
| M1 | D2 日程 | 无 | 无 | 有 |
| I2 | 与 M1 完全相同 | **label[j_sample]** | **label[j*]** | 与 M1 一致 |

I2 的两个标签必须分开。执行器学习当前抽中的轨迹，默认头始终学习本帧联合择优示范的执行类。若两者相同，仍按原流程运行。不得用本轮备选替换默认标签。G1 验证统一使用**实际自主生成**，GT 条件的扩散损失不能代替自主成绩。

### 训练期质量辅助

每槽将干净候选的 (x/50,y/50,sin yaw,cos yaw) 展平为 32 维，和 `_prepare_dit_context` 返回的可训练场景投影 `context_mean` 以及历史 12、状态 8、导航 4 维拼接。共用同一个逐槽 MLP，场景投影先 LayerNorm，再拼接，Linear→192→SiLU→Linear→1→sigmoid，输出机会损失预测。训练目标 min(gap/0.10,1)。Lgap 为逐帧有效槽平均平方误差、再按帧平均。无槽序编码，不读取带噪标签或请求 embedding。必须让 Lgap 梯度进入共享 feature_encoder，不能仅对原始 detach 特征训练一个将被丢弃的小头。辅助头放在 action_head 内并显式加入优化器与 DDP。可在标准训练 forward 内把投影张量接给辅助分支，避免重复运行 DiT。

总损失 L=Ldiff + 0.01 Lroute + 0.10 Lgap，缺项置零。质量辅助只参与 M1、I2 的训练，部署不保留候选输入与质量打分。M1 与 I2 的差异是显式请求条件及其首选头，不能把参数差异解释为纯粹的类别因果效应。

### 匹配启动和预算

- 复评先读 `$P1/sota/{A,B,C,D0}-19/epoch200-step133000-full.ckpt`，可直接使用原 `-weights.ckpt` 或 `$P1/formal/{arm}-19/epoch200.ckpt` 的对应权重。CPU 载入 state_dict 去 agent. 前缀，按原 arm 构造。已有旧模型只做冻结参照，不为缺少其中一项重训。
- 新五臂共用 Stage2 初始动作头。优先复用已有同起点初始参数，否则以原配置 seed=19 创建一次 create('A','stage2')，私有保存相同公共参数供五臂装载。显式臂按 create('D0','stage2') 的 attach 构造并复制公共参数，新增 embedding 按原 scale 0.2（原 0.04×5），第 8 行保持零，I1/I2 共享新层初态，M1/I2 共享辅助头初态。不同臂建完模型后在相同位置重设训练随机流，采样、数据顺序与扩散噪声流独立。不可把已经学过 200 轮 GT 的 A 与已经学过 200 轮多解的 D0 作为主矩阵的不同起点。
- 固定 200 轮、原训练行、全局 batch 128、原 8 卡每卡 16、DDP、16-mixed、TF32 关闭。8 卡时按原 DistributedSampler(seed=19,shuffle=True,drop_last=False)、set_epoch(e) 实施，每轮 665 步，共 133,000 步。其他卡数按同一全局行日程分片并梯度累积，保留最后一个不足批及其真实分母，记录变化。AdamW lr=1e-4，betas=(0.9,0.95)，wd=1e-4，梯度裁剪 1，原 WarmupCosLR 预热 3 轮、200 轮、最小 1e-6。VLM 不更新。存可续训的最近状态与第 50、100、200 轮私有权重，主读数一律第 200 轮。中途只记录训练步数、损失和耗时，不挑最高轮。优先跑 O2，其他几组可并行。
- 这五项共 665,000 次新的主优化更新。可复用同一轮、同一臂已经完成的本轮断点，不要求在卡数不足时同时跑。若第 30 轮已回传，本轮不从其结果挑训练设置，不重复运行 30。

## G3　固定教师蒸馏到无意图学生

**依赖**为 O2-200 和相应教师的末轮。只复制 O2 权重，重建优化器。S0 不依赖其他教师。SM 依赖 M1，SI 依赖 I2。不得按结果改教师，也不得用旧 D0 轨迹冒充 I2。

| 学生 | 起点与训练标签 | 额外损失 |
|---|---|---|
| S0 | O2-200，继续学同一 O2 目标 | 无，等步续训 |
| SM | 同上 | 向冻结的 M1-200 学去噪预测 |
| SI | 同上 | 向冻结的 I2-200 学去噪预测，教师自主首选 |

1. 所有学生均是无请求 A 接口，同训练行、顺序、扩散随机流，重新训练 20 轮，13,300 步，AdamW lr=1e−5，1 轮预热，余弦到 1e−6，其他沿用 G1。固定末轮，不从 200 轮结束的 scheduler 续跑。3 臂共 39,900 步。S0 控制更多更新次数，SM 控制一般教师蒸馏。
2. 参考 [原去噪实现](../../../navsim/agents/recogdrive/recogdrive_diffusion_planner.py) 的 _compute_policy_kd_loss、_prepare_dit_context、_denoise_model_output。对同一 O2 目标、同一时刻 t、同一个带噪动作 xt，学生仍预测标准噪声。教师用 eval/no_grad，去掉其质量辅助头，关掉 target tokens，action_input 仅保留原生观测相关字段。I2 教师先由观测选 z，再用 request(z) 包住教师去噪前向，离开上下文后学生完全无请求。M1 教师直接去噪。原 reference_a0_policy 不自带 I2 接口，不能原封调用。师生使用相同动作归一化和时间表。
3. SM/SI 损失为 Ldiff + 0.5 mean((eps_student−stopgrad(eps_teacher))²)，S0 仅 Ldiff。无需采满五步教师轨迹、模拟器评分或在线候选筛选。一次教师前向只适用于该 xt 与 t。可按 epoch 和 batch 流式运行，显存不足时将无梯度教师分微批。禁止把历史 D0 不同生成器的输出、未来标签请求或评估场景用于蒸馏。
4. 学生部署删除教师、辅助头和一切意图输入。三臂均参加与 G1 相同的普通评测与整套成对评测。学生自己的输出要单独回放，不能复制教师分数。
