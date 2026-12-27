# 服务器 Codex 执行单 · R32 DIAL 六组

本次在 IDayday/VLA-AD 的 `research/recogdrive-experiments` 工作。仓库内 `research/recogdrive-pareto/noisemap32-dial` 是运行目录。只做实现、运行、记录固定输出和普通 commit/push。六组已全部授权，不等待研究端判读，不从第 30/31 轮开始重做，不中断其他作业。

## 1　工作边界

- 不做数据分析、画图、置信区间、组间比较、结果解读、调参、排名、挑检查点或挑案例。不按指标暂停或切换组。训练必需的回报、优势、损失、仿真计分及下面指定的原始和与分母照常计算。
- 不生成、记录或核验哈希、摘要或校验和，不校验文件、不跑完整性或身份预检。不运行旧的 check、verify、audit、preflight、plan、report、curve、复现实验或独立校验脚本。直接读取原环境可信本地输入。旧程序中带上述副作用的入口不调用，改用本目录的读取和计算路径，保留历史代码。
- 直接开始真实训练。前 200 步是正式长训的一部分，计时照记，不另做短训或等待批准。私有旧目录只读。路径问题直接换到同一对象的既有位置，代码/API 不兼容就在本目录适配后继续。只让真正缺失依赖的任务标 blocked，记录阶段、所需变量或异常类型，其他任务继续。禁止用随机模型、替代数据或虚拟结果填空。
- 只运行首个完整种子 901931 的六组和指定评测。额外种子、第二套模型、重训 SFT、数据生成、联合调权、统计推断和人工行为判读均不在本轮服务器任务内。研究方案里有关停训、是否扩展、是否投稿的讨论交研究端处理。

## 2　直接沿用服务器现有资产

使用 R27 的 ReCogDrive、NAVSIM V1、PyTorch、地图和 PPU/GPU 环境。调用前保留该环境已有 PYTHONPATH，入口会叠加 R27 live-env.sh、R28 和 Stage 2 的实现路径。仅在已经分配给本任务的设备上启动。若存在没有空闲卡的情形，用现有调度器排队，先跑 CPU 缓存任务。

| 对象 | 直接读取 | 允许的用途 |
|---|---|---|
| D0-200 | D0_CKPT 默认指向 $P1/sota/D0-19/epoch200-step133000-full.ckpt。可改成同轮现有 weights 版或 $P1/formal/D0-19/epoch200.ckpt | 每组同一起点与冻结参考，不续接 C2、旧 RL 或打分器 |
| 训练折、见证、日志号 | $P1/design/{split,support,group}.npy | split==0 为训练折，以全局行号访问。C–F 用支持类数至少 2 的场景开关。不得将见证集合输入模型 |
| 视觉和状态 | $FEATURE_LOCAL/vision.dat 及 small.dat，原 103288 行完整缓存 | 读取 2800×1536 的 bfloat16 和历史、导航、状态。不重提 VLM 特征。若服务器已有按 token 的原特征缓存而无完整 memmap，可用 NAV8/tokens.npy 加 TRAIN_FEATURES 中同帧特征改写 feed32 的输入层 |
| 轨迹评分 | BANK_ROOT/meta/train103.json、METRIC_ROOT、NUPLAN_MAPS_ROOT 和原 V1 的 metric/map 缓存 | 每一新策略重新采样、跟踪和评分。重用场景缓存，不能借用冻结模型的回报替代新轨迹 |
| 冻结表 | $NEW/pool/{D0,neg}/scored.npz 和 $R27/p2/{D0,neg}.npz | 仅 CPU 固定输出。前者取 row[128:] 与末 16 键，后者为单列训练面板，不混入开发面板 |
| 评估面板 | dev 来自 $NEW/pool/D0/scored.npz 的 row[128:]，缺该源可读 $P1/curves/20/D0-19/private.npz 的 turn==0 且 fold==2。extra 为 $P1/attribution/e50/frozen/panel-1.npz 的 ids | 256 帧、992 帧分开计数，不并作盲测 |

还应沿用原服务器的 NAV8、QROOT、VLM、数据根和本地环境变量。OUT32 必须是本次专属、仓库外有充足空间的私有目录，绝不指向旧输出。每个训练组会保存 21 个 epoch 快照和带优化器的 rolling.pt，预留六组的容量和 CPU 进程。首次和断点续跑使用相同 OUT32。

## 3　启动顺序与命令

先切换到原分支并正常快进拉取。已有用户改动不覆盖，不强推。以下命令示例假设当前位于仓库工作树内，P1 等变量已由原作业环境设置。已有独立私有输出位置时直接给 OUT32 赋值。

~~~bash
git switch research/recogdrive-experiments
git pull --ff-only
export G="$(git rev-parse --show-toplevel)"
export P="$G/research/recogdrive-pareto"
export OUT32="${OUT32:-$(dirname "$P1")/noisemap32-dial-run01}"
export RESULTS32="$P/noisemap32-results"
cd "$P/noisemap32-dial"
umask 077
mkdir -p "$OUT32"
~~~

**单机 16 卡示例。** 六组各两卡，四卡按检查点并行评估。前台命令放到服务器的持久作业、tmux 或现有调度环境里。下述编号是分配给本任务的实际可见设备号。按已分配资源选一条命令，同一输出根和种子只启动一个 all 管理进程。

~~~bash
bash run.sh all --out "$OUT32" --seed 901931 \
  --train-slots '0,1;2,3;4,5;6,7;8,9;10,11' --eval-devices '12,13,14,15' \
  --workers 4 --eval-workers 4
~~~

| 分配卡数 | 参数示例 |
|---|---|
| 8 | --train-slots '0;1;2;3;4;5' --eval-devices '6,7' |
| 6 | --train-slots '0;1;2;3;4;5' |
| 4 | --train-slots '0;1;2;3' |
| 2 | --train-slots '0;1' |
| 1 | --train-slots '0' |

每个训练槽允许 1、2、4、8、16 张卡，优先保持各组相同卡数。卡少时默认顺序 B、F、D、A、E、C，空槽立即取队首，不等任何指标。无专用评估卡时，训练任务全部入场后，先空出的卡负责评估。每卡默认四个模拟进程，CPU 紧张可只降低 workers 和 eval-workers。若服务器不使用 CUDA_VISIBLE_DEVICES，适配 queue32.py 的设备绑定到实际后端，不得越过作业分配。多节点可在不同 OUT32 目录上用 --arms BFD 及 --arms AEC 分工，第二节点加 --no-cache，结果分别 emit 到不同子目录。不可用多进程同时写一个 queue.json。

- CPU cache 与训练同时启动，不阻塞 A–F。并行只受物理资源限制。缓存中个别面板缺失就记录该项，不因它重造 48 键或暂停训练。
- 每轮权重原子写出。每面板的 epoch00 从第一份可用起点只读一次，后续评测都复用该面板的初始首选。dev 做 1–20 轮全部单轨，5、10、15、20 轮追加 16 条独立请求。extra 做初始和末轮，同样附加 16 条。每轮评测只依赖相应 checkpoint 与共同 epoch00，评测落后不阻塞训练。
- 运行目录 $OUT32/seed901931 下，queue.json 记录执行状态，logs/ 是私有进程日志，training/ 是各组权重、滚动状态和逐步计数，evaluation/ 为各轮评估，cache/ 为冻结表计数。以进程退出、作业状态和记录的 step 管理进度。不根据分数决定动作。缓存子表 blocked 不等于已完成。
- 每 128 步、200 步和轮末保存断点。断点续跑重新使用原 all 命令，跳过已正常结束的任务，失败组从原 rolling.pt 接续。因时限中断的任务可用相同设备布局重新排队。若队列里仅某组技术失败，保留其他任务，修好失败项后在单一管理进程退出后重启同一队列。不要为恢复进度重刷已完成的输出。
- 独立入口供分布式调度和修复使用。不要同时派发已由 all 接管的任务。单独调用 train 时结束后同样要安排评估，emit 的默认进度由 all 管理。恢复时可在单任务退出后使用同一 all 队列读入训练断点。

~~~bash
bash run.sh cache --out "$OUT32/seed901931/cache"
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 bash run.sh train --arm F --seed 901931 \
  --out "$OUT32/seed901931/training/F" --workers 4
CUDA_VISIBLE_DEVICES=2 bash run.sh eval --panel dev --workers 4 --forced \
  --ckpt "$OUT32/seed901931/training/F/epoch20.ckpt" \
  --blocked-by "$OUT32/seed901931/evaluation/dev/D0/epoch00" \
  --out "$OUT32/seed901931/evaluation/dev/F/epoch20"
~~~

## 4　六组固定算法

同一顺序、相同训练行和噪声流。全局每批 64 帧，各帧八个请求，每请求两条条件独立路径。每条从独立标准噪声开始，有 5 次高斯转移，标准差下限 0.04，80/60/40/20/0。只裁剪送往模拟器的动作，记录路径保留连续采样值。V1 原始分数为 0–1。所有组保留同一冻结参考。每轮遍历原训练折 85,109 帧，轮换补足 11 帧，1,330 批 × 20 轮。每组 26,600 个新采样批，27,238,400 次反馈，六组共 163,430,400 次，评测另计。

| 组 | 实现 | 每批优化次数 |
|---|---|---:|
| A | DIAL 风格迁移。固定 D0 路由，16 条合并标准化，保留采样时条件路径 logp，PPO 比率裁剪 0.8–1.2，参考 KL 0.02。不重复调用模拟器 | 2 |
| B | R28 global。枚举八类回报均值更新路由，执行器按路由概率加权，其他 15 条提供留一基线 | 1 |
| C | B 加 single，逐条正确且通过的质量 | 1 |
| D | B 加 repeat，首选两次兑现 | 1 |
| E | B 加 set_only，任意至少两类均两次兑现，附加项不更新路由 | 1 |
| F | B 加 pair，首选两次兑现且另有至少一种行为两次兑现 | 1 |

B–F 使用共同的 AdamW、学习率从 1e-4 到 1e-5 的余弦日程，路由和执行分别裁剪梯度范数到 1，原参考正则不变。C–F 均用 0.05×场景开关×附加项。主回报不按意图正确性删除或重标。A 同一采样批的第二次更新沿用第一次的生成路径和 logp，第一遍和第二遍分别记录，训练反馈只记一次。A 优化步数为 53,200，B–F 各 26,600。报告实际用时和算力。A 不宣称原版 DIAL 复现。

## 5　计分和回传

1. 真实 K=1 使用键 320101–320106，每键独立选择一次、生成一条。禁止按真值选优。单轨和 D0 首选被禁用后的改选同键配对，请求相同直接复用。改选只做允许集合变化，标记实际执行是否仍落入被禁类。不可把它称作真实交通变化或闭环恢复。
2. 独立请求使用键 320201–320216，顺序每类两键，跨请求不共用。分别输出 W、W90、WS 的首选重复、任意双类、C_g、C_pi，按相同请求和键记录初始好解、保留、流失与新增。CPU 冻结表只按既有 16 键做固定 100 次排列与同帧换标签。各轮模拟输出不混入冻结表。
3. y 九列固定为 S、NC、DAC、progress、TTC、comfort、direction、F、回放行为类。W 为 F 通过且回放类等于请求，W90 再要求 S≥0.90，WS 为 W 乘 S。按匿名日志编号、任务、键、场景分格输出原始和与分母。不同面板不得拼接。A、B 没读训练支持集合，其附加项计数零只表示关闭。
4. 训练记录每个采样批的耗时、学习率、反馈数、优化步数、梯度范数和每次更新的计数及损失和。每次更新 64 帧、1,024 条。A 的 sweeps 有两行，不能把两个 sweep 当成新采样。压缩导出只处理已落盘的进度，不读私有权重与逐帧结果。
5. 在单独终端定期执行以下命令。首批启动、200 步、每 5 轮、末轮及所有评测完成时提交进度。遇长队列按阶段继续提交，无需等待整轮全齐。

~~~bash
cd "$P/noisemap32-dial"
mkdir -p "$RESULTS32"
bash run.sh emit --out "$OUT32" --seed 901931 --dest "$RESULTS32/data"
~~~

执行端补 `noisemap32-results/RUN.md`、`commands.sh`，只写实际设备、资源布局、执行命令、起止时间、完成/运行中/缺失计数、接口改动和阻塞原因。可修复的技术故障处理后继续。只将本轮有改动的实现和以上公开产物提交至 `research/recogdrive-experiments`。不要提交 scores.npz、rolling.pt、权重、地图、原始日志、样本与车辆标识、私有路径或任务临时目录。若推送期间分支前进，保留双方修改后正常同步，不强推。结果提交不做数据解释。最终只回报提交链接、任务状态、实际步数、反馈数和技术缺项。

