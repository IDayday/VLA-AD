# R34 服务器执行单

**立即从第一节开始。** 仓库 IDayday/VLA-AD，原分支 `research/recogdrive-experiments`，目录 `research/recogdrive-pareto/noisemap34-retention`。本轮授权 R34-1、R34-2、R34-3、训练折 D0 参照、G0 复用、G1/G2 各 20 轮以及规定的评测和结果提交。不等 R32、R33 全部结束，不等研究端看分。不影响任何正在运行的任务。

## 1　执行权限与隔离

1. 你只负责适配实现、启动、持续运行、技术故障恢复、按指定字段导出和普通提交。禁止分析数据、作图、计算置信区间、比较分数、排序、选模型或案例、撰写研究结论、调奖励或依据早期表现停训。训练算法内部的损失、乘子更新、固定见证条件、仿真、内积和指定原始计数照常算。
2. 不生成、记录或核验哈希、摘要、校验和，不做文件校验、完整性扫描、身份比对、预检或复现实验。不跑任何 test、check、verify、audit、preflight、分析、报告脚本。直接用可信私有输入启动正式作业。只按作业返回码、已落盘的调度标志、训练步数和真实读取依赖恢复。运行时发现维度或 API 错误直接修复兼容层，同一数学定义不变。
3. 从原分支拉取到新的独立运行副本，另用一个干净的发布副本，只在发布副本 push。不能在活跃 R32/R33 工作树里切换、拉取、变更环境、删除或重启作业。已有权重、仿真数据、队列、缓存和旧运行根只读。没有空闲卡就向现有调度器排队，先启动 CPU 任务。不要抢占 R32/R33 保留的评测卡、CPU 或 I/O 配额。
4. 独立目录中使用服务器现有 ReCogDrive、NAVSIM V1、原 PyTorch 和 PPU/GPU 环境。沿用 R32 队列使用的绝对环境变量。若路径在其他挂载点，改到同一数据源。处理后端设备可见性、驱动、并发、路径或仓库导入差异限本轮代码，普通提交适配。不要修改既有实验入口。
5. 现有私有索引中如有合适的交通干预对，马上按 [COUNTERFACTUAL.md](COUNTERFACTUAL.md) 转成私有清单。缺少观测和回放配对时，R34-2 记为 source_unavailable。缺哪项就记录哪项。仅路由屏蔽、替代模型、未渲染的未来编辑均不能填补。缺任何单项都不影响其它可运行任务。

## 2　已有依赖与一次性设置

运行副本和发布副本均用普通 git clone --branch research/recogdrive-experiments --single-branch 或现有的独立干净副本。使用服务器已有凭据与 remote，不记录密钥。复用当前作业的共享数据环境。下列所有命令均从运行副本的本轮目录执行。启动后用已有持久调度器维护作业，不能只停留在提交计划。

| 环境 | 值与用途 |
|---|---|
| P1、NEW、R27、NAV8、BANK_ROOT、METRIC_ROOT、NUPLAN_MAPS_ROOT、QROOT、VLM | 继承 R32 主作业。设计表为 P1/design 下 split、group、support。原始全局行号，训练 split==0 |
| FEATURE_FORMAT、TRAIN_FEATURES 或 FEATURE_LOCAL | 优先保持现有 token 特征及训练视觉缓存。只在真实反事实分支确实缺可见特征且已有图像时提取该分支。不重建全量特征、SFT、离线轨迹库或已有仿真缓存 |
| D0_CKPT | 与 R32 相同的 D0-200。缺省为 $P1/sota/D0-19/epoch200-step133000-full.ckpt。训练用此起点，推理 D0 用 R32 节点 a 的 B/epoch00.ckpt |
| RUNTIME32 或 OUT32_A 和 OUT32_B | 第一种布局为 RUNTIME32/a/seed901931 与 RUNTIME32/b/seed901931。第二种分别指向含 seed901931 的两个目录。两节点都需只读可见 |
| OUT34 | 新的共享、持久、仓库外私有绝对目录。所有节点同一路径，支持 POSIX 文件锁和原子重命名。不能在 P1、旧输出或工作树下。程序写入本轮 private 与 public 两个子目录 |
| PROFILE34 | 可选。优先复用服务器已启用且冻结的 R32 执行配置副本，支持原有并行读特征和微批。不可让运行中的 R32 动态改写它。不设则使用 R32 标准微批与原采样数学。单机训练组 1/2/4/8/16 卡，微批整除每 rank 的 64/world |
| CF34_PAIRS | 可选。指向独立评估折真实干预对的绝对 JSONL。仅这一路需要。若后续补齐，重新启动一个同根协调器载入该路径，已完成任务直接跳过 |
| PUBLISH34 | 独立发布副本的仓库根，检出同一原分支。指定单一发布进程。使用真实服务器任务系统时可直接按第六节手动小步提交 |

~~~bash
cd research/recogdrive-pareto/noisemap34-retention
umask 077
export OUT34="${OUT34:-$(dirname "$P1")/noisemap34-run01}"
export SEED34=901931
mkdir -p "$OUT34/private" "$OUT34/public"
bash run.sh queue --worker cpu-start --shards 8
~~~

CPU 启动命令与申请设备、准备反事实配对和建立发布副本同时进行。该命令无设备，完成当时可做的 CPU 作业就退出。有配对源时可用独立 CPU 进程执行。后续设备队列也会认领依赖已满足的 CPU 任务。

## 3　并发队列

根据实际批作业分配填设备号，以下布局择一。不能把示例编号当作已分配卡。支持多节点共享私有根，每个节点各占独立设备，worker 名称不同。共享根上的任务锁防止同一任务同时训练或重复写出。所有队列均固定使用 --shards 8、种子 901931 和同一份输入面板。每张卡的 CPU 回放进程数按配额调整。

~~~bash
# 例一，一台获分配 12 张独占卡的机器。两组训练各 4 卡，其余负责诊断和评估。
bash run.sh queue --worker full-a --shards 8 --train-slots '0,1,2,3;4,5,6,7' --devices '8,9,10,11' --workers 4 --follow
~~~

~~~bash
# 例二，两个节点各有 6 张新的独占卡。下列两行分别在两个节点同时启动。
bash run.sh queue --worker a --shards 8 --train-slots '0,1,2,3' --devices '4,5' --workers 4 --follow
bash run.sh queue --worker b --shards 8 --train-slots '0,1,2,3' --devices '4,5' --workers 4 --follow
~~~

~~~bash
# 例三，首批只有两张卡。先做无训练探针和参照。后续可新加获分配的训练 worker。
bash run.sh queue --worker probes --devices '0,1' --shards 8 --workers 2 --follow
# 若只有两张卡且无后续资源，用下行代替上一行。训练期间评估顺延。
bash run.sh queue --worker limited --train-slots '0;1' --shards 8 --workers 2 --follow
~~~

- 有独立评测卡时，评估、梯度诊断与 G 长训可并行。训练参照就绪前，空闲训练卡也能帮忙分片。只有训练槽时，一张卡一次只做一个单卡任务，训练需要整槽空闲。仅指定 --devices 的 worker 不会启动训练，必须另有 --train-slots。
- 调度器依据作业完成标志和输入是否已经由生产者写出派发。若 PPU 集群使用不同设备变量，按实际作业分配适配 queue34.py 子进程的可见设备。不要超出调度器给出的掩码。禁止多个节点的卡凑成一个单机 torchrun。
- --follow 用于等待上游权重和评估产物。进程必须有持久运行环境。非跟随模式做完当前可执行任务即退出。计时退出或主机重启后原参数接续。协调器若有 failed_here，查私有技术日志修复该故障，重新启动同根的新 worker 即可接管未完成项。不得依据 PDMS 或其它指标干预。
- 假如不同节点没有共享锁，改用单一协调器向集群作业系统分派以下单任务，保留每个产物一个写入者。不要同时启用两种调度方式。

## 4　自动执行的任务与固定预算

| 优先级 | 依赖 | 正式任务 |
|---|---|---|
| P0 CPU | 成对清单或缺项状态 | R34-2 见证预计算。原两轨迹在两个环境各回放一次。无数据记录状态，继续其他实验 |
| P0 单卡 | D0、E15、F15 已有权重与 D0 面板 | R34-1 两类各八个相同的新噪声键。D0 与各臂可并行，D0 未完成则先保留已生成结果，退出 75，队列随后只做 CPU 合并。R34-3 D0 和 E/F 的 5、10、15 轮同步排队 |
| P0 单卡 | D0、训练折、缓存 | 8 个独立分片，各用两个不重叠的 16 轨噪声流。筛选、估值分开。CPU 一次合并，G1/G2 共享。每 256 行存一份私有增量。训练和开发数据完全分开 |
| P1 训练 | frozen.npz 已写出 | G0 引用 R32 E 已有部分并等待剩余轮次。G1 固定保护、G2 动态保护，独立从 D0-200 启动，共用种子和场景顺序。两组同预算并行，绝不以 E15 冒充带优化器的训练断点 |
| P1 单卡 | 各自检查点独立可用 | dev 每轮 R32 原生单轨及受限改选。5/10/15/20 轮增加八类各两次、R34-1 和梯度诊断。G1/G2 在这四轮均做。R32 E/F 第 20 轮一到即补 R34-1/2/3 |
| P2 终局 | 各组末轮、对应面板 | extra 只做 D0 与 E/F/G1/G2 的规定补测。R32 自带的 E/F 原生评估不重跑。R34-2 有源时评估 D0、E/F 第 15 与 20 轮、G1/G2 第 20 轮 |

- G1/G2 均为 20 轮、全局每批 64 场景、每场景 16 个真实反馈。现有设计每轮 1,330 批、每臂 26,600 步、27,238,400 次训练反馈。沿用 R32 global 原生回报、KL、E 的 0.05 集合奖励、学习率和两个梯度裁剪组。每 128 步、200 步与轮末按 R32 机制落盘。G2 的六个乘子、更新窗累积量和优化器一并续训。第一个 200 步属于正式训练。
- 训练附加项以巡航、加速、减速为三组，每组约束物理兑现和高分物理兑现。固定与动态初值均 0.05，容差 0.05、0.08，动态步长 0.10，乘子上限 0.30。每 128 个完整全局批更新，下一批生效。无样本组不更新。只改变执行器。训练分支不得读取其他模型的当前反馈。
- 路由和轨迹生成仍使用标准输入。单轨部署键 320101–320106 不挑最高分，强制复测 320201–320216。R34-1 共用键 340101–340108。R34-2 342101–342106。R34-3 每检查点固定 256 个训练折样本，每批 8 行，分别用流 3 和流 4，合计 8,192 条回放，保留反向图做内积，不执行优化。
- 本轮不重复生成 R33 的独立键，也不重训 D0、A–F。若有一项缺输入，保持该项等待并记录具体所缺环境变量、阶段或异常类型。R32 E 未跑完时，G0 未完成部分自然等待，同步推进 G1/G2。仅运行种子 901931，严禁根据任何数值选扩展组。

## 5　独立修复入口

仅用于调度系统接管或同一作业已停止后的恢复，不能重复启动队列已占有的任务。所有命令从本轮目录运行。设备由调度器分配，CUDA_VISIBLE_DEVICES 和 GPUS 按该任务设置。

~~~bash
bash run.sh reference --shards 8 --shard 0 --workers 4
# 分片 0 至 7 各自完成后仅运行一次合并
bash run.sh merge --shards 8
bash run.sh probe --panel dev --arm D0 --epoch 0
bash run.sh probe --panel dev --arm E --epoch 15
bash run.sh join --panel dev --arm E --epoch 15 --aggregate-only
bash run.sh join --panel dev --arm E --epoch 15 --link-old
bash run.sh grad --arm F --epoch 15 --workers 4
GPUS=4 bash run.sh train --arm G1 --seed 901931 --workers 4
GPUS=4 bash run.sh train --arm G2 --seed 901931 --workers 4
~~~

每个训练组的输出为 $OUT34/private/seed901931/training/G1 或 G2。续训使用 rolling.pt。独立评估命令如下。

~~~bash
A=G1
T="$OUT34/private/seed901931"
R="${OUT32_A:-$RUNTIME32/a}/seed901931"
bash run.sh eval --panel dev --ckpt "$T/training/$A/epoch15.ckpt" \
  --out "$T/evaluation/dev/$A/epoch15" --forced --blocked-by "$R/evaluation/dev/D0/epoch00"
bash run.sh probe --panel dev --arm "$A" --epoch 15 --ckpt "$T/training/$A/epoch15.ckpt"
bash run.sh join --panel dev --arm "$A" --epoch 15 --link-old
~~~

R34-2 的独立 CPU 和 GPU 接口、允许的输入结构、无源处理在 [COUNTERFACTUAL.md](COUNTERFACTUAL.md)。如初次标缺源，后来有成对清单，仅重新提交带 CF34_PAIRS 的准备与模型任务。不得覆盖旧的另一份有效面板。

## 6　导出与提交

由单一发布进程操作独立发布副本。启动登记、每个诊断面板落盘、训练 200 步、每个整轮及第 5/10/15/20 轮完整评估、技术阻塞、最终收尾均提交增量。可用已有调度器每 10 分钟触发一次并在关键里程碑加发，避免多个发布者。普通进度可合并。发布命令只导出与提交，不分析。

~~~bash
bash publish.sh
~~~

若用现有集群发布服务，只调用 `bash run.sh export --dest "$PUBLISH34/research/recogdrive-pareto/noisemap34-results"`，仅将该结果目录与必要的本轮兼容修改提交到原分支。普通 fetch、rebase、push，有并发就保留所有其他提交。冲突涉及不属于本轮的内容时暂停发布者，保留训练运行和私有产物。绝不强推，绝不清理旧实验目录。每个新增适配只在独立副本修改并单独提交。

| 对外目录 | 可提交内容 |
|---|---|
| status | 任务标识、已完成、本站运行、等待与退出码。不同节点的 pending 可能正由对端执行 |
| reference | 分片状态、训练折行数、有效请求分母、参考成功总和、逻辑反馈量 |
| probe | 按匿名日志与固定分层的物理量、原标签、门槛、联合事件、旧键关联及直方图 |
| counterfactual | 按匿名日志、干预类型、正负例的加总，缺源只写缺项情况 |
| grad | 匿名批次、各请求原始计数、独立分箱、参数块名称与点积矩阵，不存样本、梯度向量或特征 |
| seed901931 | G0 指向 E 的说明、训练逐批原始日志、评测 counts.json 的压缩副本、作业配置与进度 |

训练日志 retention.sums 的三行依次为巡航、加速、减速。每行六列依次为活跃场景数、两次中可判的总条数、D0 物理通过概率之和、D0 高分物理通过概率之和、当前对应两项之和。四个概率列每个场景先用两次的平均值。lambda_used 为本批实际使用的 3×2 权重。禁止服务器再计算组间差、区间、梯度角度或结论。

不上传模型、特征、原始轨迹、地图、真实日志标识、私有路径、任务原始 stdout、盲审包、配对清单或任何凭据。只返回作业状态、资源分配、完成轮次、等待依赖和提交链接。不要将排队状态写成已经训练完成。

