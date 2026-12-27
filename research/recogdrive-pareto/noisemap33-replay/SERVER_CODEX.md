# R33 服务器 Codex 执行单

仓库 IDayday/VLA-AD，原分支 `research/recogdrive-experiments`。本轮只实现接口适配、运行固定计算、提交原始计数与运行状态。三个任务均无需训练，不需要结果审核才能继续。

## 0　边界

- 不启动任何 SFT、RL、重训、调参、路由拟合或新数据构建。不作数据分析、差异计算、均值排名、画图、显著性检验、研究判定、挑案例、人工标注或基于分数的调度。只执行本目录既定的生成、仿真、逐项判定、原始和、事件计数和分母导出。
- 不生成、读取或比对校验和，不核验哈希，不校验文件，不做完整性、身份、清单或历史输入预检。不要执行 test_*.py 或旧的验证、分析、对照脚本。直接按原 R32 任务完成状态读取私有输入。遇到真实运行异常只修本目录的接口，不做历史验证。
- **禁止在 R32 工作树内拉取、切分支、暂存或提交。** 不改 R32 的代码、环境文件、配置、队列、发布器、进程、锁、设备、预取、核数或优先级。不得调用 R32 的 node32、queue32、all、训练、暂停、释放、恢复或发布脚本。R32 的 a/b 两节点各 0–11 训练、12–15 独立评测，训练组结束后其设备也可能被转给评测。所有这些设备在调度器正式解除原占用前都留给 R32。
- 在独立的 CPU 配额或控制节点做缓存任务。补算仅提交到另行分配、能读到旧输入的专用推理资源。没有这种资源就先提交缓存结果，同时挂排队任务，资源正式释放后继续。不要依据瞬时低利用率借卡，也不占用 R32 的预留核、进程池、队列槽与缓存写目录。不得通过停止其他任务获得卡。不要将 GPU 作业以空转方式占卡等待下一轮。
- 只向原分支普通推送本目录必要接口适配及 `noisemap33-results` 下的聚合与技术记录。严禁上传逐帧轨迹、场景/日志原名、地图、模型、私有目录、原始异常日志、卡环境、凭据、盲审数据和映射表。内部实现只读取队列状态、直接消费缓存、根据新任务完成标记续跑。

## 1　一次性准备独立工作区

沿用原服务器现有 Git 登录，不在命令行打印私密地址或令牌。先在原工程外新建私有 R33 工作目录。以下变量须由 Codex 从既有 R32 作业环境自行取得，路径约定依实际位置适配。禁止把路径写进提交。已存在独立工作区时复用，不重复克隆。

~~~bash
set -eo pipefail
umask 077
export BRANCH=research/recogdrive-experiments
export WORK33="${WORK33:-$HOME/r33-isolated}"
mkdir -p "$WORK33"
export OUT33="${OUT33:-$WORK33/private-run}"
export REPO33="$WORK33/repo"
mkdir -p "$OUT33"
git clone --filter=blob:none --sparse --single-branch --branch "$BRANCH" \
    "${R33_URL:-https://github.com/IDayday/VLA-AD.git}" "$REPO33"
cd "$REPO33"
git sparse-checkout set research/recogdrive-pareto/noisemap33-replay research/recogdrive-pareto/noisemap33-results
export R33_DIR="$REPO33/research/recogdrive-pareto/noisemap33-replay"
cd "$R33_DIR"
~~~

稀疏仓库只承载 R33 代码和提交。设置以下环境变量。跨节点时使用同一个共享私有 OUT33 和同一份已完成的 R32 只读输入。共享目录需支持跨进程文件锁和同目录原子重命名。

| 变量 | 直接沿用的位置 |
|---|---|
| RUNTIME32 | R32 发布器 `--runtime` 参数。其下为 `a/seed901931` 和 `b/seed901931`。如果两节点输出根分别挂载，改用 OUT32_A、OUT32_B，均指到 seed901931 上一层 |
| R33_BASE | 已有完整 R32 项目源代码根，只读使用原依赖，含 research/recogdrive-pareto、navsim 等。可用同分支独立完整副本。不能指到只有 R33 的稀疏副本 |
| P1 | 原设计目录的上层，已有 design/group.npy 与 support.npy |
| 原推理资源 | 原 ReCogDrive、NAVSIM V1 环境，NAV8、QROOT、VLM、BANK_ROOT、METRIC_ROOT、NUPLAN_MAPS_ROOT、TRAIN_FEATURES、FEATURE_FORMAT、INPUT_ROOT、NEW、R27 和其余已有变量。沿用原 token 特征或原 FEATURE_LOCAL，不重提图像或 VLM 特征 |
| OUT33 | 新的持久私有输出绝对路径，必须处于工程外，与 R32 两个输出目录及发布器根目录分开。不要把 R32 的 OUT32、任何输入路径或 Git 目录填到这里 |

只在独立子进程继承原有 Python 环境与输入变量。不得在 R32 的 shell 里改写环境。非标准 Python 依赖可在原有私有路径只读复用；若专用节点没有现成依赖，在 OUT33 独立目录展开现有依赖包。不要启动 node32.sh。常见路径补充如下。

~~~bash
export PYTHONPATH="$R32_DEP:$INPUT_ROOT/src:$INPUT_ROOT/b14:$INPUT_ROOT:$INPUT_ROOT/align15:$INPUT_ROOT/road16norm:${PYTHONPATH:-}"
~~~

run.sh 调用原 R27 的 live-env.sh 补齐导入路径。推理只导入 R32 的 restore、sample_input、solve、sim32 及 replay.sim。禁止调用 replay.run。模型读取 `training/<arm>/epochXX.ckpt`，D0 使用节点 a 上 B 的 epoch00.ckpt。不得读滚动训练状态作模型、改精度或偷换采样器。

## 2　现在启动，按依赖并发

**第一波。** 在有独立 CPU 配额的位置直接启动下列持久任务。使用服务器已有的作业调度器或 tmux 保持运行。每个命令单独提交，互不等待。只有一个独立 CPU 核时 cache 用 --workers 1，packet 先排队。默认 cache 两个低优先级进程，单进程数值库单线程。packet 不读取跟踪原图，只拼装已生成的私有盲审包。

~~~bash
cd "$R33_DIR"
bash run.sh cache --workers 2 --name counters --follow --poll 120
~~~

~~~bash
cd "$R33_DIR"
bash run.sh packet --name packets --follow --poll 180
~~~

启动即读取各自已完成的第 5 轮和第 10 轮任务，不等六组齐套。缓存交叉只等同面板 E、F 和公共 D0。损失归因逐臂独立提交，A 第 10 轮没到不阻塞 B–F。第 15、20 轮同理。第 20 轮处理 extra。完成状态来自原 `queue.json` 中 `finished[panel/arm/XX]==0`。如暂时没有任务可用，两个控制进程仅轮询任务状态。

**第二波与第一波并行。** 用集群已有的独立推理配额。提前把下列命令放入可等待资源的调度作业，每个作业独占一张已分配的 R33 卡，调度器注入单卡 CUDA_VISIBLE_DEVICES，每个作业至少另有独立 CPU 仿真进程配额。在资源不足时只挂单卡作业，不影响缓存任务。不要把 R32 的物理序号手填进来。

~~~bash
cd "$R33_DIR"
export R33_EXCLUSIVE=1
bash run.sh device --name worker1
~~~

第二张及更多独立空闲配额可同时运行相同命令，把名字换成 worker2、worker3 等。每个 worker 都从已就绪任务取活，使用公共 OUT33 中的分任务锁，不会同时跑同一个生成器任务。不要给 device 加 --follow。每次退出释放卡。调度器按 R32 新的完成事件再提交同一命令，或在独立 CPU 协调任务用下节的 next.py 查询是否仍有可提交工作。**只看进程与队列状态，不读取指标决定执行顺序。**

| 任务 | 先决条件 | 执行内容 |
|---|---|---|
| sample | dev D0 | 固定 100 帧多见证样本和支持计数 |
| swaps | E、F 和 D0 的同面板评测完成 | 交叉 EE、FE、EF、FF；两类请求阶段共用强制库；记录部署键可复用范围 |
| loss | 单个臂和 D0 完成 | 全 8×2 同键转移和互斥八格，集合保留和替换 |
| live | 同 swaps | 直接重新查同一缓存，仅为缺失的场景、生成器、请求补六个固定键。自主及改选复用同一缺项。与 swaps 可并发 |
| fresh | dev，先完成一次 D0 的新键参考 | 原来有高分兑现的多解请求，D0 和每个新模型各补相同两键，按请求和旧位置分别计数。不等待其他臂 |
| semantic | dev，先完成一次 D0 的重放 | 固定 100 帧，8 类各 2 原键，真实跟踪 0.1 秒状态和道路几何。自动判定，盲审输入只保留在服务器 |
| packet | 同轮 6 臂语义重放及 D0 已完成 | 打乱显示位置及样本顺序，输出私有盲审材料及两份空表。不要填任何主观判断 |

D0 的 fresh 和 semantic 可各占一个独立推理 worker。无额外卡时两者均排队。单卡到位也能做完全部任务。推理保留 R32 的单场景、单请求条件和原噪声顺序，不调用训练、重打分挑选或跨设备复制整套特征。

## 3　持续调度与续跑

在独立 CPU 协调端调用下列命令返回未占用的就绪任务名、等待项和完成项。它只读取任务状态，返回 JSON。使用现有调度器在有 ready 且没有覆盖这些任务的 R33 作业时提交单卡命令。当前没有新任务则等待下一轮完成，不向卡上提交空转作业。缓存和盲包进程自己跟随。

~~~bash
cd "$R33_DIR"
python -B next.py
~~~

- 继续到所有预定轮次完成。队列根由原发布器的位置映射；若环境必须跨主机，优先只读挂载已完成的 scores.npz 和 epochXX.ckpt、已有特征与地图。不能运行的部分列为等待或技术缺项，不填虚拟状态、不借用相邻检查点。
- 每个完成任务按独立文件原子发布。中断后使用相同 OUT33 和原命令继续。设备任务自动沿用已完成的逐场景 R33 输出。失败日志只存在 `$OUT33/logs`。对真实接口异常仅修 R33 后重启失败任务，不改 R32。若算法口径被意外改变，另建 OUT33 并清楚标注，不把两套口径混为同一结果。
- 进程名不可重复。多个独立单卡作业共享任务锁。仅处理某一批可传 `--epochs 5 10` 或 `--arms EF`，后续仍需运行默认全集。若 PPU 需要其他设备可见性变量，只在独立作业内匹配分配的设备。不得创建新的凭据或在提交中记录作业私有位置。

## 4　阶段提交

缓存首批完成立即推送，无需等卡。后续完成交叉补算、一轮归因和语义计数、新的完整轮次、末轮 extra 时增量推送。只设一个独立发布端，不能运行在原训练发布目录。若有必要的 R33 接口修改，在本工作区先对具体修改文件普通 commit，再执行下列命令。没有真实结果的任务仅记录运行或技术状态。

~~~bash
cd "$R33_DIR"
export R33_PUBLISH=1
bash publish.sh
~~~

`publish.sh` 只收集本轮固定结果名与脱敏作业状态，导出到原分支的 `research/recogdrive-pareto/noisemap33-results`。正常合并原分支的新提交，再普通推送。遇推送竞态保留双方变更重试，禁止强推、清空目录、覆盖他人改动或碰原发布器。必要时把技术缺项、进程退出类型和下一次固定启动命令写在该目录 RUN.md。不要把私有输出树放进 Git。

最终仅回复提交链接、已完成任务范围、固定调用数、排队与技术缺项。不要报告得分、趋势、优劣、原因、研究判断或建议。
