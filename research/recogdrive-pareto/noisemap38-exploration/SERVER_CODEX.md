# 服务器 Codex ｜ 直接执行全部 R38

仓库 IDayday/VLA-AD，原分支 `research/recogdrive-experiments`。执行本目录 [RUNBOOK.md](RUNBOOK.md) 的全部任务。以 [queue38.py](queue38.py) 为唯一任务清单。立即启动，持续推进到全部队列事件完成并推送。不要等 A 或 B 结论再开启 C。

## 硬性边界

- 只负责实现必要的运行适配、提交调度、运行、技术恢复、提交代码和固定格式结果。只读取调度事件、进程退出状态和处理技术错误所需的日志。**不做数据分析、结果解读、排名、统计检验或选算法。不要核验哈希、校验文件、做清单扫描、完整性预检、补做单元测试或预实验。** 不根据成绩调参、择优、提前结束或修改研究协议。
- 不停旧任务，不抢占资源，不动 R32–R37 的运行脚本、权重、缓存、运行目录和后台服务。只用已分配的空闲资源。不要调用 node37.sh、service37.py、旧 reserve 或旧训练入口。不要自动加 20 轮、NavTest、其他数据或其他权重。
- 在仓库外使用新的私有 OUT38。所有节点使用同一绝对路径，需支持 POSIX 文件锁和原子改名。日志、恢复点、环境、场景、轨迹、输入、标识符全部留在私有根。不得将原始记录或私有路径提交到仓库。

## 1　准备运行副本

从原分支当前最新内容建立独立运行副本和同分支的独立干净发布克隆。可复用已经为 R38 准备的副本。不要切换正在运行的工作树。以下示例从服务器已有仓库顶层执行，用调度环境提供的私有可写绝对路径 R38_WORK 与 PUBLISH38。对新副本执行一次，续跑时直接复用。

~~~bash
set -eo pipefail
umask 077
branch=research/recogdrive-experiments
export R38_WORK PUBLISH38
git fetch origin "$branch"
git worktree add --detach "${R38_WORK:?new isolated run path}" FETCH_HEAD
git clone --single-branch --branch "$branch" "$(git remote get-url origin)" "${PUBLISH38:?new isolated publish path}"
~~~

在各运行作业中复用原 R37 成功环境的 Python、依赖和只读挂载，可加载既有私有环境变量，禁止输出环境或凭据。继承 OUT37、OUT36、P1、NEW、R27、NAV8、BANK_ROOT、METRIC_ROOT、NUPLAN_MAPS_ROOT、QROOT、VLM、FEATURE_FORMAT、TRAIN_FEATURES 或 FEATURE_LOCAL，以及 RUNTIME32 或 OUT32_A 和 OUT32_B。R36_DEP 若为节点局部依赖，分别用该节点成功挂载。D0_CKPT 缺省沿用 P1/sota/D0-19/epoch200-step133000-full.ckpt。A10、A20 由 panels.checkpoint 从 R32 的 b 节点权重目录加载。R32 的 a 节点同时提供 D0 和评估面板。不可复制覆盖任何旧根。

各作业均进入同一目录并加载相同 OUT38。若私有环境源文件会覆盖本轮变量，在加载后重新导出本轮设置。发布作业只需运行目录、Python、Git、OUT38 和 PUBLISH38。

~~~bash
cd "$R38_WORK/research/recogdrive-pareto/noisemap38-exploration"
umask 077
export OUT36 OUT37 PUBLISH38
export OUT38="${OUT38:-$(dirname "${OUT37:?existing R37 output}")/noisemap38-run01}"
mkdir -p "$OUT38/logs" "$OUT38/private"
~~~

## 2　并行启动

使用现有调度器或独立持久会话。以下各段分别提交，**不要在同一个前台 shell 里等待上一段结束**。

单一发布作业。首次完成后发布，随后约每 10 分钟有新事件才推送，所有事件完成后最终推送并退出。

~~~bash
bash publish.sh --watch >"$OUT38/logs/publisher.log" 2>&1
~~~

CPU 作业。一份启动器默认 3 个独立进程，资源不足降至 1。也可直接用一个或多个 `bash run.sh cpu`。

~~~bash
python -Bu dispatch38.py --cpu 3 >"$OUT38/logs/cpu.log" 2>&1
~~~

设备作业选以下一种启动方式。所有进程都从共享队列取任务。优先并行 A、B 和 C。资源允许时先开 2 张单卡 frozen、其余单卡 online，冻结队列空闲后转 device。单卡或混合资源直接用 device。

**方式一。** 调度器已为每个进程提供单卡可见性时，不改设备掩码。每个作业各执行一次。下式的 device 可按上面的分工换成 frozen 或 online。

~~~bash
bash run.sh device --workers 4 --microbatch 4 >"$OUT38/logs/device-${HOSTNAME}-$$.log" 2>&1
~~~

**方式二。** 整节点已分配明确的多个独立物理 ID，且调度器允许按物理编号切分时，设置该节点 R38_DEVICES 为实际获配的逗号分隔 ID。仅在这一种情况下使用节点启动器。禁止推断、扫描或占用其他设备。不同节点使用互不冲突的日志名。

~~~bash
python -Bu dispatch38.py --devices "${R38_DEVICES:?assigned IDs only}" --workers 4 --microbatch 4 \
  >"$OUT38/logs/node-${HOSTNAME}-$$.log" 2>&1
~~~

每个设备进程独占一张可见卡。workers 是每卡的 CPU 模拟子进程数。按已分配 CPU 和内存选择 1–8，避免占满共享存储。微批可用 1、2、4、8、16，优先统一为 4，有稳定历史配置可统一用 8。总场景批始终为 64，严禁修改 16 次反馈预算。保留动作头 eval 模式、局部噪声梯度和在线训练梯度。不要启用 inference_mode 包裹训练或定向探针。

## 3　后台持续与异常处理

- 用调度器作业状态和下列命令读取完成事件计数。目标为 cpu 24、frozen 24、online 255，共 303。未齐时继续处理技术问题或续投空闲资源，禁止由结果大小、摘要或分数判定。NO_READY_TASK 仅表示该进程当前没有可领取的任务。
- 队列通过共享非阻塞锁避免重复运行。不同组并行，同组轮次有训练依赖。上一轮评估可与下一轮训练同时进行。遇技术错误继续其他可运行任务。单工作进程返回 1 表示有技术错误，节点启动器允许两次自动重试，仍失败时直接适配后重新启动相应入口。先发布已完成事件。
- 在作业时限较短的环境可设置 R38_YIELD_128=1，每次保存滚动断点后返回 75 并交由节点启动器或调度器续投。常规保持 0。需礼让资源才用本轮专属 OUT38/YIELD。它使工作进程在可中断点退出，恢复时仅撤销自己创建的本轮标记，续用原 OUT38，重启已退出的发布作业和队列。不要删除已完成标记或滚动断点。原生评估在当前小任务完成后交还资源。
- 实际遇到挂载错误时恢复原路径或节点映射。R36/R37 个别输入确实丢失时，只在新的私有补充目录按原脚本、同一场景、同一权重、同一随机流和原槽位顺序补该项，给当前读取函数增加只读回退。不得重做完整 R36/R37 或手造替代。无法获得原权重时让独立任务继续。
- 可以修环境路径、队列、保存、设备兼容和接口。显存不足依次减微批或回放进程数。若优化前向的接口不兼容，统一设置 R38_FAST_DIT=0 并记录。不要更改奖励、过滤规则、采样法、共享前缀、父轨身份、优化器步数、训练集和评测键。不得把定向轨迹当普通 GRPO 样本。涉及数值定义变化的修复不得混入已有结果，保留原输出并上报。

~~~bash
bash run.sh status
~~~

## 4　只提交明确允许的产物

发布脚本仅取固定路径的公开聚合和完成事件，写入 `research/recogdrive-pareto/noisemap38-results`。发布到 `research/recogdrive-experiments`，普通推送，分支前移先 fetch/rebase，禁止强推。发布者中断则恢复；结束后有缺失的推送或需要一次性提交已完成的部分时，用运行目录里的以下命令。

~~~bash
bash publish.sh
~~~

实际必要的源代码适配在发布副本按明确文件路径另行提交，与发布者共用 OUT38/private/publish.lock 排他锁。不允许整仓暂存或拷贝整个私有目录。不要提交原始日志、令牌、场景编号、轨迹、权重、私有环境、路径和凭据。已有公开结果视作不可变，技术修正另留版本，禁止静默覆盖。

最后仅报告完成事件数、执行状态、必要适配、未解决技术依赖和 GitHub 提交链接。不要汇报或解读实验数字。
