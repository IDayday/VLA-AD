# WorldEngine 搭建记录

## 来源和范围

- [计划](PLAN.md)限定为设施搭建和评价适配。上游 Git 固定 bd2b67e81b650bc369df2717fc299ac7f66226ae，HF 数据版本为 57a85dcd4fbc9aa6b40d019379afe794d9363d9d。完整清单在 [upstream.json](receipts/upstream.json)，选择的 160 个文件共 4,809,643,650,661 字节，见 [selected.json](receipts/selected.json)。[ModelScope 交叉校验](code/check_mirrors.py)和目录清单证明所有 147 个资产分片及 8 个场景包大小、SHA-256 与当前 HF 版本一致。下载时按 HF 校验值验收。
- [重建配置核对](receipts/coverage.json)基于官方 v2.2 token 和日志名单，读取重建配置显式字段。NAVTRAIN 有 12,862 个重建单元，训练部分 85,091/85,109，验证部分 18,179/18,179。尚缺 [18 个 token](receipts/navtrain-missing.json)。NAVTEST 有 1,491 个单元，12,146/12,146。失败子集有 290 个重建单元，729 个 token 全部在 NAVTEST 里，但只有 59 个重建目录同名，保留单独的发布包。配置映射只证明列出了相应编号。实际可加载数量按后续验收回执统计。
- [共享数据核对](receipts/logs.json)覆盖 1,328 条日志。NAVTRAIN 1,030 条来自 nuplan-full 的 trainval，162 条来自 nuplan/data/cache/train_boston，NAVTEST 136 条来自独立 test。原始数据、公共环境共用只读。工作区和团队盘处于同一 CPFS 池，须监控剩余空间。部分旧 nuPlan Vegas ZIP 不能作为标准完整 ZIP 打开，已使用匹配的解包数据库。
- 自有下载位于 original/，临时块位于 tmp/parts/，下载回执位于 receipts/downloads/。初始下载由 code/fetch.py 发起。前两片均校验后 code/handoff.py 只切换本任务下载器至 code/stream.py，加入八套场景包的同哈希镜像。已完成会跳过，残缺块重取。code/unpack.py 使用独立订单回执，向 receipts/staging.json 绑定的未发布目录写入并逐项回读。任何已存在异内容拒绝覆盖。没有正式发布前，不得把临时路径当成团队入口。
- 在本目录运行 `python3 -B code/status.py` 查看下载和暂存。传输日志见 logs/fetch.log，解包见 logs/unpack.log。先核实进程归属和活动实例再操作。上次运行已退出时可用 `python3 -u -B code/stream.py --workers 10 >>logs/fetch.log 2>&1` 或 `python3 -u -B code/unpack.py >>logs/unpack.log 2>&1` 独立恢复。完整压缩包在首次发布验收前保留。

## 兼容性和验证

1. 在 stage/runtime 内准备依赖，以真武现有 SDK 和 PyTorch 为基础。复用本工作区已编译的 GSplat 1.2.0 前向算子。通过两视角 [算子测试](receipts/kernel.json)。原版运行时会用 reset 参数作场景数组下标，单场景适配器使用 0，Python、NumPy 和 Torch 的随机种子独立设为 20261122。Torch 默认安全加载不接受资产内 NumPy 数组，仅在加载已验证的官方重建资产时临时允许相应 NumPy 类型。
2. 现有 v1.1 运行时的评分代码能读取旧缓存，但 MetricCache 结构与创建函数参数不兼容。仅在本次发行副本还原 [官方 v1.1 类型](https://github.com/autonomousvision/navsim/blob/v1.1/navsim/planning/metric_caching/metric_cache.py)。v2.2 取自官方提交 359c7f72304bfa8273e754224a213d3751bd2340。两套代码分别启动进程，原始日志重建与既有缓存同输入比对完成。另用 Alpamayo 实际评分和聚合入口交叉核查 3 个相邻 NAVTEST 样本。[v1.1](receipts/parity-v1.json) · [v2.2](receipts/parity-v2.json)。
3. 原始三场的 EC 沿用官方映射。闭环分支使用录制的状态和交通，保留合成标记且不套人驾豁免。官方邻接函数会过滤所有合成帧，因此只在当前回合、相邻决策步和正时间差不超过 0.55 秒时，显式给官方聚合器传入配对。一次 12 步测试导出 16 帧，v1.1 可评 3 次规划，v2.2 可评 5 次规划及 4 对 EC。恒速直行通过弯道出现驶出可行驶区域，分数为零。该结果用于接口验证，不能视作基准成绩。
4. 两场 IDM 反应式闭环和原生评分均产出。二次启动成功命中两场完成记录。回执和测试细节保留在 work/check-batch、logs/batch.log。BWM 官方权重严格加载通过。已出现缺乏全时段可控周车、动力学不可行、运动连续性拒绝等情况，验证中保持上游筛选阈值。

## 真武与团队目录验收

- [对照记录](receipts/velocity.json)核对了首次重建分片 5 条 nuPlan 日志。以 1 秒中心差分核对向量，筛选间隔 0.95～1.05 秒且速度超过 1 m/s 的样本。发现 BWM 把 ego_pose 中的自车坐标速度放进了地图坐标张量。适配入口在特征构建前对速度和加速度按航向旋转，周车速度不变。原始代码保留在 source/。检查 [BWM 的入口](stage/tools/bwm.py) 与 [原版传参对照](tests/bwm-unmodified.py)。
- BWM 以相同的三个起点、种子和每项最多三次的尝试预算验证。保留全部原生运动和场景检查，原版输入接受 0 个，修正后接受 6 个。每个起点两份变体之间都有周车路径变化。[轨迹核对](receipts/bwm-smoke.json) · [官方合并日志](logs/bwm-rotated.log) · [实际渲染](receipts/frames-drive-generated.json)。BWM 生成数据含 4 帧过去和当前帧，适配器按 metadata 中的 actual_past_timesteps 决定首步，规划器读取最近四帧。非首 token 使用同一单元的 video_scene_dict.pkl，导出保留真实 digitaltwin_asset_id。
- [独立启动](tests/from_team.sh)从团队盘专用暂存根加载运行时和 NAVTEST 场景，清除 PYTHONPATH 及单独路径覆盖。运行 12 次规划，导出 128 张图，重算两版评价并与工作区结果逐行核对。[回执](work/team-hidden/accepted.json)。在 NAVTRAIN 红灯场景中，前向恒速轨迹的 TLC 为 0，减速停住时为 1，额外偏出道路时 DAC 由 1 变为 0。见 work/eval-selected、work/eval-stop 和 work/eval-deviate。
- 传输切换时确认原任务主进程与所有下载子进程归属，仅停止自己的初版进程。清点已退出的子进程时发生 NoSuchProcess。重新确认没有遗留传输后，从已校验文件和完成区间恢复。记录在 [交接回执](receipts/handoff.json)。共享盘个别 LIVE.json 刚更新时出现 ESTALE，再次读取成功。
- 本次用户批准的六台已有 DLC 节点仅使用空余 CPU、内存及网络。只提交低优先级、非独占、GPU 数量为 0 的任务，严格核验实例绑定和会话。不调整已有节点或占用其他项目的 GPU。DSW 单卡运行真实仿真。 [准入快照](receipts/probe-nodes.json) · [网络统计](receipts/download-window.json) · [提交](receipts/submissions/)。
- [下载回执](receipts/downloads/) → [分片解压回执](receipts/extracted/) → [场景构建](code/ingest.py) → [场景读回回执](receipts/scenes/)。code/ingest.py 非独占申请 10 核、72 GiB、0 GPU，按分片自动衔接，跳过已完成部分。独立作业的完整原始 PKL 归档到 data/sim_engine/scenarios/original/{navtrain,navtest}/chunks/。最终验收须检查 stage 内工具、第三方许可、文件清单、安全发布以及发布后正式路径的实测。

## 传输限制及官方场景包

- 2026-12-15 用户要求 WorldEngine 总下载限到 20 MB/s。已停止所有跨节点测速，DSW 只运行一个下载协调器。work/limit-bps 固定 20000000 B/s，10 路各 2000000 B/s。重启使用 `python3 -B -u code/stream.py --workers 10 >>logs/fetch.log 2>&1`，旧的 fetch.py 仅作为基础函数模块。不要并开第二个下载器或跨机补传。回执见 [限速](receipts/rate-change.json) 与 [一分钟实测](receipts/rate-check.json)。剩余时长按限速后的实测值估算，校验、尾段、重试及传输间隙还会增加耗时。
- 官方 8 个 PKL 按固定版本保留。code/packs.py 用公共池的 CPU 余量建立逐包索引。原始 NAVTEST 失败子包实际包含 288 个条目，配置的 729 个 token 是这些重建单元的候选覆盖。模型驱动读取发布包时按配置解析重建单元，避免用每个场景的编号拼出不存在的 3DGS 目录。个别旧包的字段需要适配时，在内存副本中转换，不改动下载原件。
- 8 个上游场景包均通过 SHA-256 校验和逐包索引检查，共 12,862 条记录、7,800 个唯一起点，8,182 条记录须按配置映射重建目录。与 NAVTRAIN 的 12,862 个重建单元数量相同只是巧合。预制场景关系见 [汇总](receipts/packs-summary.json) 与 [逐包索引](receipts/packs/)。真实增强包取一条非重建目录同名的记录，位于 work/official-augmented，实测闭环生成 104 张图。合成状态按相同回合的实际时序评分。

## OpenScene 缺帧

- NAVTEST 第 2 个分片初次转换 751 / 774 个场景。剩余 23 个起点涉及同一日志的 3 帧。OpenScene 相邻时间相差约 1 秒，nuPlan 对应时刻的帧和状态实际存在。[故障记录](receipts/diagnoses/navtest-part002-v1/)与[同帧号提取工具](stage/tools/nuplan_frame.py)。保持原 nuPlan 的时间和起点；按实取回车辆姿态、目标框、路由、灯态。相机标定取同一日志，指令沿用上一条，片首缺前帧才使用第一条。回执同时记录前后指令是否相同。原始基准评价继续使用实际 OpenScene，不将补帧当成实拍数据。
- [52 帧留出对照](receipts/diagnoses/recovery-test.json)逐物体核对 4,445 个框和 470 条灯态。重新提交该片时逐一核对已成功文件的 SHA-256，只重跑失败项。全部 774 个场景已读回。补齐的 23 个场景逐个核对时间戳，帧间隔 499,506 至 500,304 微秒，涉及的 3 个时刻前后导航指令相同。取 1029003770aa5e2e 在真武 810E 导出 128 张图，已分别验证 v1.1 三个和 v2.2 五个窗口、四对 EC。[闭环读回](receipts/diagnoses/frame-render.json)。
- 补跑时先保留故障文件和单元回执，执行 `python3 -B code/submit_cpu.py SHA v2`，公共池回执为 COMPLETE 后，运行 `python3 -B code/stage_retry.py 首次任务名 v2`。数据成功读回后将本次故障归档。监督命令为 `python3 -B -u code/watch.py >>logs/watch.log 2>&1`。已退出的 CPU 提交器在无其他实例时可通过 `python3 -B -u code/ingest.py >>logs/ingest.log 2>&1` 恢复。待工作区完整验收后使用 code/publish.py；不可提前开放暂存目录。
- 旧下载入口已禁用，统一使用 code/stream.py。下载进度中的 completed_ranges_MBps 统计最近 3,600 秒内完成的块，窗口两端未完成的块可能引入误差。瞬时活动连接逐一核对限速选项，见[二次限速验证](receipts/rate-verification.json)。

## 进程中断与恢复

- CPU 提交器、监督器随后有进程以 143 退出，下载器合并 NAVTEST 第 7 片时也发生同类中断。未见脚本异常堆栈，退出来源未确认。复核进程和锁、检查无在途 curl、核对代理状态、恢复单实例下载器。第 7 片从已保存的块重新拼接和校验；第 8 片跳过已完成的块。下载限速仍为总计每秒 20,000,000 字节。

## 分阶段限速

- 以 [分阶段策略](receipts/phase-policy.json) 为准，覆盖前文的单一限速描述。NAVTRAIN 三维分片之外共 31 个文件，626,532,845,935 字节，10 路合计 15 MB/s。全部通过 SHA-256 后，剩余 NAVTRAIN 三维重建沿用合计 15 MB/s，每路 1,500,000 字节/秒。code/stream.py 统一调度，code/task-curl 按重建分片哈希再次检查。任何工作区的恢复操作仍使用原 10 路单进程命令。
- [OSS 待下载清单](receipts/navtrain-oss-pending.csv) 包含仓库相对路径、完整文件字节数、SHA-256 和上游固定版本下载地址。OSS 从 002 到 128，DSW 从 128 到 002。001、129 已完成。无固定分区，接近时按已完成编号对账，重复片无需传输。清单以已验证的整片为准，部分接收的区间不算完成。重新导出用 `python3 -B code/train_manifest.py`。尚未接入 OSS。

- 当前优先传完 NAVTEST。第 8 片在途时先限至 18 MB/s，再降到 17 MB/s。第 9 片在途时用户再次调整至 15 MB/s。当前配置和 [连接实测](receipts/rate-15-check.json) 优先于早期测速记录。已删除固定分区，DSW 从 128 往下、OSS 从 002 往上。

- NAVTEST 第 9 片下载时按用户要求临时限速 10 MB/s，保留原来的 15 MB/s。临时值在 work/temporary-limit-bps，DSW 在新建每条连接时都读取这一设置。没有设定自动恢复时点，等待恢复指令。code/verify_limit.py 核实十路进程，code/status.py 报告实际限速和剩余文件量。

## 暂停交接

用户明确要求暂停并等待唤醒。work/fetch.pause 保留期间禁止恢复。本任务下载器、连接、CPU 提交器、解包及监控均已退出。NAVTEST 001～009、015 已校验，009 解包未完成，从同一压缩文件重新开始解包即可。010 的已完成区间会复用，未完成区间由下载器重新请求。NAVTRAIN 001、129 已校验。收到明确继续指令后再解除本任务暂停，核对代理及节点状态后按恢复步骤启动。临时总上限 10 MB/s 保留，常规总上限 15 MB/s。首版未发布，发布检查使用 code/publish.py --preview 和 code/publish.py --release。

## 已有资产首版

- 用户改为直接用已下载的数据搭建，继续保留公网下载暂停标记。按 [28 个完整源文件](receipts/initial-existing.json) 生成首版，NAVTEST 第 009 片从原压缩文件重新解包，100 个重建目录、500 个文件，经公共池 10 CPU、0 GPU 转换 726 个起点。第 010 片断点仍在，不进入可用索引。见 [解包记录](logs/existing.log)、[转换记录](logs/convert-existing.log) 和 [按起点核对](receipts/existing-coverage.json)。
- [配置分组](code/available.py) 用 NAVSIM v2.2 官方日志划分。主目录 9,372 个起点均有独立场景文件，1,355 个训练起点，验证起点为零，测试起点 8,017 个。失败包与已装 NAVTEST 相交 149 个，另外 139 个只能从失败包使用。8 套大包共 425 个条目匹配已装资产，不要把包内记录数与主目录直接相加。118 个 NAVTEST 起点涉及 11 个从 nuPlan 补回的时刻，导航指令前后相同。inventory 的 --exclude-recovered 提供纯 OpenScene 时序筛选。
- [团队版暂存环境实测 BWM](work/bwm-team-preview/accepted.json) 用 e66adfccc5f85491 和主种子 20261122，得到 2 个 21 帧变体。[两场批量断点](work/batch-team-preview/accepted.json) 使用新的清单入口，各生成 96 张图，再次执行命中两份完成记录。新增命令和依赖说明见 [使用说明](stage/README.md)。
- 发布只覆盖有完整转换和回读记录的分片。程序、链接和各分片通过检查后在同一文件系统建立硬链接，初次发布通过专用临时目录和目标独占检查完成重命名。团队根目录与原始依赖的权限不做改动。后续补片须先核对新授权、分片哈希、文件大小与场景回执，维护已发布条目只增不删。不要修改或覆盖尚未核验归属的目录或文件。独立暂存目录及原始压缩包保留供后续增量校验。

- [正式入口](receipts/released.json) 已完成实际启动复核。[从团队盘复跑的 12 步测试](receipts/team-test.json)有 128 张图，两版的 3、5 个窗口及 v2.2 的 4 对 EC 与原记录逐项相同。示例恒速直行驶出道路导致两个版本都给零分。另用[三个连续的原始场景](receipts/team-original-scores.json)对照各分项，排除只在零分例子上一致的可能。正式目录新转换了第 009 片的 6a6362156db75390，24 帧、5 条轨迹均与预转换文件吻合，原生反应式闭环输出 96 张图。使用 [同帧测试](tests/latest_part.sh) 和 [回执](receipts/part009-live.json) 复查。
- 启动日志可见镜像已有的 RequestsDependencyWarning。实测本地转换、渲染和两套评分不受影响，没有改动系统库。使用者需保有原始地图、日志及数据库所需的读取权限。此次验证环境为团队挂载的 DSW 真武 810E 单卡，不能据此确认不同账户权限或多卡性能。

## 恢复下载和定时限速

2026-12-15 用户授权从 NAVTEST 第 010 片的断点继续，当前总上限 21 MB/s。北京时间 12 月 16 日 08:10 降为 10 MB/s，对应 UTC 12 月 16 日 00:10。10 路连接均分总限速。保持先 NAVTEST 后 NAVTRAIN 的顺序。

[限速计划](receipts/rate-schedule.json)的实际配置位于 `work/rate-schedule`，依次为生效的 Unix 时间戳和之后的每秒字节数。每次连接启动时自动读取。跨切换点的高速请求在阈值前超时，随后以低速重试该区间。已完成的区间仍可复用。恢复同一下载器时计划继续有效。使用 [进程和吞吐采样](receipts/rate-21-live.json) 核对当前速度，使用 [本机 HTTP 测试](receipts/schedule-switch-test.json) 复核切换逻辑。
