# 执行记录

首次交付只覆盖了想法与预实验。本任务接续到完整投稿材料或经验证的方向失败。原定 48 小时作为进度节点。全阶段保留单卡开发与 16 卡正式实验的区别。

## 已完成的开发验证

- HUGSIM 的 73 个重建已先冻结输入名单并还原物理初态。四个开发重建从真实多时刻相机输入产生 32 条新的原生轨迹；两个开发重建完成 96 格独立原生穷举及逐策略真实询问。读取完整几何与原生步骤的标签完全一致。开发与确认沿用完整重建单位；[原始录制对照](inputs/hug/recording-classes.json)额外发现 KITTI 的长录制重叠。
- 两家族开发例的十条原生候选在六种干预上的失败次数为 4、4、4、4、4、4、4、4、1、3。两个真实 Lazy 决策运行都用了 21 问。多数合成视角依赖、速度和车辆参数等价的脆弱条件已作为独立对照处理。[多模型评分](results/nuscenes/cross-hug/six-world/m-36ad052f32ae-near.json) · [实际询问记录](results/cross-acquisition/smoke-live/m-36ad052f32ae-near.json)
- 公开 nuPlan v1.2 原生 IDM 在真实行程检验了多车几何、更新顺序与路线重锚。压力开发窗含明确的错误背景复用和真正执行的拒答回退。完整行程、精确前缀、逐车缓存、空间索引与混合策略分别计时。[守卫](notes/engine-protocol.md) · [强局部增量对照](notes/engine-incremental.md)
- SMART 使用发布的 nuPlan checkpoint 和两个真实码本。有效输入缓存、同随机数复跑、不同抽样、仅生成真正消费的 token，以及最后一个块的代码本包络均有 CPU / PPU 开发实证。[运行证据](notes/smart-runtime.md)
- 先封存的 Waymo 人判检验、原生候选的分数传播学生、nuScenes 六录制自然菜单都已验收。依据各自分母，结果分别限定于人工筛选三元组、已有调参行程和自然相机开发样本。[人评](notes/interface-waymo.md) · [学生](notes/native/native-decisions.md) · [自然菜单](results/nuscenes/development-decisions.json)
- 核心理论和英文工作稿已能按 ICML 2027 样式编译。仅复制轻量复现包并清空工作区 Python 路径，重新计算两个开发重建的 96 个标签、每一项实发询问及其终止语义成功。[便携包](reproduction/README.md) · [隔离复核](tmp/engine-release-isolation.json)

## 接续正式计算

两作业的真实云端 ID、资源和工作区由公共监控脚本核对。首个前台等待器原始快照见[公共等待记录](monitor/foreground-01/STATE.json)，任务在[公共池提交回执](monitor/pool-submissions)中。查看当下云端和 worker 情况，在本任务目录运行 `python3 -B src/cluster_snapshot.py`。公共池完成后还需检验原生回执的独立场景覆盖、逐项标签、错误和协议哈希。

等待器报告环境准备或运行时，核实真实 JobId、容器名、16 个设备、共享盘和新鲜心跳，再显式绑定公共池。每个授权 Pod 在自身 tmpfs 放置本任务识别文件；公共池的 `--require-path` 在 worker 本地检查，进程启动后再验一次云端 ID。所有持久资料、代码与科学回执都存在本项目。保持两节点的独立归属，结束后保留节点。

若正式结果暴露实现错误，保留原始分母、失败回执与时间，定位是评分器、样本适用条件还是方法本身，重新验证时记录已开封范围。最终判断遵循[开封前判据](notes/decision-contract.md)。报告由 `python3 -B src/render_study.py` 生成；历史导航在最终科研验收后追加。

## 第一台真实节点

2026-12-01 09:25 UTC 第一个作业离开云端排队，09:26 进入 Running。原生进程核对到 16 张 PPU-ZW810E、Torch 2.8.0 / CUDA 12.9、研究目录和所需共享数据。逐 Pod 的 tmpfs 调度标志与公共池绑定均按实际 JobId 核对。默认 bridge 的本机残留配置不兼容；官方 websocket 终端成功完成同一 Pod 核查。公开 watch 返回的 14 个历史告警均属其他作业，后续按公共池原始任务回执和两台已授权 worker 的心跳监控。[硬件回执](monitor/native-node-dlcapsaa397jh5ti.json) · [分阶段公开计算池状态](monitor/study-queue.json)

Qwen 首轮 16 卡验收完成，4 个跨 DSW / DLC 重复输入的文本及轨迹完全相同。开发 16 重建的 768 格均通过穷举核对，447 格原生失败。旧宽区间先验的真实询问数逐动作 Bayes / 联合 GBS 分别为 481 / 384。用开发行程内留一重建经验先验作方法选择时，离线回放相应为 449 / 341，固定为确认比较。八候选在同场六世界的风险只在 2/16 个开发重建上存在差异。确认的 57 个重建已新生成 456 条原生轨迹。[方法锁](inputs/hug/confirmation-lock.json) · [动作选择锁](inputs/hug/choice-lock.json)

SMART r2 多卡硬检查在两个已知开发例的全部 16 个副本拒绝放行。DSW 复现指出 `torch.bmm` 的广播旋转矩阵在 PPU 使用了 stride=0 的批维，某个真实演员的枚举坐标差达 172.3125 米。复现时将旋转批次实际物化，逐模板结果恢复至独立 CPU 对照并与被抽中的官方 token 一致。保留 r2 失败记录；该版本没有读取 12 条新 SMART 行程的未来目标。[r2 原始验收](results/smart/dlc-rank-smoke-r2) · [几何复现](results/smart/r3-debug)

## 第一组确认结果与补充验证

57 个 Qwen 确认重建共 2,736 个原生结果，跨动作 GBS、逐动作 Bayes、全景几何及所有实发策略逐格相同。相同边缘先验下，跨动作用了 1,000 次、逐动作 1,442 次。可独立搬移的压缩输入与算法已重放全部 73 个开发和确认重建。另增加事后最短证书诊断，量化几何约束能否让已经知道真值的逐动作教师也需要更多测试。[实发与录制级间隔](results/primary-native-receipts.json) · [便携主板核验](results/reproduction-formal.json) · [事后证书口径](notes/certificate-audit.md)

nuPlan 24 条独立记录中，守卫使所需完整执行从 341 次降至 294 次，原生全表包括 630 格通过与 378 格未通过。SMART r3 在开发输入通过 DSW 与 16 卡校验后，完成 12 条记录的全部 24 个抽样。四秒终块 token 证明比有效网络输入缓存再少 25 次前向，墙钟差很小。真正从发布补件恢复原生 nuPlan 计算时，官方地图初始化会访问全部四城，单场景亦如此。发布回放给四城数据建立只读引用，在自己的运行目录持有地图锁。24 个公开库、锚点和目标轨迹定位成功，一段 42 格真值和四种方法已在搬出的代码上逐项核验。[nuPlan 正式计数](results/engine-policy-main-summary.json) · [SMART 正式结果](results/smart/formal-density12-r3/summary.json) · [原生回放回执](tmp/native-release-checked/case-01.json)

NAVSIM 504 个新场景、36 条行程的官方逐项成绩已与开封前锁定的决策对齐。独立数值包重算的 40 个方法/菜单均值均一致。十候选同预算残差相差 +0.286 PDMS，区间跨零，且低于开发工程板选出的固定槽。随后核实全部 504 个相机锚点均能对应原生 nuPlan 数据库，登记了单独的反应式直接决策验证。排除 4 条以前已运行反应式交通的行程、4 条没有符合初态准则的行程，冻结了 28 条录制，23 条有十个数值不同的候选，5 条有八个。此追加仅使用未来交通查询前的状态与源时钟、原生预测身份及输入可用性。[NAVSIM 正式结果](results/native/navtest-locked/student-results.json) · [相机与反应式配对协议](notes/reactive-vla-paired.md) · [冻结行程](inputs/reactive-vla/locked.json)

## 投稿材料验收

28 条真实相机与反应式交通录制的 1,620 个独立控制－世界组合全部完成原生执行。两臂均准确找到 28 个赢家。84→57 次源执行的全部差值来自一条十个候选全败的录制，唯一能改善首选的另一条录制两臂各需要一次执行。[按录制统计](results/reactive-vla/summary.json)

官方作业累计完成 44 个有效科研阶段。原 SMART r2 验收失败及其未被准入的后继任务保留，采用独立命名的 r3 开发验收和正式记录。[旧阶段与替代关系](monitor/smart-r2-superseded.json) 当前云平台时间、worker 和队列请运行 `python3 -B src/cluster_snapshot.py` 查询。

从实际交付 ZIP 解压，独立重放 73 份 HUGSIM 开发和确认表，重求 57 个确认场景的全部最小证书，重算七块跨引擎结果和 28 份相机－反应式决策。原生复现入口对一个 42 格状态菜单和一个 60 格真实相机菜单重新执行，全部资格、所需源数和赢家一致。源码独立重编的 14 页 PDF 逐页文本与交付稿相同，正文 7 页，中文正式报告的 52 个链接和 9 个章节锚点通过核查。[投稿材料](delivery/README.md) · [验收记录](results/submission-acceptance.json)
