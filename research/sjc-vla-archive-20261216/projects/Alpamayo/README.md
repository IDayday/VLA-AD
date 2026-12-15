# Alpamayo 与 AlpaSim 基础设施手册

个人维护的 AlpaSim 运行环境已弃用。新工作请使用[团队版 AlpaSim 与 AlpaGym](/mnt/data/alpasim/0.197.0-ppu22/README.md)，并把 `ALPASIM_WORK_DIR` 设为自己项目的可写目录。默认读取[团队 NuRec 26.01 场景](/mnt/data/alpasim/datasets/NuRec-26.01/README.md)。项目旧命令继续支持原参数、模型适配器和输出目录，底层使用团队运行环境。旧场景路径和大权重文件通过软链接访问团队实体。下文的构建版本、补丁与实验配置供历史复核。

Hugging Face 授权与旧令牌路径兼容方式见[环境手册](../ENVIRONMENT.md#hugging-face-数据访问)。

本项目使用原生 PPU 服务运行 AlpaSim 闭环。主基线为 Alpamayo 1.5-10B，备选基线为 Alpamayo 2 Edge。通用入口默认使用 NuRec 26.01 的 875 场景。批次的模型、场景口径与验收记录见[研究导航](doc/研究导航.md)和[第一批实验](1121-first-baselines/PLAN.md)。

两组 2 Edge 权重可通过[团队配对评测入口](/mnt/data/alpasim/0.197.0-ppu22/paired-eval/README.md)在同一卡使用同一批起点分别驾驶。场景在两个回合完成时滚动补位，按同一清单汇总官方评分。单卡配置可通过场景分片用于多卡。

## 环境与资产

| 组件 | 运行方式与入口 |
| --- | --- |
| DSW／DLC 基础镜像 | Ubuntu 24.04、Python 3.12、PPU SDK 2.2、PPU PyTorch 2.11。16 卡验收使用 `acr-df-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/ppu/df-sjc:sjc-alpamayo`。构建产物依赖镜像的 Python ABI 和 PPU 动态库。换镜像后先核验版本，再做真实单卡与 16 卡验收。 |
| Runtime、Controller、Evaluator | 共用环境 `public/envs/alpasim-common`，使用 CPU Torch。AlpaSim 0.197.0、Runtime 3.1.0、Evaluator 1.36.0。[版本与提交](public/manifests/versions.json) |
| 驾驶器与物理 | `public/envs/alpamayo-drivers-ppu22`。Alpamayo 通过 `bin/alpasim-driver-ppu` 使用 BF16、SDPA 和固定 SDK。物理模块使用 Warp CPU。 |
| NuRec 渲染 | 使用团队 `public/envs/nurec-ppu-sdk22` 和团队 `public/nurec-26.10`。通过 `bin/nurec-ppu serve-alpasim` 启动。[源码、构建依赖及哈希](public/manifests/nurec-ppu-sources.json) |
| Alpamayo 权重 | 1.5 的权重链接到 `/mnt/LLM_weight/nvidia/Alpamayo-1.5-10B`，DLC 任务只读挂载该目录。2 Edge 权重来自 `/mnt/LLM_weight/nvidia/Alpamayo2-Edge`，项目保留 `public/models/Alpamayo2-Edge` 兼容入口。处理器缓存见 `public/models/hf/hub`。[1.5 权重](public/manifests/Alpamayo-1.5-10B.json) · [2 Edge 权重](public/manifests/Alpamayo2-Edge.json) |
| NuRec 场景 | `public/datasets/NuRec-26.01/all-usdzs` 指向 `/mnt/data/alpasim/datasets/NuRec-26.01/all-usdzs`。清单固定 clip ID、USDZ UUID、起点、修订、文件大小及 Git LFS 指针。[913 场景](public/manifests/nurec-26.01-public913.csv) · [875 场景](public/manifests/nurec-26.01-eval875.csv) |

DLC 将同一 CPFS 挂载到 `/mnt/workspace`。1.5 的 DLC 启动入口在任务进程树的独立挂载空间内，将具体权重目录绑为只读。新镜像接入时核验 `unshare`、权重分片读取和实际 PPU 运算。[只读挂载入口](bin/with-team-weights-readonly)

项目新增的持久化文件均位于本项目下。运行入口请保留虚拟环境的 Python 启动路径。计算池对任务参数做路径解析，因此由 [DLC 启动脚本](1121-first-baselines/code/run_dlc_batch.sh)在节点上选择 venv。

## PPU 兼容与复建

| 适配 | 实现与验证入口 |
| --- | --- |
| Torch 动态库 | 只给 CPU 侧入口添加共用环境的 Torch 库目录。原生服务启动前从其子进程路径移除该目录，避免 PPU Torch 链接到 CPU Torch 的同名库。[服务启动器](config/nurec-ppu/native_services.py) |
| NuRec 与 GSplat | 使用固定的 NuRec 26.10、gsplat、CCCL 和 GLM。GSplat 补丁处理 PPU 编译的 kernel launch bounds 及训练模块导入。用 `bin/check-nurec-gsplat` 检查前向。已有反向冒烟在动态共享内存设置处报错。[构建与补丁](config/nurec-ppu/) |
| 动态场景与着色器 | tiny-cuda-nn 使用包含 LoD／Permuto 的固定版本。PPISP、Lietorch 和 Torch Scatter 与 PPU 环境一起构建。Slang 先检查生成的 CUDA 源，再对同指纹着色器原子发布，保留一致内容的修改时间，以便多卡共享编译缓存。[Slang 适配](config/nurec-ppu/slang_ppu.py) · [原子发布补丁](config/nurec-ppu/slang-collector-publish.patch) |
| 传感器接口 | NuRec 原生服务同时注册 AlpaSim 0.197 的传感器 gRPC 名称。用 `bin/nurec-ppu check-camera <USDZ>` 检查标定，用实景验收检查生成的 RGB 和驾驶轨迹。[传感器 RPC 适配](config/nurec-ppu/alpasim_rpc.py) |
| 物理 | Warp GPU 路径在 PPU 的设备分配测试中报错，服务使用 `--device=cpu`。CPU 路径沿用同一地面网格和射线求交内核。[设备选择补丁](config/nurec-ppu/alpasim-physics-select-device.patch) |
| 1.5 离线加载 | 项目补丁使驾驶器序列化配置时跳过默认 VLM 的远程处理器查找。[离线补丁](config/nurec-ppu/alpamayo1.5-offline-config.patch) |
| Edge 图像处理器 | 每个驾驶进程加载一次 processor，在连续规划中复用。SDK 保留原有调用方式。复建时应用 SDK 补丁并用打补丁的 Driver 源码构建对应环境。[SDK 补丁](config/nurec-ppu/edge-resident-processor-sdk.patch) · [Driver 补丁](config/nurec-ppu/edge-resident-processor-driver.patch) |

复建时按源码清单校验归档，使用原生扩展构建入口及对应补丁，再检查前向算子、实景首帧、驾驶响应与评分。此环境使用自建 NuRec 26.10 GSplat，AlpaSim 0.197 的上游默认传感器镜像为 NRE 26.04。与其他渲染环境对照时记录两侧的后端、版本和同场景测量。[原生扩展构建入口](config/nurec-ppu/build-native.py)

## 下载与数据校验

日常复用已校验的团队场景。旧下载入口对已发布文件执行校验；共享文件缺失或损坏时应由资产维护者修复。以下登录及下载流程供独立数据准备时参考。

接受 [NuRec 数据集协议](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)后，在 DSW 终端运行 `bin/fetch-scene --login`。程序隐藏输入并校验访问，把只读凭据保存在项目私有目录，权限为 600。

`bin/fetch-scene <clip_id>` 下载单个场景。批量下载使用 `bin/fetch-suite <runs 下的独立目录> --jobs 4`，两条入口都显式走师兄线路。批量任务先补筛选集，再补其余 38 个场景。恢复时复用同一下载目录。文件通过官方 LFS 校验后原子发布，评测只读已发布且大小符合固定清单的 USDZ。下载状态位于该批次的 `status.json`。

首批固定规则为 875 个筛选场景使用 V5 录制导航，余下 38 个使用 AlpaSim 几何导航。采用统一的 199 步设置、2.2 秒记录预热和 Wizard 生成的公开车头纹理。场景实际可用时窗由 Runtime 根据数据裁剪。正式评价分别报告 875、38 和完整 913。[上游导航覆盖](public/alpasim/data/nav/README.md) · [场景定义](public/alpasim/data/scenes/README.md)

2 Edge 要求导航文本非空。用 `campaign.py` 或 `dispatch_ready.py` 创建 Edge 几何导航任务时，可通过 `--edge-empty-geometry-nav` 将空指令填为 `Continue straight`。适配保留时间戳和导航状态，逐步记录回退事件。[空导航适配](config/nurec-ppu/edge_empty_geometry_nav.py)

1.5 使用四路相机、四帧历史、单候选，启用 PPU JPEG 解码和扩散专家 CUDA Graph，最多缓存四个形状。2 Edge 使用六路相机、21 帧历史、六候选，按 `CLOSEST_LATERAL` 选择轨迹。[固定批次配置](1121-first-baselines/config/)

AlpaSim 与 HUGSIM 的主基线均使用 1.5 单候选和 2 Edge 单候选。Edge 单候选使用同一权重、输入与步进种子，生成一条轨迹并直接下发。六选一作为同模型对照，所用固定配置另有独立评测身份。[第一批实验计划](1121-first-baselines/PLAN.md)

## 单卡验证

`bin/alpasim config` 查看 Wizard 配置，`bin/alpasim check 1.5 full` 验证清单解析，`bin/check-evaluator` 验证官方 ASL 和评分链路。原生 PPU 实景验证使用以下入口。

```bash
cd /mnt/workspace/Alpamayo
source env.sh
task="$ALPAMAYO_ROOT/1121-first-baselines"
python="$UV_PROJECT_ENVIRONMENT/bin/python"
"$python" -B "$task/code/campaign.py" "$task/work/local-example.json" \
    --model 1.5 --ranks 1 --first-ready 1 --seed 20261121
CUDA_VISIBLE_DEVICES=0 bin/with-team-weights-readonly "$python" -B "$task/code/run_batch.py" \
    "$task/work/local-example.json" "$task/work/local-example"
"$python" -B "$task/code/verify_batch.py" "$task/work/local-example" "$task/work/local-example-check"
```

每次用新输出目录。检查器从真实 ASL 读会话种子、首帧 RGB 和第一条驾驶轨迹，并核对官方逐 rollout 指标。历史测试与最新接续见[任务记录](1121-first-baselines/CURRENT_HANDOFF.md)。

## DLC 接入与正式评测

8 卡 DLC 也可以使用同一公共主队列。公共 worker 需声明覆盖全部可见设备的一组八卡：`--gpu-groups '[[0,1,2,3,4,5,6,7]]'`，任务显式申请 `--gpus 8`。修改卡组前排空并确认无在途任务，按新的 HELLO 指纹重新绑定；流程见[计算池手册](../compute-pool/README.md)。NAVSIM 若保持每卡四路推理及总共 32 路 CPU 评分，八卡布局至少需要 64 个 CPU 核；GPU 数量检查、CPU／内存预算及逐场种子需随实际布局核验。[八卡正式评价与复核记录](1210-edge-navsim-llm-only/stage6/records/temp8-navtest03/completed.json)


使用项目虚拟环境时，队列命令以 `/bin/bash` 和任务包内的启动脚本开头，在脚本内按虚拟环境路径执行 Python。计算池会规范化直接传入的绝对路径，虚拟环境的 Python 软链可能被还原为缺少项目依赖的系统解释器。接单验收时核对持久化任务单中的 `argv` 和实际导入的环境。[启动脚本示例](1125-batch3-weight_editing/code/run_pair_worker.sh)

1. 用[公共排队等待器](../dlc-job-monitor/README.md)跟踪实际 JobId。节点可用后核对 worker 的 `HELLO.json` 和当前心跳、镜像、设备、CPU／内存、CPFS 与权重挂载。核验通过再按[DSW-DLC 工作流](../DSW-DLC工作流.md)显式绑定。首批通过 [DLC 探针](1121-first-baselines/code/probe_dlc.py)在已核准容器的内存中登记领取标记。
2. 用 `campaign.py --ranks 16 --first-ready 16 --seed 20261121` 准备真实场景，`queue_batch.py --phase smoke` 提交高优先级任务，`verify_batch.py --require-dlc` 核对 16 个设备和所有输出。每卡驻留一个独立 Runtime 和一套服务，使用各自的端口、CPU 核、输出及运行缓存。场景和纹理按工作进程链接，重复种子可复用已装入的场景。
3. 正式任务用 `queue_batch.py --phase formal --accepted <该模型的 16 卡现场回执>` 提交。用增量提交入口为已下载的场景追加批次。当前节点按整机 16 卡绑定。以模型、固定种子、clip ID 识别成功及在途组合。故障后保留有效回执，提交新批次补缺。[增量提交入口](1121-first-baselines/code/dispatch_ready.py)
4. 通过[公共计算池](../compute-pool/README.md)查看本批进展、填充和占卡累计利用率。记录有效评测吞吐与覆盖，工具采集的占卡均值包含填充。性能比较使用固定输入、种子及评分配置，区分冷启动与稳态。

首批种子固定为 **20261121、20261122、20261123**。Runtime 接收显式 `RolloutSpec.random_seed`，驾驶器按会话种子与推理序号播种。聚合按固定种子对齐三次重复，保留原始 UUID，并列计算 **Scene Score（0–1）** 和 **At-fault Incident Distance（km）**。某个种子没有责任事件时，全种子事故距离汇总可能为 `null`。报表保留官方值、逐种子结果、责任事件和观测里程。[Evaluator 聚合入口](1121-first-baselines/code/aggregate_campaign.py)

复跑时固定软件版本、种子、场景顺序和并发方式，保留实际 ASL。单场景重跑曾在字节相同的 NuRec 渲染请求下出现像素微差，随后在闭环中放大到轨迹差异。比较部署或调度方式时同时核对图像、轨迹和评分。[渲染复现记录](1121-first-baselines/work/performance/concurrency/runs/alpa1121-perf15-density-ab-v1/early-first-render-divergence.json)

1.5 的正式配置采用每卡一套闭环服务。独立双栈可以提高吞吐，同场同种子对照中也观察到轨迹和评分差异。新的并发配置需要使用固定场景先核验评分可比性。[16 卡并发对照](1121-first-baselines/work/performance/concurrency/runs/alpa1121-perf15-density-ab-v1/comparison.json)

### 动作起始 token 的表征

第四阶段使用原 ASL 回放模型输入，每个回合用原 UUID 保存一个 safetensors 文件。`hidden` 是 VLM 最后一次归一化后的 BF16 向量，按规划步、候选、隐藏维度排列。Edge 为六候选 × 2048 维，1.5 为单候选 × 4096 维。用 `timestamp_us`、`inference_seed` 和 `anchor_column` 定位规划请求与生成位置，用 `original_selected`、`replay_selected` 和 `candidate_matches_asl` 对照新旧轨迹。使用向量前检查 `anchor_valid`，未实际前向计算的动作起始 token 对应无效位置。所需权重、相机输入、候选选择及历史评分沿用原回合。[采集实现](1121-first-baselines/code/anchor_replay.py) · [阶段计划](1121-first-baselines/PLAN.md#四驾驶表征采集)

从逐回合索引按 `model`、`clip_id` 和 `seed` 查找缓存，`file` 相对于索引所在目录。可用驾驶器环境里的 `safetensors` 在 CPU 读取 BF16 张量。原回合 ASL 路径随每个文件保存。[逐回合索引](1121-first-baselines/work/representations/cache-index.json) · [缓存验收](doc/work-output/1121-first-baselines/baseline_report.html#representations)

### AlpaSim 单模型闭环评测

使用[团队单模型入口](/mnt/data/alpasim/0.197.0-ppu22/single-eval/README.md)。每节点调用一次 `/mnt/data/alpasim/0.197.0-ppu22/single-eval/run --output "$PWD/edge-eval875"`。默认团队 eval875、原版 Edge 单候选、录制导航和 199 步上限。每卡 6 路闭环、2 个 NuRec 渲染进程、3 份同权重驾驶器，整节点共享队列。输出需为调用者新目录，首次运行含本地编译开销。原有[双模型配对评测](/mnt/data/alpasim/0.197.0-ppu22/paired-eval/README.md)与原生单路命令保留。[任务包](1213-alpasim-single-eval/README.md) · [并发验收与日常选型](doc/work-output/1213-alpasim-single-eval/report.html)

### HUGSIM 闭环

团队现有[两个独立入口](/mnt/data/hugsim/eval-ppu22/README.md)，均用航向修正版。历史对照用 `single`，每卡一路保留 50 ms 时限。离线日常对比用 `fast4`，每卡四路独立常驻、整节点统一补位，去掉计时截断，保留迭代数上限和收敛条件。两者默认使用团队共享 Edge 权重，可显式指定权重或独立驾驶器。[发布复核](1213-hugsim-concurrency/stage3/README.md)记录真实验证范围和依赖。

默认 Edge 权重的四路冷启动还需要足够的主机内存。50 GiB DSW 在加载阶段发生过内存不足终止，单卡冒烟可用单路或缩短清单。大节点的原入口检查和现场数据见[独立性复核](1213-alpasim-single-eval/README.md#发布与复查)。

以下为本项目旧实验入口，继续支持原样复查。

使用小写 `/mnt/data/hugsim` 的兼容场景 YAML、重建场景和车辆资产。仿真使用独立 Python 进程和 HUGSIM 版 gsplat、simple-knn 扩展，驾驶器复用本项目的 PPU 模型环境。地图缓存、Open3D 所需动态库以及配套 Python 依赖放在任务专用运行时。更换基础镜像时重新核对 Python ABI、PPU Torch 和 NumPy，再用需要 HD 地图的场景验收。[源版本与运行时](1121-first-baselines/work/hugsim/runtime/manifest.json)

在第一批任务包根目录使用 `code/hugsim/plans.py dsw --model edge-single --revision <新编号>` 生成 Edge 单候选计划。用 `code/hugsim/run_sim.sh <计划> <独立输出目录>` 运行，再用 `code/hugsim/batch.py verify <计划> <输出目录>` 核验。正式任务由 `code/hugsim/dispatch.py` 依次提交 16 卡验收与正式分片。两套控制器共用仿真和官方评分。逐回合保留轨迹、种子、终止原因及评分。Edge 若有候选用满原推理预算仍缺动作标记，仅补该候选的标记，并记录其是否被选中。[阶段计划](1121-first-baselines/PLAN.md#五hugsim-闭环评测) · [任务入口](1121-first-baselines/code/hugsim/) · [接续记录](1121-first-baselines/CURRENT_HANDOFF.md#第五阶段的-hugsim-闭环)

原 HUGSIM 的 iLQR 带 50 毫秒墙钟限制，CPU 调度会影响截断轮数。复核旧成绩时保留原控制器和并发配置。离线取消时限需单列评测协议，同规则重跑对照。单卡与 16 卡并发测试使用独立常驻驾驶器和仿真进程，节点内按场景动态补位。性能对照分别看持续步速、收尾和整批耗时。参见 [并发与复现验证](doc/work-output/1213-hugsim-concurrency/report.html) 和 [第二阶段工作区实验](1213-hugsim-concurrency/stage2/README.md)。

### NavSafe-∞ 闭环评测

[通用双入口](/mnt/data/NavSafe/eval-3ff667e-ppu22-generic/README.md) · [驱动接口](/mnt/data/NavSafe/eval-3ff667e-ppu22-generic/DRIVER.md) · [本项目适配器](1214-navsafe-official-eval-optimization/external/README.md) · [验收报告](doc/work-output/1214-navsafe-official-eval-optimization/report.html)。从自己的目录通过 `--driver` 接入，权重和选轨都归驱动。加速版默认每卡 4/4/1，新模型先做单路复核。原有 [Edge 专用命令](/mnt/data/NavSafe/eval-3ff667e-ppu22/README.md) 保持兼容。

### NAVSIM 轨迹评测

本项目后续三种子评测统一使用 `20261122`、`20261123`、`20261126`，主种子为 `20261122`。单种子对照使用相同种子的成绩。引用历史评测时标明实际种子。

两模型沿用本项目的 PPU 驾驶环境，从同一批场景的原始相机、位姿和导航生成单候选轨迹。每条轨迹使用自车坐标系的八个 0.5 秒间隔位姿。v1.1 PDMS 和 v2.2 ePDMS 在独立 CPU 进程读取相同预测，各用各自的官方评分代码和指标缓存。NAVHARD 使用 v2.2 两阶段与反应式 IDM。重建评分环境时用两版真实缓存复验反序列化、地图读取和跨帧聚合。[资产与环境绑定](1121-first-baselines/code/navsim/contract.py) · [评分入口](1121-first-baselines/code/navsim/score.py)

2 Edge 的标准四帧测评使用[原生单轨迹入口](1126-edge-single-85/README.md)，每个种子从发布权重直接生成一个动作样本。图像、曝光时间和历史自车位姿校准均有独立配置和回退点。[原生 2 Edge 报告](doc/work-output/1126-edge-single-85/report.html)

1.5 使用[首轮 NAVSIM 适配入口](1126-navsim-adaptation/README.md)。标准输入保留原相机组合，另可使用原始 nuPlan 实拍历史运行 10 Hz 扩展协议。首轮 2 Edge 旧驱动的文本结束兼容逻辑、两种输入协议和分项差异见[传感器与帧率诊断](doc/work-output/1126-navsim-adaptation/report.html)。

复现第一批冻结基线时，在第一批任务包用 `python3 -B code/navsim/dispatch.py` 准备分片，验收后用 `--submit` 登记本池任务。正式 GPU 推理等待对应的 16 卡回执，CPU 评分读取已通过覆盖核验的轨迹。汇总完整切分和三个种子后发布到原报告。按场景 token、模型和种子追溯单条预测及两版评分。[阶段计划](1121-first-baselines/PLAN.md#六navsim-v11-与-v22) · [接续记录](1121-first-baselines/CURRENT_HANDOFF.md#第六阶段的-navsim-评测)

### Waymo WOD-E2E 验证集

Waymo 的原始验证文件放在 `/mnt/data/waymo_open_dataset_end_to_end_camera_v_1_0_0/`。同一车次的图像分散在不同 TFRecord 中，先按官方场景和帧号从多个分片拼齐历史，再按两款模型各自的相机与时间要求取帧。项目专用 CPU 环境负责读数据和使用官方 RFS 评分，DSW 单卡使用现有驾驶环境做原生单候选推理。[数据准备与运行入口](1127-wod-e2e-adaptation/CURRENT_HANDOFF.md)

复验固定样例使用[官方帧号清单](1127-wod-e2e-adaptation/validation-smoke-ids.json)。从模型原始轨迹取未来 0.25～5.00 秒的 20 个二维位置。已验证的图像、逐例分数、格式导出与广角边缘近似见[适配验收报告](doc/work-output/1127-wod-e2e-adaptation/report.html)。

### ReCogDrive 对照环境

官方 2B IL／RL 使用[任务自带环境](1121-first-baselines/recogdrive/prepare-env.sh)和[归档权重哈希](1121-first-baselines/recogdrive/model-sha256.txt)。模型依赖单独固定，AlpaSim gRPC 与几何包按冻结版本只读复用。InternVL 用 BF16 和 eager attention，轨迹头用 FP32 DDIM。适配器输入前视广角 RGB、最近四个 0.5 秒间隔 SE(2) 位姿、对应的速度与加速度及离散路线指令，输出八个 0.5 秒间隔的车体相对位姿。NuRec 车辆与相机配置遵循该测评场景。[驾驶适配](1121-first-baselines/recogdrive/recog_model.py)

单节点 16 PPU 的 VLM 与连续动作专家闭环训练见[团队启动说明](/mnt/data/alpasim/0.197.0-ppu22/alpagym/node16/README.md)和[实测分工报告](doc/work-output/1208-alpagym-node16/report.html)。

多场景、多节点及新的单节点默认配方共用[团队 AlpaGym 入口](/mnt/data/alpasim/0.197.0-ppu22/alpagym/multinode/README.md)。可按场景从 NuRec 或 L3 取图。2 Edge 的整个 VLM 与整个连续动作专家分别通过双节点闭环验收，1.5-10B 通过基础链路验收。分工、吞吐、显存和评分对照见[多节点闭环报告](doc/work-output/1208-alpagym-multinode/report.html)。

三节点异步 GRPO 支持渲染驾驶共卡和分卡。2 Edge 的动作专家和 VLM 分别配有默认占卡方案，原始 1.5-10B 与 L3 六相机通过短闭环验收。[团队异步入口](/mnt/data/alpasim/0.197.0-ppu22/alpagym/async-grpo/README.md) · [充分预热后的吞吐对照](doc/work-output/1209-alpagym-async-grpo/report.html)
