# Alpamayo 2 Edge 冻结骨干与特征提取

标准 NAVSIM 隔离为 TRAIN 85,813、TUNE 17,475、TEST 12,146 场。两套 Edge 骨干均只把当时可见的图像、四帧驾驶历史和导航送入模型。提取器没有动作库输入，也没有读评分缓存。两个变体使用同一套分片、数组格式和验收规则。

## 骨干和观测

| 变体 | 权重和可见训练数据 | NAVSIM 摄像头和时间 | 原生轨迹基线 |
| --- | --- | --- | --- |
| release | NVIDIA `nvidia/Alpamayo2-Edge` revision `f8951d095de3589b3face1dec3f4394c8ecedb38`，BF16 2.651B。发布模型卡确认 Cosmos3-Edge、27 层 SigLIP2 编码器、28 层语言骨干和扩散专家，训练语料及具体上游初始化尚未披露。 | 复用 `v023-stock-rig-motion`。用 F0/L0/R0 重投影成前广角，用 L0/F0/L1、R0/F0/R1 标定左右广角，F0 主点裁 30° 前长焦，后视使用 L2/R2。按实际帧时间选择目标时刻及之前最近的观测，早于四帧范围时复用首帧，按分段车身运动补齐自车历史。 | 历史主种子 TEST 为 78.57 PDMS / 76.64 ePDMS，三种子有效轨迹均值 78.90 / 77.15。原生推理三种子 36,438 次中有一条没有输出。 |
| sft-g2-e004 | 第四批第 2 组联合 SFT，第 4 轮 `checkpoint-5268`。训练权重 SHA-256 `e1019667a2986b6c0e5372ef99dd64d196e1a71f1bc09c7522d3ea69904c40cf`。已有训练精确覆盖当前 TRAIN 的 84,225 场，其余 1,588 场未通过旧训练的 6.4 秒轨迹窗口门。和当前 TUNE、TEST 交集为 0，场景键、录制和帧号失配为 0。 | 按原联合 SFT 配方，三个广角槽直接使用 F0、L0、R0。F0 并非 120° 相机，该输入仅为复现 SFT 训练视野。沿用 F0 主点 30° 前长焦裁剪与 L2/R2 后视。四帧标称时间为 −1.5、−1.0、−0.5、0 秒。分段线性平面运动和偏航四元数 NLERP，前 0.4 秒复用首帧。 | 历史 NAVSIM 定版使用与本项目完全相同的 17,475 场完整 TUNE，88.786 / 88.306。历史同 12,146 场 TEST 主种子 87.062 / 86.821，三种子均值 87.527 / 87.369。其已有完整 TUNE 选模暴露及历史 TEST 分数须保留在方法口径中。 |

原生发布权重的 5,302,442,268 字节 safetensors 分片实算 SHA 与发布清单一致。视觉知识来自前述冻结发布权重与 g2 对同一 TRAIN 的既有联合 SFT。当前任务没有再预训练或修改这些参数。历史 Edge 视觉缓存 `f003-vision` 已验收 75,248 个开发场和 12,146 个 TEST 场，只导出当前 CAM_F0、固定 384×224、视觉投影的六个区域。AlpaSim 回放缓存保存生成时的动作起始位置向量。两者的相机、时间或表示层与这里的 22 帧 VLM 特征均不同。

[发布模型卡与权重清单](../../../Alpamayo/public/models/Alpamayo2-Edge/README.md) · [发布版 v023 任务及全量对照](../../../Alpamayo/1126-edge-single-85/README.md) · [g2 既有训练与输入协议](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/PLAN.md) · [g2 完整选模回执](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/selection/records/complete.json) · [早期六格视觉缓存](../../../Alpamayo/1126-edge-single-85/work/f003-vision/test/ACCEPTED.json)

## 特征内容和训练读取

主张量取自 Cosmos3-Edge 的第 28 层语言骨干之后的最终归一化输出。在原生图像 token 坐标上，以每帧图像的纵向两段、横向三段分别取均值，共 22×6 个 2,048 维 token。保留相机归属、实际或标称观测时差和原生空间网格大小。每个空间格中的 token 已经经过因果 VLM 上下文，路面和前方交通的远近位置仍有二维索引。驾驶历史、导航和动作起点在图像 token 之后。另存提示末端向量 `query`，供可读取自车和路由条件的独立变体使用。发布版末端为原生闭合思考提示的末 token。g2 末端为官方直出模板的 `future_start` 锚点。两者均只跑语言视觉骨干前向。

每块 `OUTPUT/SPLIT/chunk#####` 包含以下 `.npy` 和 `complete.json`。文件可逐块 mmap 访问。`torch.from_numpy(np.array(z, copy=True)).view(torch.bfloat16)` 恢复 BF16 位型。若做视觉消融，不应保留已经融合图像的 `query`。

| 字段 | 形状和数据类型 | 读取规则 |
| --- | --- | --- |
| `token` | `[N]`, `S16` | 标准 NAVSIM 原场景键，适用 TRAIN/TUNE/TEST |
| `index` | `[N]`, `int64` | 现有项目索引，拼接历史和标签须按 token 或已校验的索引映射 |
| `z` | `[N,132,2048]`, `uint16` | BF16 位型，首先索引帧，然后按上左、上中、上右、下左、下中、下右排列 |
| `query` | `[N,2048]`, `uint16` | BF16 位型，包含图像、自车和导航条件 |
| `camera` | `[N,22]`, `uint8` | 原生相机 ID 顺序为 0、1、2、3、5、6，对应 3、5、3、3、3、5 帧 |
| `capture_offset_us` | `[N,22]`, `int32` | 相对当前时刻。保留重复取帧的时间 |
| `grid_hw` | `[N,22,2]`, `uint8` | 每帧经过 2×2 空间合并后的原生 token 网格。DSW 普通侧后视为 7×13，前广角与前长焦为 10×18 |

`plan.json` 带全量计数、骨干及源文件绑定、逐块场景清单及 SHA-256。`complete.json` 绑定计划 SHA、输入分片 SHA、输出数组 SHA、物理设备 UUID 和计时。写完单块在同一目录上原子发布，重试先核对已有块的所有字节与场景序列。解码器可在每块发布后读取。`priority-ready.json` 会在整个跨录制优先面板校验完成后发布，每个 split 的 `complete.json` 会在全量验证后发布。

## 单卡实测与提取入口

DSW 实际物理设备为 PPU-ZW810E，Torch 2.11.0、Transformers 5.17.0。release 的三个暖态真实场中 CPU 图像准备约 1.76–1.87 秒/场，PPU 前向和区域导出约 0.29–0.33 秒/场，峰值已分配 5,555 MiB，保留 5,934 MiB。其 TRAIN、TUNE、TEST 各 7 场通过 6 块文件完整性核对。先写 1 块、重启同 rank 后跳过该块，其余 5 块由两个 rank 正常覆盖。g2 的三个真实 split 各 3 场通过同一读回规则，峰值已分配 10,680 MiB，保留 11,250 MiB。两个骨干都在真实图像上通过替换驾驶历史及路由提示后缀的因果检查，图像位置逐位相同，末端 `query` 发生变化。

正式输入由现有分割清单按每场 token、源日志和帧标记冻结。每组优先面板顺序与既定 `TRAIN.json` / `TUNE.json` 一致，8,192 个 TRAIN（130 个录制）、2,048 个 TUNE（32 个录制）独立成块。全部进程在同一冻结任务表上先领取优先块，后消费同一模型身份的剩余场景。单变体全量 `z` 与 `query` 约 62.9 GB，未含少量元数据。正式运行量按实际并发验收回执估算。

在任务包目录运行。指定已有实验输出目录可接续。

```bash
python3 -B src/edge_backbone/extract.py plan runtime/edge_backbone/release-dsw-example \
  --limit 7 --chunk-size 4
CUDA_VISIBLE_DEVICES=0 bash src/edge_backbone/run.sh run \
  runtime/edge_backbone/release-dsw-example runtime/edge_backbone/release-dsw-example-out \
  --check-causal
python3 -B src/edge_backbone/extract.py verify \
  runtime/edge_backbone/release-dsw-example runtime/edge_backbone/release-dsw-example-out \
  --devices 1
```

两个 16 卡工程门分别用同一批真实的 128 TRAIN / 128 TUNE 比较每卡 1、2、4 个进程。相同骨干的七类输出文件在所有分片与并发配置间逐位一致，每种配置均见 16 个不同物理设备 UUID。表中速率计入观测准备、VLM 前向和分片写出，分母是从最早分片开始到末分片写出的时间。冷启动时间另见原回执。正式入口读取同物理节点的工程门回执，按实际最高速率决定每卡进程数。

| 变体 | 1 进程场/秒 | 2 进程场/秒 | 4 进程场/秒 | 正式每卡进程 | 所用工程窗 CPU 平均核数 | 单进程峰值已分配 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| release | 4.118 | 7.486 | 8.359 | 4 | 45.26 | 5,542 |
| sft-g2-e004 | 8.133 | 13.463 | 12.522 | 2 | 26.75 | 10,654 |

g2 的三条真实 TUNE 场景另经历史 `Agent.item` 独立输入核验。由原图重构的输入各张量以及 `z`、`query` 逐位相同，历史原生 SFT 专家另外各生成了一条完整 8×3 轨迹。

```bash
python3 -B src/edge_backbone/launch.py formal \
  runtime/edge_backbone/release-formal-priority-plans runtime/edge_backbone/release-formal \
  --gate runtime/edge_backbone/release-dlc-gate/gate.json
python3 -B src/edge_backbone/launch.py formal \
  runtime/edge_backbone/sft-g2-formal-priority-plans runtime/edge_backbone/sft-g2-formal \
  --gate runtime/edge_backbone/sft-g2-dlc-gate/gate.json
```

正式 release 和 g2 分别在授权节点 `dlch36bkb1sl1c3u`、`dlc1y655hnd6ohva` 提交。NavHard 的只读观测清单已交叉核对 2,807 份原始元数据、5,912 个场景和 225 对官方映射，并确认每项四帧历史与同一原生索引完全匹配。统一使用 17 字节键可保留 450 个 16 位原场景和 5,462 个 17 位合成场景。NavHard 清单仅作冻结后的提取准备。

[提取器](../src/edge_backbone/extract.py) · [并发运行器](../src/edge_backbone/launch.py) · [发布版 DSW 因果与吞吐](../runtime/edge_backbone/probe.log) · [发布版 DSW 分片](../runtime/edge_backbone/dsw-output/) · [g2 DSW 原入口一致性](../runtime/edge_backbone/g2-native-parity.log) · [release 16 卡验收](../runtime/edge_backbone/release-dlc-gate/gate.json) · [g2 16 卡验收](../runtime/edge_backbone/sft-g2-dlc-gate/gate.json) · [release 正式提交](../records/edge-cluster/tasks/c4-1202-edge-release-features-formal-v1.json) · [g2 正式提交](../records/edge-cluster/tasks/c4-1202-edge-g2-features-formal-v1.json) · [NavHard 无损身份回执](../runtime/edge_backbone/navhard-observation-index/complete.json)

## g2 节点的优先面板交接

等 release 和 g2 的两份优先面板各完成 8,192 个 TRAIN、2,048 个 TUNE，且学生 `c4-edge-1204-student-pack-v1` 已验收，才允许调度本节点训练。release 的 `c4-1202-edge-release-features-formal-v1` 保持独立运行。交接针对 g2 的 `c4-1202-edge-g2-features-formal-v1`。已在该节点通过一条只读控制任务，核对公共池登记的进程启动身份与实际单个 launcher、32 个同任务子进程。执行交接时再次核对该身份，检查优先块回执与学生登记，并用 Linux pidfd 给一个已明确识别的子进程发送精确退出信号。现有 launcher 回收其余本任务子进程，旧队列以非零退出释放设备。科学回执将其记录为受控部分完成，列出已发布分片数、场景数和回执 SHA。

04:13 UTC 实际在 g2 节点完成交接。旧任务保留 445 个 TRAIN 块，共 28,480 场，以及 32 个 TUNE 块，共 2,048 场。交接前后的逐块回执 SHA 一致。旧队列状态 `FAILED` 由定向退出引起，科学状态为 `accepted-controlled-partial-completion`。首次控制因校验使用了错误的学生队列组，在发送信号前退出。更正后按学生实际任务 ID、训练入口、16 卡分配、预打包依赖和指定节点做身份核验，采用 v2 交接及续算任务。

学生 GPU 任务 `c4-edge-1204-student-design-v1` 完成、训练网格科学回执通过后，`c4-1202-edge-g2-features-resume-v2` 在同节点使用相同计划和输出根续算。续算优先覆盖剩余 TRAIN，再覆盖 NAVTEST。已发布块按原 SHA 全量核验并跳过，监督实验中途退出的临时目录不算已提交。最终核对 85,813/17,475/12,146 场和所有交接前完整块的原始 SHA。NavHard 用独立的无损场景键，按冻结后任务调度。

[定向交接程序](../src/edge_backbone/g2_handoff.py) · [实机归属只读回执](../runtime/edge_backbone/g2-handoff/ownership-probe.json) · [release 优先面板](../runtime/edge_backbone/release-formal/priority-ready.json) · [g2 优先面板](../runtime/edge_backbone/sft-g2-formal/priority-ready.json) · [受控部分完成回执](../runtime/edge_backbone/g2-handoff/partial-completion.json) · [受控交接任务](../records/edge-cluster/tasks/c4-1202-edge-g2-feature-handoff-v2.json) · [g2 续算任务](../records/edge-cluster/tasks/c4-1202-edge-g2-features-resume-v2.json)

学生训练结束后，`resume-v2` 实际领取并续算。04:25 UTC 的第二次受控检查点为 World4Scorer 的短窗释放 G2 节点，共保留 637 个 TRAIN 块、40,768 场，以及 32 个 TUNE 块、2,048 场。关停前后原分片回执一致。尚未领用的长任务 `resume-v3` 原定义经内容 SHA 核对后存档，由四个正常退出的分阶段任务接续。分阶段任务使用同一计划和同一输出根，每卡 2 进程，每进程最多新增 12 块，再核对新增块数及所有已提交回执。观察到每进程余 34–37 块，前三阶段为中等计算窗，末阶段处理余块和全量 SHA 验收。独立 TRAIN 验收在全部 85,813 场发布并重新校验后同步生成 `train-ready.json`，可用于启动下游准备。

[第二次检查点](../runtime/edge-world-teacher/exports/world-gpu-window/partial-completion.json) · [未领取任务存档](../runtime/edge-world-teacher/exports/world-gpu-window/staged-supersession.json) · [分阶段入口](../src/edge_backbone/stages.py) · [精确全量 TRAIN 验收入口](../src/edge_backbone/train_acceptance.py)

第 1 阶段于 04:47:59 UTC 正常结束，耗时 1,154.83 秒，新增 384 块、24,576 场 TRAIN，累计 65,344 场 TRAIN 和 2,048 场 TUNE。多候选学生的正确作者选择版本 `c4-edge-1204-proposal-fit16-r2` 随即按较高优先级领取同一节点。[第 1 阶段实机接受](../runtime/edge_backbone/g2-stages/stage-01.json)

第 2 阶段于 05:35:37 UTC 正常退出，耗时 1,176.41 秒，新增 20,469 场 TRAIN 与 4,096 场 NAVTEST。随后对完整 TRAIN 的 85,813 场、1,341 个块、16 枚物理设备独立复验通过，并发布下游完整训练所需的回执。[第 2 阶段实机接受](../runtime/edge_backbone/g2-stages/stage-02.json) · [g2 独立 TRAIN 回执](../runtime/edge_backbone/sft-g2-formal/train-ready.json)

第 3 阶段写完余下 NAVTEST 后，于 06:02 UTC 独立验收全部 12,146 场、190 个块，逐文件 SHA、场景身份和 16 枚物理设备覆盖均通过。[g2 独立 NAVTEST 回执](../runtime/edge_backbone/sft-g2-formal/TEST/complete.json)

第 4 阶段正常退出并完成全量复验，G2 三个标准划分分别接受 TRAIN 85,813、TUNE 17,475 与 NAVTEST 12,146 场，均对应 16 枚物理设备。[G2 第 4 段回执](../runtime/edge_backbone/g2-stages/stage-04.json) · [G2 TUNE 完整回执](../runtime/edge_backbone/sft-g2-formal/TUNE/complete.json)

## NavHard 因果特征准备

完整 5,912 个 `token` 和原全局 `index` 与项目 `corpus-lossless/NAVHARD` 逐场完全一致。DSW 在同一物理 PPU 对 release 和 g2 各导出四个正式源观测，含一个原录制场和三个 17 字节合成键，并分别通过改变驾驶提示后缀的因果检查。实际联机的输入格式保留 17 字节键。正式提取在 G2 第 1 阶段自然退出后，沿用已验每卡 4 个 release 进程与 2 个 g2 进程，两个任务均绑定同一 G2 节点并分别核验 16 个物理 UUID 和 DSW 的输入前向数组。release 现有标准 NAVSIM 正式任务仍在另一节点运行。

输出根为 `runtime/edge_backbone/{release,sft-g2}-navhard/NAVHARD`，各块仍含同名字段和逐文件 SHA，`token.npy` 是 `S17`，不改变 `index.npy` 的编号。提取计划仅引用相机、实际历史观测及其身份。正式学生轨迹生成与原生评分等待代表与配置完整冻结。

发布版 NavHard 于 05:10 UTC 接受 5,912 场、247 块，耗时 585.61 秒。16 枚物理设备的实际视觉数组与 DSW 逐位一致。首次在 G2 节点加载发布版期间，进程曾在共享盘读取 JPEG 页面时等待，最终完整产出。发布版 TRAIN 的独立 85,813 场接受回执已发布。[发布版 NavHard 完整回执](../runtime/edge_backbone/release-navhard/NAVHARD/complete.json) · [发布版独立 TRAIN 回执](../runtime/edge_backbone/release-formal/train-ready.json)

g2 NavHard 随后也接受 5,912 场、247 块，耗时 334.09 秒，16 卡工程门与 DSW 的每项输出逐位一致。两个完整回执均确认场景键和索引未改变。[g2 NavHard 完整回执](../runtime/edge_backbone/sft-g2-navhard/NAVHARD/complete.json)

发布版标准三划分已完成正式 16 卡抽取和各 split 全量逐文件验收。TRAIN 为 85,813 场，TUNE 为 17,475 场，NAVTEST 为 12,146 场。[发布版 TRAIN](../runtime/edge_backbone/release-formal/TRAIN/complete.json) · [发布版 TUNE](../runtime/edge_backbone/release-formal/TUNE/complete.json) · [发布版 NAVTEST](../runtime/edge_backbone/release-formal/TEST/complete.json)

已在 DSW 的两个标准 NAVSIM 录制中用同 24 场交替验证有界 JPEG 解码缓存。发布版扩大原解码缓存后仍为 288 次解码，四轮准备时间中位无实质改善。g2 将解码次数从 384 降至 164，中位准备时间从 25.80 秒降至 22.63 秒，抽查的完整模型输入张量和输出数组均逐位一致。这是暖态单卡测量，现场各阶段仍使用原冻结入口。[发布版实测](../runtime/edge_backbone/jpeg-io-probe/release.json) · [g2 实测](../runtime/edge_backbone/jpeg-io-probe/sft-g2.json)

[无损源观测验收](../runtime/edge_backbone/navhard-observation-index/complete.json) · [DSW 发布版实测](../runtime/edge_backbone/navhard-dsw-reference/release.log) · [DSW g2 实测](../runtime/edge_backbone/navhard-dsw-reference/sft-g2.log) · [发布版正式 NavHard 任务](../records/edge-cluster/tasks/c4-1202-edge-release-navhard-features-v1.json) · [g2 正式 NavHard 任务](../records/edge-cluster/tasks/c4-1202-edge-sft-g2-navhard-features-v1.json)
