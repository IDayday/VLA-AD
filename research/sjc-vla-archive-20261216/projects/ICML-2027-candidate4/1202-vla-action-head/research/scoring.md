# 轨迹评分与训练监督

[本项目评分入口](../src/score_navsim.sh)接收单策略、单次运行的一份 JSON。每个键是场景 token，每个值是 `[8,3]` 的自车当前后轴相对位姿 `x, y, yaw`，单位为米和弧度，时刻依次为 `0.5, 1.0, …, 4.0` 秒。每个种子分别写预测文件并分别评分。正式评分默认要求切分中的全部 token，每个 token 恰好一次。冻结 TRAIN 为 85,813 场景，TUNE 为 17,475 场景，NAVTEST 为 12,146 场景，NavHard 为 225 组、5,912 场景。按冻结 TUNE 选模，模型冻结后才进行 NAVTEST 和 NavHard 正式评测。[场景绑定](/mnt/workspace/Qwen-Drive/1126-batch1-baseline/resources/nav-scoring.json) · [NavHard 分组](/mnt/workspace/Qwen-Drive/1126-batch1-baseline/resources/navhard-mapping.json)

```bash
src/score_navsim.sh --protocol v1 --split TUNE \
  --predictions results/example/tune-plans.json --output results/example/tune-v1 --workers 24

src/score_navsim.sh --protocol v2 --split TUNE \
  --predictions results/example/tune-plans.json --output results/example/tune-v2 --workers 24

src/score_navsim.sh --protocol navhard --split NAVHARD \
  --predictions results/example/navhard-plans.json --output results/example/navhard --workers 24
```

| 协议 | 评测器与缓存 | 主值 |
| --- | --- | --- |
| `v1` | DriveExpert 源 `1493deda247107efe076b9294863a6753391298a` 内的冻结 NAVSIM v1.1，同版缓存，原生 10 Hz 跟踪仿真 | 逐场景 PDMS 均值 |
| `v2` | NAVSIM v2.2 `359c7f72304bfa8273e754224a213d3751bd2340`，同版缓存，log replay 非反应交通，官方 human penalty filter | 逐场景 ePDMS 均值，包括同日志相邻原始场景的 extended comfort。无配对场景移除该项及该项权重 |
| `navhard` | 同版两阶段缓存、官方 reactive IDM、human penalty filter、两阶段相邻场景与分支 endpoint weighting | 官方两阶段组内乘积及组间均值，另附 stage 1 和 stage 2 |

v1 按绑定中的 `cache_v1` 访问已有 TRAIN/TUNE `metric_cache_train` 和 TEST `metric_cache`。v2 按 `cache_v2` 访问 `metric_cache_v2` 或 NavHard 专用 `metric_cache_navhard_v2`。两版均将 2 Hz 提交轨迹交给各自原生评测器。v2 单阶段沿用已通过 12,146 场景×10 组既有等价复核的批量 extended comfort 实现，本项目也用两组真实相邻场景直接与官方原函数对照。NavHard 由官方聚合器计算加权两阶段结果。输出 `summary.json` 中的 `value` 为 0–100，`per-scene.csv.gz` 各分项为 0–1，v2 的 `pdm_score` 是聚合前原生值。并行仿真完毕后一次性聚合整份预测文件。`--smoke` 允许诊断子集，NavHard 子集仍须提交完整组。缓存缺失、重复 token、切分外 token、位姿不合格或组覆盖不全均直接报错。输出目录需位于任务包内且首次使用。[官方版本说明](https://github.com/autonomousvision/navsim) · [上游评测封装](/mnt/workspace/Alpamayo/1121-first-baselines/code/navsim_r2/score.py) · [批量 EC 全量对照](/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/FAST_EC_GATE.json) · [本项目相邻场景对照](../records/score-parity-v2.json) · [异常输入回执](../records/score-invalid-inputs.json)

CPU 冒烟对 TRAIN 和 TUNE 各选取一对首个可用日志内的相邻场景，使用最近两帧速度直线外推。v1、v2 均返回两条有效结果，每个 v2 子集得到一次有效 EC，与官方单阶段聚合器的 `score`、EC、`pdm_score` 最大差均为 0。NavHard 用固定 5 m/s 直线轨迹通过一组 12 场景的真实仿真，输出组分、stage 1 和 stage 2，整组在此轨迹下触发交通灯约束，满组成绩为 0。环境有 `requests` 依赖版本提醒，NavHard 的 nuPlan 地图代码出现整数转换警告，五次运行均完成。上述记录用来验证评分链路和单位。[TRAIN v1](../records/score-smoke-v1-train/summary.json) · [TUNE v1](../records/score-smoke-v1-tune/summary.json) · [TRAIN v2](../records/score-smoke-v2-train/summary.json) · [TUNE v2](../records/score-smoke-v2-tune/summary.json) · [NavHard CPU](../records/score-smoke-navhard-navhard/summary.json)

## 固定动作的现成训练标签

**DriveSuprim 的 8,192 条固定轨迹及原生步长标签可本地直接读取。** `/mnt/zhangt_workspace/ddp_drs_assets/drivesuprim/test_8192_kmeans.npy` 是 `[8192,40,3]` 的 float32 词表，和作者仓库的同名文件 SHA256 一致。作者发布的 15,273,760,999 字节原始 `navtrain.pkl` 含每条轨迹的 8 个分项及 `pdm_score`，以 float16 储存。已有 `static_scores_navtrain_sharded/train/{token}.npz` 将 8 个分项拆为每场景一文件并转存为 float32。逐文件名核对得到 TRAIN 85,813、TUNE 17,475、TEST 0、NAVHARD 0。原始 pickle 首场景的全部 8 个分项已与对应 NPZ 精确核对，即每列 8,192 值无差异。[词表与覆盖验收](../manifests/score-drivesuprim.json) · [原件对照](../records/score-drivesuprim-shard-parity.json) · [作者发布说明](https://github.com/William-Yao-2000/DriveSuprim/blob/main/docs/score_generation.md)

```python
import numpy as np
from score_training_labels import DriveSuprimLabels

release = DriveSuprimLabels(split="TRAIN")
ids = np.array([0, 18, 193])
native_commands = release.poses_10hz[ids]  # [3, 40, 3]
submitted_commands = release.poses_2hz[ids]  # [3, 8, 3]
labels = release.targets(train_token, ids)  # [3, 8] in release.metric_names order
```

训练标签按作者词表 ID 解释。压缩词表只能使用原始 ID 的子集，连续化或新聚类的轨迹需重新评分。`poses_2hz` 取原轨迹第 5、10、…、40 帧，保留轨迹 ID，而提交给正式评测器后会从 2 Hz 重新插值。Hugging Face 的历史记录把 `navtrain.pkl` 的上传定位到 2025-11-30 提交 `4246100`。公开说明提供当前的分数生成命令与发布文件链接，发布文件与本地拆分成果的首场景也已逐列核对。发布元数据暂无法绑定实际生成该缓存的源码提交、运行配置或时间步，因此发布缓存的进度归一化和过滤语义仍待确认。词表拟合所用 token 也缺可追溯清单。要求词表拟合全流程使用固定 TRAIN 的对照，直接使用本项目独立生成的动作库。[标签读取代码](../src/score_training_labels.py) · [作者发布历史](https://huggingface.co/alkaid-2000/DriveSuprim/commits/main/traj_pdm_v2) · [作者生成说明](https://github.com/William-Yao-2000/DriveSuprim/blob/main/docs/score_generation.md)

`label_proxy` 是本项目根据发布的 8 个分项定义的训练目标 `NC × DAC × DDC × TLC × (5 EP + 5 TTC + 2 LK + 2 HC) / 14`。四个乘积项涉及碰撞、可行驶区域、行驶方向和交通灯，TTC 进入加权均值。代理与原始 pickle 首场景的 `pdm_score` 最大差为 0.14317，实测对照体现了两者的数值边界。另一方面，公开代码 `933132c` 和 `80fe792` 的批量函数均将场景内整批门控后最大进度作为归一化分母，并在构造原始分项后运行 human penalty filter。这仅描述已核对的源码。[代理与原始 scalar 对照](../records/score-drivesuprim-proxy.json) · [公开代码快照](https://github.com/William-Yao-2000/DriveSuprim/tree/80fe792d7654a596d92e20d030d1650f6f605c02)

将完整词表保留 2 Hz 节点，再按位置和周期航向线性插值回 10 Hz 后，327,680 个位置的 XY 误差 P95 为 0.03880 m，最大 0.09207 m，最大航向误差 0.01483 rad。另在 3 个 TRAIN 场景各取 32 个同号动作做 v2.2 独立重评。DriveSuprim 发布标签的 EP 有 31/96 超过 0.0005 差，DDC 有 8/96 超过 0.0005，其余 6 项逐值相等。发布分项的复合代理相对 v2.2 `score_no_ec` 的平均绝对误差为 0.00909，最大 0.85714。[词表几何往返](../records/score-drivesuprim-roundtrip.json) · [分项与官方 v2.2 对照](../records/score-drivesuprim-native-v2-comparison.json)

全量训练读取使用 [分块打包](../src/score_pack.py)。命令默认打包固定 TRAIN 和 TUNE 的完整分项，共约 13.54 GB，块内按 token 排列。每块原子提交数据及回执，记录源 NPZ 的逐文件 SHA256。最后发布 `complete.json`，相同源与参数可安全续跑。打包访问原始分项并检查每个值均可无损转回源 float16 表示。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B src/score_pack.py --output results/drivesuprim-pack --workers 32 --block-size 128
```

```python
from score_pack import PackedDriveSuprim, label_proxy

pack = PackedDriveSuprim("results/drivesuprim-pack")
train_tokens = pack.tokens[:pack.split_rows["TRAIN"]]
target = pack.targets(str(train_tokens[0]), [0, 18, 193])
score_proxy = label_proxy(target)
```

CPU 冒烟在两切分各取 5 个 token，655,360 个值逐项与源值相等，验证了按 token、行、动作索引随机读、输入与输出哈希以及冒烟包拒绝按正式包读取。[小样本验收](../records/score-pack-smoke-acceptance.json)

**DA-WAM 发布相同词表的 v1 训练标签。** 发布说明记录轨迹先从同一原始 SHA256 的 10 Hz 文件取成 8 个航点，再调用 Drive-JEPA 派生训练评分器。压缩包包含 103,288 个 `[8192,6]` float16 数组，分项为 NC、DAC、EP、TTC、comfort 和作者 final。打包入口顺序读取 tar 成员并保留原值，在输出最终回执前核对整包哈希、内置发布索引、逐文件路径/大小/哈希、TRAIN/TUNE 覆盖和共同动作词表。结果是 `TRAIN.npy`、`TUNE.npy` 及与 v2 相同顺序的 `tokens.npy`，`PackedDawamV1.targets(token, ids)` 按动作定位。可选 `--v2-index` 对当前两份索引直接核对。DSW 前缀抽查覆盖两切分各 3 个真实数组，共 294,912 值。完整官方内置清单须随全归档读取验收。[DA-WAM 发布说明](https://huggingface.co/Ruiguo1/DA-WAM/blob/main/README.md) · [作者标签计算](https://github.com/LeapWM/da-wam/blob/main/navsim_v1/scripts/training/precompute_anchor_scores_v1.py) · [真实数组抽查](../records/score-dawam-probe/acceptance.json)

另取归档三个 TRAIN 场景，每场 32 个原词表动作，用 2 Hz 原轨迹调用 NAVSIM v1.1 逐轨评测。NC、DAC、TTC、comfort 精确一致，EP 最大差 0.00024220，作者 final 与官方分最大差 0.00024355，均在 0.0005 内。该抽样支持将作者原值用于训练，仍按完整独立评分评估训练出的策略。[发布标签对照](../records/score-dawam-official-comparison.json)

全量 v1 归档和 v2 分块均已打包，两个 token 索引的 SHA256 逐字节一致。全量回执记录 v1 核验了 103,288 个原始成员，v2 打包了 808 块，限定 TRAIN 85,813 和 TUNE 17,475 场景。各切分再抽 3 行核对 v2 分项与解包原件逐项相等，v1 同 token 可直接读 `[8192,6]`。[两版全量索引和抽查](../records/score-external-alignment.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B src/score_v1_pack.py --archive runtime/dawam-v1/anchors.tar.gz \
  --output results/dawam-v1-pack --v2-index results/drivesuprim-pack/tokens.npy
```

## 自定义 8 步动作监督

[批量候选评分](../src/score_candidates.py)在冻结 TRAIN 或 TUNE 读取用户提供的 2 Hz 轨迹。可提交 NPZ 的 `tokens[N]`、`candidate_ids[N,M]` 与 `poses[N,M,8,3]`；固定库可单独传 `--bank`，其中 `poses[B,8,3]` 由 `candidate_ids` 索引。JSON 支持 `{token:{candidate_id:[8,3]}}`，同一文件各场景的候选数一致。结果按原输入顺序保存 `tokens.npy`、`candidate_ids.npy`、`metrics.npy[N,M,D]`，分项顺序在 `complete.json.metric_names`。

批量和回放均使用冻结评测器的插值、LQR ＋ bicycle simulation 和原生分项计算。每条动作自己的 progress 分母由该动作和同场景 PDM 参考两条轨迹的门控进度决定。v1 的 progress 分子同样受门控，低进度情况下门控为零的动作 progress 为零。v2 的 progress 分子使用未门控进度并裁到 `[0,1]`，低进度情况下置为 1。v2 场景的 human penalty filter 按官方调用计算，记录其前的 `pdm_score` 及应用后去除 EC 的 `score_no_ec`。跨场景 EC 需要部署模型在对应相邻场景的预测，正式评价继续用 `score_navsim.sh`。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B src/score_candidates.py --protocol v2 --split TRAIN \
  --input records/score-candidate-fixtures/train-bank-menus.npz \
  --bank records/score-candidate-fixtures/train-bank.npz \
  --output results/candidate-scores --workers 4 --batch-size 64 --verify-per-scene 2
```

DSW CPU 在停止、直行、左转、右转各 1 个场景上测试 16 个候选。每协议逐条复核 64 条轨迹，包含 NC、DAC、TTC 等出现零分的候选。两版全部分项、v1 总分和 v2 两个总分最大差均为 0。以每批最多 5 个动作计算，v1 批量仿真及评分用时 0.957 worker-s，单例方式 2.143 worker-s；v2 对应 1.695 和 6.439 worker-s。该测量排除了缓存加载、环境启动及输出写入。[四类场景定义](../records/score-candidate-fixtures/situations.json) · [v1 原生对照](../records/score-candidate-probe-v1/complete.json) · [v2 原生对照](../records/score-candidate-probe-v2/complete.json)

同四场景另用独立 NPZ 菜单测试每场 64 个动作，v2 共 256 次逐轨复核差异仍为 0，批量评分 3.881 worker-s，逐轨 27.237 worker-s。额外选取一场训练样本测到 human penalty filter 的 lane keeping 触发，11 个动作中有 5 个动作过滤后分数改变，`score_no_ec` 与官方原聚合器最大差 0。[64 动作批量对照](../records/score-candidate-probe-v2-bank64/complete.json) · [human penalty filter 对照](../records/score-candidate-official-v2-no-ec.json)

## 独立 TRAIN 动作库和两版监督

`score_clean.py` 从冻结 TRAIN 的历史真实专家轨迹按原始录制会话均衡抽样。用 `MiniBatchKMeans` 聚类 256 个动作，嵌入由八步的米制 `x,y` 与 3 米权重的周期航向组成。每个聚类保存最靠近质心的一条真实且互异的轨迹，沿用原始 2 Hz 八步。输出保留训练来源 token、动作对应的已知历史状态、拟合行号及 SHA，固定种子 270417，实际 scikit-learn 版本见准备回执。

TRAIN 以导航命令相同、历史动力学最近、原始录制会话不同且场景端点不复用创建 2,048 对。每对的两个场景共用 64 条相同动作，依次为最小化两端最差运动学名次的 32 条、几何最远优先的 16 条，以及训练专家两端各 8 条近邻。TUNE 512 个场景按录制会话均衡取样，用 32 条历史运动学近邻、16 条几何覆盖及 16 条额外历史运动学近邻。TUNE 代码只读状态文件，菜单输入和保存的数据都不含未来 GT。选择动作与模型预测之间的覆盖差异需和真实独立评价一起解释。

重复动作控制在四条不同录制的两个原始 TRAIN 对上找四个可共享动作，同四格可重组为错配场景对。各动作在不同批次大小和顺序下重评分。TUNE 用四个过往候选重复评分。两协议分别核对分块菜单、输入哈希、分项和重复动作等价，再将 `v1-TRAIN.npy`、`v2-TRAIN.npy` 和 TUNE 同名产出按主菜单固定行序保存。正式分片同批使用 10 核，共六个，`00` 附加同切分控制。[训练菜单构建](../src/score_clean.py) · [评分分片入口](../src/score_clean_run.sh) · [汇总与验收](../src/score_clean_check.py)

正式输入已冻结，拟合使用 16,088 个 TRAIN 场景，覆盖全部 130 个 TRAIN 录制会话。2,048 对场景的速度差 P95 为 0.277 m/s，历史转速差 P95 为 0.02556 rad/s。TUNE 覆盖 32 个独立录制会话，菜单无专家邻域条目。另用 24 个 TRAIN 与 8 个 TUNE 场景的真实小样本跑通整个生成和汇总链路。两版各有 2,048 条主标签和 112 条重复标签，176 次逐轨核验的各分项最大差均为 0。[正式冻结菜单](../manifests/score-clean-4096-512/complete.json) · [小样本全流程回执](../records/score-clean-checked-smoke/complete.json)

正式 DLC 已汇总两版各 294,912 条主标签及 192 条重复动作。每协议 9,408 次独立逐轨核验与 192 次重复动作核验的最大分项误差均为 0。结果按冻结菜单行序，可按 `complete.json.cohorts[协议-切分].metric_names` 读总分与分项。[全量 clean 标签验收](../results/clean-labels/complete.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B src/score_clean.py --output manifests/score-clean-4096-512

src/score_clean_run.sh v1 TRAIN 00 manifests/score-clean-4096-512 results/clean-scores 10
src/score_clean_run.sh v1 TRAIN 01 manifests/score-clean-4096-512 results/clean-scores 10
src/score_clean_run.sh v1 TUNE 00 manifests/score-clean-4096-512 results/clean-scores 10
src/score_clean_run.sh v2 TRAIN 00 manifests/score-clean-4096-512 results/clean-scores 10
src/score_clean_run.sh v2 TRAIN 01 manifests/score-clean-4096-512 results/clean-scores 10
src/score_clean_run.sh v2 TUNE 00 manifests/score-clean-4096-512 results/clean-scores 10

python3 -B src/score_clean_check.py --input manifests/score-clean-4096-512 \
  --scores results/clean-scores --output results/clean-labels
```

## 同一场景的多模型评测

`score_policies.sh` 接收多份单模型 JSON，并严格核对模型预测覆盖。缺省使用完整切分。`--panel` 可指定 TUNE 的固定 token 列表，支持文本、JSON 列表或含 `tokens` 的 NPZ。各模型可传面板预测，或传完整 TUNE 预测以在入口提取同一面板。v2 的 EC 仅按参评场景中的相邻原始场景计算。底层每场读取和解压一次缓存，v1/v2 共用原生批量跟踪仿真，各动作独立使用 singleton 进度分母。v2 将每个模型各自的 `states.npy` 与 `per-scene.csv.gz` 保存，行序等同公用 `tokens.npy`。

NavHard 在同场读取一次压缩缓存后，分别初始化各模型的场景对象并运行官方 reactive IDM。每个模型只使用自己的 rollout、第一阶段结束位置及第二阶段起点计算对应分支权重，独立生成主分和阶段分。烟测仍要求选定组覆盖全部场景。

```bash
src/score_policies.sh --protocol v2 --split TUNE \
  --panel records/score-policy-fixtures/tune-panel.npz \
  --predictions control=records/score-policy-fixtures/tune_base.json \
  --predictions intervention=records/score-policy-fixtures/tune_alt.json \
  --output results/tune-panel-policies --workers 24
```

两模型的 TUNE 邻接样本分别获得 EC 100 和 0，两版逐场分项和汇总与单模型官方入口的最大差为 0。将同两场扩展到 16 个模型后，32 条独立逐轨核对的 v2 分项差仍为 0，抽三个模型的落盘 rollout 与原生逐轨输出逐元素一致。评分用时从 4.128 worker-s 降到 1.132 worker-s，读取保持两次。该测速来自两个真实场景的冒烟。NavHard 使用一整个含 12 场景的组，复核逐场分项、阶段分、最终分和模型独立的分支权重。选择有权重区别的诊断动作后，两个模型的分支权重最大相差 0.73846，各自与单模型官方入口的最大差为 0。[完整多模型对照](../records/score-policy-parity.json) · [16 模型逐轨核对](../records/score-policy-v2-sixteen/complete.json) · [落盘 rollout 核对](../records/score-policy-rollouts-parity-v2.json)

## 其他候选与评分证据

| 资产 | 覆盖与接口 | 使用范围 |
| --- | --- | --- |
| DrivoR navtrain export | 104 个 NPZ，逐 token 与 103,288 个 navtrain 场景一致。`proposals[N,64,8,3]` 是 float16，另有 `proposal_scores[N,64]`、`selected_indices[N]`、`selected_trajectories[N,8,3]` | 每场景由 DrivoR 动态生成的候选，`proposal_scores` 是存在负值的模型评分。相同候选上的 `risk_anchors_v2` 有跟踪 rollout、有效掩码和风险事件标签 |
| DriveVLA-M0 scorer audit | `cache/train/shard-*.npz` 提供 8,192 个历史 train 场景的 `trajectories[N,64,8,3]`、`factor_labels[N,64,6]` 和 `score_labels[N,64]`，与本项目 TRAIN 交集 6,935，TUNE 交集 1,257 | 产生这些轨迹的旧策略和旧版 PDM 训练打分器成对提供监督。使用时应按本项目 token 过滤，保留场景内候选身份，适用于动态候选对照 |
| DriveWorld-VLA 256 anchors | 本地存在 `trajectory_anchors_256.npy`，`formatted_pdm_score_256.npy` 实读为空字典 | 可用轨迹动作，训练评分需要重新生成 |
| DriveTransformer | ICLR 2025 官方公开仓库为 Bench2Drive 实现 | 本次没有找到与 NAVSIM token 对齐的训练资产 |

[DrivoR 导出](/mnt/yehr_workspace/DrivoR/navsim/exp/drivor_navtrain_proposals64/manifest.json) · [DrivoR 风险标注](/mnt/yehr_workspace/DrivoR/navsim/exp/drivor_navtrain_risk_anchors_v2/manifest.json) · [DriveVLA-M0 候选标签生成](/mnt/zhangt_workspace/project/DriveVLA-M0/research/scorer_ranking_v2/cache_base_candidates.py) · [DriveVLA-M0 冻结分割](/mnt/zhangt_workspace/ddp_drs_assets/drivevla_m0/outputs/scorer_ranking_v2/frozen-spatial-audit-9216-scaled-broad-v2/cache/split_manifest.json) · [DriveTransformer 官方仓库](https://github.com/Thinklab-SJTU/DriveTransformer)
