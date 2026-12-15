# Qwen-Drive 在线推理与 NAVSIM v1.1 重打分

`src/qwen_runtime.py` 可以对同一条真实驾驶输入运行一次原生贪心驾驶文本生成，把同一份闭合 assistant KV cache 复用给 IL 和 RL 动作头，再按独立的动作噪声矩阵生成候选。评分进程读取该场景的 v1.1 metric cache，对每条候选分别跑官方模拟和打分，输出输入身份、采样种子、轨迹和逐项 PDMS。

## 固定运行环境

| 项目 | 当前读取版本 |
| --- | --- |
| 模型 | `Qwen/Qwen-Drive-1.0-4B`，发布 revision `28484089a7cc8c335cf5089fb0745cf7c49b6eaa` |
| 权重目录 | `/mnt/workspace/Qwen-Drive/weights/Qwen-Drive-1.0-4B/`，底座 `model.safetensors`；IL 为 `planner-sft/`，RL 为 `planner-rl/`。版本和各 LFS SHA-256 见同目录 `manifest.json` |
| 模型代码 | `1125-qwen_drive_integration/vendor/Qwen-Drive-1.0`，commit `28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0`。复用 `1126-batch1-baseline/code/{nav_input,audit}.py` |
| DSW Python | `/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/bin/python`，Python 3.12.3、Torch 2.8.0 CUDA ABI 12.9、Transformers 5.14.0、NumPy 1.26.4。模型按 BF16 和 SDPA 加载 |
| 评分器 | `Qwen-Drive/1126-batch1-baseline/code/nav_run.py::scoring_runtime(1)` → `Alpamayo/1121-first-baselines/code/navsim/score.py` → `ReCogDrive/1015-query_fp32_baseline/runtime/navsim`。官方配置及源码身份见 `ReCogDrive/1015-query_fp32_baseline/inputs/binding.json`，`metric_source_hash` 为 `4fbeed537fb7b7fa11f05659e2b9c94a98b3a493569049d575908584d1f1d3df` |

从本任务包调用 `bash src/qwen_run.sh ...`。它沿用 Qwen 已安装的 Python，离线读取权重，把临时文件和运行缓存落在本任务包的 `tmp/qwen/` 和 `env/qwen-cache/`，关闭 Python 字节码写入。启动回执记输入清单与执行源码 SHA-256。

## 真实场景与留出

`Qwen-Drive/1126-batch1-baseline/resources/nav-queries.json` 给出 query ID、场景 token、原始 log pickle、相机根目录和当前帧 index。`nav-scoring.json` 按官方划分提供 metric cache 绑定。NAVSIM v1.1 TRAIN 有 85,813 场景、1,008 个 log，TUNE 有 17,475 场景、184 个 log，TEST 有 12,146 场景、136 个 log。TRAIN 和 TUNE 原始输入取自团队 `trainval_navsim_logs/trainval` 和 `trainval_sensor_blobs/trainval`。每个场景读取三相机各四张已发布历史帧、历史自车运动与导航指令。

`src/qwen_cohort.py` 用预先指定 seed 排序日志和场景，并排除第 2 批目标 case、试验知道的校正文，第 3 批表征及改写控制和第 4 批干预候选所在的 TRAIN log。这些入口覆盖 294 个 TRAIN log。普通模式余 714 个 log，按完整 log 名隔离。完整 log 名末尾的两项是帧区间，前缀 `时间戳_车辆` 标识同一次记录。`--strict-drives` 同时排除先前目标 log 的同前缀分段，并在探索和留出中每个前缀只取一个 log。全 TRAIN 的 130 个记录前缀中，108 个命中已知目标 log，余 22 个前缀、72 个 log。留出清单应在看新结果前冻结，历史 batch-1 的全量基线本身已覆盖 TRAIN。

```bash
cd /mnt/workspace/ICML2027-Research/1130-idea-pilot
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/qwen_cohort.py \
  inputs/qwen-train-pilot.json --seed 20261130 --exploration-logs 8 \
  --heldout-logs 8 --cases-per-log 2 --strict-drives
```

示例数量是运行参数。`tmp/qwen/cohort-check.json` 是四场景的 CPU 工程检查清单。探索和留出在完整 log 名上无交集，其中两条日志来自同一记录前缀。可选严格模式另有独立检查清单 `tmp/qwen/strict-cohort-check.json`。

## 单卡冒烟及独立 CPU 评分

```bash
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/qwen_runtime.py preflight \
  tmp/qwen/cohort-check.json tmp/qwen/preflight-check.json

CUDA_VISIBLE_DEVICES="${QWEN_PILOT_DEVICE:?先设置已授权的设备号}" \
  bash src/qwen_run.sh src/qwen_runtime.py infer \
  tmp/qwen/cohort-check.json results/qwen-paired-smoke --token 6ed44e812bb4501b \
  --head both --action-seed 20261122 --action-seed 20261123 \
  --noise-coupling shared --noise-coupling independent \
  --noise-coupling signed-permutation --check-action-parity

CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/qwen_runtime.py score \
  tmp/qwen/cohort-check.json results/qwen-paired-smoke-scores.json \
  results/qwen-paired-smoke --token 6ed44e812bb4501b
```

运行时通过 `QWEN_PILOT_DEVICE` 传入已授权卡号。`--head both` 默认批量执行两头及共享噪声耦合。上例含 K=2 及每头一个单候选重解码，回执记录专家输入噪声和相对单轨输出的最大坐标差。模型记录 PDMS 输入八个坐标来自原生 10 Hz 计划的 `[4:40:5]`，覆盖 0.5–4.0 秒。评分器对每场景只反序列化一次 cache，每次 `pdm_score` 只评价参考轨迹与一条候选，独立计算 progress 和总分。PDMS 原始尺度为 0–1。

四个真实新鲜 TRAIN 场景已在本 DSW CPU 上通过图像读取、tokenizer 和输入张量构建。另取两个历史真实场景的 32 条轨迹（每场景 3 条候选重复扩成 16 条），CPU 重新计算的 PDMS 与同输入存档分数完全相同，倒序批内计算及单条复算结果也完全相同。每组 16 条实测 0.80–0.96 秒，约 50–60 毫秒每候选。CPU 替代动作头通过了原始 `_plan_from_cache` 的两头切换、各耦合和噪声哈希校验。真实单卡 K=4 对 K=1 的四种子、双头比较中，处理后输入、贪心 token IDs、位置和八个实用噪声指纹完全一致。原生轨迹最大 XY 偏差 0.08058 m，提交八点最大 XY 偏差 0.04728 m，八条轨迹的 v1.1 PDMS 逐条相同。 [CPU 评分回执](../tmp/qwen/score-plumbing-check.json) · [四场景输入回执](../tmp/qwen/preflight-check.json) · [真实批量与单条回执](../results/paired-smoke-parity.json)

## NAVTEST 锁箱协议

`qwen_lockbox_manifest.py` 使用公开盐 `icml27-coupled-feedback-external-v1` 对官方 NAVTEST 的 44 个记录前缀、各前缀下的 log 以及各 log 下的官方 anchor token 排序。每轮每个记录前缀轮到一个 log，每个 log 取一个还未抽到的原始 `scene_token`，直到固定 128 条。选择只读取输入绑定和原始日志，全部 44 个前缀均有覆盖。每条场景有由 token 与索引预先散列的 32 个动作 seed，共 4,096 个互异 seed。第 0–15 和 16–31 项作为两个噪声块。同一套实际噪声在 `il_greedy`、`rl_greedy`、`rl_sampled` 三分支完全共享。后者从相同观察用独立的 token 派生文本 seed，温度 0.7，top-p 0.95。每条只采一次，包括偶然与贪心相同或触发长度限制的输出。 [冻结清单](../inputs/qwen-navtest-lockbox.json)

```bash
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/qwen_lockbox_manifest.py

# 单独终端启动 CPU 评分，让它跟随已原子写出的推理回执。
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  bash src/qwen_run.sh src/qwen_lockbox.py score --follow

CUDA_VISIBLE_DEVICES="${QWEN_PILOT_DEVICE:?先设置已授权的设备号}" \
  OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  bash src/qwen_run.sh src/qwen_lockbox.py infer --batch-size 8

CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/qwen_lockbox.py assemble
```

阶段按 16 个场景分目录，每条回执原子写入。中断重启沿用同一绑定、分支和 batch size，跳过已有成功文件。`errors/` 留有试错记录。`infer-state.json` 和 `score-state.json` 供工程进度核对。只有延续同一冻结协议时才复用 `results/qwen-navtest-lockbox/`。

锁箱 NPZ 的 `trajectories` 是 `[128,3,32,8,3]`，后两维为时间点和 x/y/航向。`scores_0_1` 与 `scores_0_100` 均为 `[128,3,32]`。`branch`、`token`、`session`、`action_seed` 和 `text_seed` 定位索引。分母固定 128，缺失值以 `valid` 和 `NaN` 标识。`coverage.json` 给出逐输入工程验收与链接。在方法与分析口径冻结前，读取进度文件和日志即可核对运行。

实际单卡 K=8 运行完成 128/128 场景，12,288 条候选，推理与逐候选评分均零失败。单场景推理耗时中位数 12.64 秒，单线程 96 次评分中位数 2.935 秒。双阶段流水约 27 分 56 秒。提交轨迹数组、两套量纲的评分数组和覆盖掩码均通过工程验收。 [锁箱 NPZ](../results/qwen-navtest-lockbox/lockbox.npz) · [覆盖回执](../results/qwen-navtest-lockbox/coverage.json)

## 供预实验脚本调用

```python
from qwen_runtime import QwenPilot, V1Scorer, coupled_noises

policy = QwenPilot("both")
prepared = policy.prepare(case)  # 清单的 cases 条目
turn = policy.generate(prepared)
seeds = [20261121, 20261122, 20261123]
noise_il, noise_rl = coupled_noises(policy, seeds, "shared")
il = policy.plan_batch(prepared, turn, seeds, head="il", noise=noise_il)
rl = policy.plan_batch(prepared, turn, seeds, head="rl", noise=noise_rl)
# 可将 il + rl 与 case 写出，再在 CPU 进程调用下面一行。
scores = V1Scorer().score(case, il + rl)
```

`sample_noise(seeds)` 调用原模型设备上的逐种子 `torch.Generator`，得到 FP32 `[K, 50, 3]` 初始高斯噪声，官方标准差为 1.0。`plan_batch()` 接受任意同尺寸噪声，以官方 10 个迭代步执行，并按候选记录噪声哈希。覆盖原始噪声时额外保存实际张量。`shared` 按配对索引向两头给同一张量。`independent` 给 RL 使用 `(seed+104729) mod 2**32` 的独立流，并检查两组 seed 不交叠。`signed-permutation` 把 IL 噪声的时间行反序并翻转 yaw 通道符号，是保持高斯边缘分布的固定正交映射。训练主协议应明确记录样本单位、头、噪声耦合、反馈预算和同一个场景上的重复组处理方式。

贪心语言生成固定 `do_sample=False`，只调动作 seed 不变更文本。为同一场景生成其他语言条件，可给 `generate` 传 `text_seed` 或在 CLI 重复 `--text-seed`。它只在原模型 `vlm.generate` 调用中启用温度和 top-p 采样，保留原生助手结束符、换行和 KV/MRoPE 位置计算。默认温度 0.7、top-p 0.95、top-k 关闭，最大 256 token。做文本对照时记录重复文本及截断分支，并把返回的完整 `assistant_text` 和 `generated_token_ids` 存入回执。用 `generate(prepared, force=turn.receipt["generated_token_ids"])` 可强制重放同一文本和位置。`locations=((31, "last"),)` 可捕获特定层、位置的 `h_post_block` 和 MLP 下投影输入。动作分支可使用 `edit_cache(cache, receipt)` 返回新 KV 张量，保留形状、dtype 和设备，避免原地改写共享条件。动作头读取 32 个文本解码块中第 3、7、11、15、19、23、27、31 层的 post-rotary KV，单独修改已经输出的残差向量不会改变既有 cache。

## 已有同场景语言配对

第 2 批冻结 `1127-batch2-rl-v1-text-correction/phase4/work/{delivery.json,text-pairs.tsv,accepted-pairs.json,replay-index.json}`。`delivery.json` 给上述产物哈希，配对主集 150，追加 6。第 3 批 `1128-batch3-rl-representation-analysis/work/manifest.json` 的 `rows` 保留 156 对 `query`、完整原文、校正文、闭合 token IDs 和输入哈希，`controls` 保留 16 个带 `original`、`paraphrase`、`target` 的同场景控制。可用原场景 `phase3/work/cases/<token>.json` 和对应分支的 `generated_token_ids` 重新推理。只有 `closed_assistant_token_ids` 的分支，先核对尾部 `[248046,198]`，对常规在 `im_end` 停止的回放去掉末尾换行再传 `force`。历史原文也可按 replay-index 中的 gzip 文件、零基行号和 `sample_id` 取出实际生成 IDs，保持 EOS 与长度停止信息。原/校文的长度、相对语义和有效动作可能一起变化。既有校正文按历史轨迹与得分入选，支持回放及条件敏感性分析。新鲜输出及留出集用来验证新任务的主张。
