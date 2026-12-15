# Qwen-Drive 候选轨迹库

候选来自 Qwen-Drive 第 1 批 SDK 2.0 基线。IL 对应 `planner-sft`，RL 对应 `planner-rl`，两者共用同一驾驶 VLM。每个场景有两个规划头各三条候选，动作种子为 `20261121`、`20261122`、`20261123`。同场景六条记录的处理后输入哈希一致，同编号种子的 IL/RL 动作噪声哈希一致。

## 输入和对齐

- 候选读取第 1 批 [v1-train 推理分片](../../../Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/nav-inference/v1-train)的 `predictions.jsonl.gz`。各分片以官方 `COMPLETE.json` 核对 query 列表、行数和预测压缩文件 SHA-256，再逐行核对键、输入、种子和轨迹。冻结 query 来自 [v1-train 阶段清单](../../../Qwen-Drive/1126-batch1-baseline/resources/phases/v1-train.json)，并与上游 `binding.json` 匹配。
- 每条轨迹为实际交给 NAVSIM v1.1 评分的 8×3 提交轨迹，时间 0.5–4.0 s、间隔 0.5 s，自车坐标系下的 x、y 和航向角，单位为 m、m、rad。逐条确认等于原始 50×3 数组的 `[4:40:5]` 切片，并能无损存为 float32。
- 冻结评分读取 TRAIN/TUNE 各六个 [官方汇总 CSV](../../../Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/nav-score/v1-train)。每个评分分片回执的原始预测 SHA-256 与候选来源相同，评分绑定 SHA-256、评测版本和 split 均一致。六组规划头×种子的场景 token 集完全相同，各 CSV 的 PDMS 均值与官方汇总一致，写入后逐元素复核与 CSV 一致。
- 代码支持单独指定 `extract --split TEST`，以该批正式 navtest 推理为来源。本次构建和分析运行 TRAIN/TUNE。分析脚本只打开 TRAIN 候选及分数。

## 产物接口

路径从任务包顶层算起。分片文件名保留官方五位编号。少数分片可以同时覆盖 TRAIN 和 TUNE，分别写入对应目录。

| 划分 | 场景 | 候选及逐条对齐的评分 | 分片 |
| --- | ---: | ---: | ---: |
| TRAIN | 85,813 | 514,878 | 1,364 |
| TUNE | 17,475 | 104,850 | 299 |

两组 token 集互斥。对每个输出分片重新读取轨迹和评分，确认场景顺序、规划头和种子轴一致，各源行号互异。完整候选目录约 52 MB，评分目录约 15 MB。[TRAIN 候选清单](../inputs/candidate-bank/candidates/TRAIN/manifest.json) · [TUNE 候选清单](../inputs/candidate-bank/candidates/TUNE/manifest.json) · [TRAIN 分数清单](../inputs/candidate-bank/scores/TRAIN/manifest.json) · [TUNE 分数清单](../inputs/candidate-bank/scores/TUNE/manifest.json)

| 位置 | 内容 |
| --- | --- |
| `inputs/candidate-bank/candidates/<split>/<shard>.npz` | `trajectory` 为 float32 `[场景, 2, 3, 8, 3]`。 `token`、`query`、`log_name`、`input_sha256` 为定长 ASCII，可用 `astype(str)` 解码。 `heads` 为 `il,rl`，`seeds` 为固定整数种子，`source_line` 为原始 gzip 中零基行号，形状 `[场景,2,3]`。 |
| `inputs/candidate-bank/scores/<split>/<shard>.npz` | `token`、`heads`、`seeds` 与候选轴顺序一致。 `score` 和六个 NAVSIM v1.1 分项各为 float64 `[场景,2,3]`，值域 0–1。 |
| 各分片同名 `.json` | 源文件路径及摘要、评分回执、当前分片摘要和场景计数。 |
| 各 split 的 `manifest.json` | 完整覆盖、分片摘要和汇总输入信息。指定部分分片时写 `preview.json`。 |

输入轨迹中没有评分列。用几何或同种子关系决定配对后，再打开评分文件。可通过 `token`、规划头、种子和原始行号复查任一候选。

## 运行

~~~bash
cd /mnt/workspace/ICML2027-Research/1130-idea-pilot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -B src/build_candidate_bank.py extract
python -B src/build_candidate_bank.py align-scores
python -B src/candidate_pairing_preview.py --output results/candidate-pairing/train.json
~~~

两个构建阶段均可指定 `--shards 00000 00008`，只写这两个分片覆盖的 split。完整候选构建自动复用前次已发布且摘要匹配的分片。评分阶段复核源数据和现有分片并补齐缺失记录。构建在同一输出目录加锁，各文件以原子替换发布。

## 有限候选池的估计

对每个场景固定三条 IL 和三条 RL。每种配对都保留各头三条候选各一次。配对规则包括同种子、以八个对应时刻 XY 欧氏距离的均值为代价做匈牙利指派、按 4 秒末端距自车原点的欧氏距离分别排序。独立抽样对照分别从两头的三条候选中均匀无放回抽样。

令 `dᵢ = PDMS(RLᵢ) − PDMS(ILᵢ)`。若在同一完美匹配里均匀无放回抽 `k` 对，`d` 的均值以完整候选池的有符号差为期望，条件方差为 `(1 − k/M) × S²_d / k`，其中 `M=3` 且 `S²_d` 的分母为 `M−1`。独立抽样把 `S²_d` 换成两个规划头样本方差之和。脚本报告逐场景条件方差的等权平均，评分换算为百分点，方差单位为平方百分点。`k=3` 的方差为零，各规则的完整候选均值差相同。对模型未来新出样的期望，需要额外验证该种子池的代表性。

## TRAIN 全量预览

| 方法 | 配对 XY 距离均值（m） | 抽 1 对的条件方差（平方百分点） | 抽 2 对的条件方差（平方百分点） |
| --- | ---: | ---: | ---: |
| 每头独立抽样 | 0.279730 | 22.56182 | 5.64046 |
| 同种子 | 0.276637 | 21.10384 | 5.27596 |
| 匈牙利 XY 指派 | 0.276555 | 21.17270 | 5.29317 |
| 末端距离排序 | 0.276989 | 21.36332 | 5.34083 |

同种子比独立抽样降低方差 6.46%。匈牙利指派缩短了配对的几何距离，方差比同种子高 0.33%。末端距离排序的方差比同种子高 1.23%。全池均分 IL 93.1333、RL 94.6319，所有配对规则的 RL−IL 均为 +1.4986 个百分点。[全量结果](../results/candidate-pairing/train.json)

冒烟时对 64 个 TRAIN 场景穷举大小为 1、2、3 的可能抽样集，精确枚举方差与公式一致。[冒烟结果](../results/candidate-pairing/shard-00008.json)
