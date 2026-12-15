# NAVSIM 原生评分与候选标签

`src/native/score.py` 从每个 token 提交一个模型选出的轨迹，使用冻结的 NAVSIM v1.1 或 v2.2 评分。`--split TRAIN --oracle` 接受同场景多个候选，分别作 singleton 原生评分。训练用 v2.2 分数应用该版 human penalty filter，按普通项汇总，缺少相邻决策时不计 EC。`--reference-audit` 一次跟踪 `[场景参考, K 个候选]`，记录模拟后沿中心线的原始进度、乘性门控、池分母、singleton 分母和重算结果。用 `--verify-reference` 逐场景独立复核前 K 个候选。

## 接口

预测 NPZ 包含 Unicode `token` 和浮点 `poses`。评测形状为 `[N,T,3]`，TRAIN oracle 为 `[N,K,T,3]`。输入是当前后轴自车坐标下的绝对 `(x 米, y 米, heading 弧度)`，无零时刻。`T=8` 对应 0.5–4.0 秒，`T=40` 对应 0.1–4.0 秒。可附标量 `interval` 和 `coordinate_system='ego_relative_x_y_heading'`。NAVHARD 原始 token 长 16，合成 token 长 17。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -B src/native/score.py --version v2.2 --split TUNE \
  --predictions /path/to/tune-predictions.npz --output evidence/native/tune-policy \
  --workers 16
```

正式评测要求冻结 manifest 的完整覆盖。v2.2 单阶段使用 log replay 与官方相邻时刻 EC。NAVHARD 使用官方反应式 IDM、225 个两阶段组和伪闭环加权。工程冒烟加 `--smoke`，NAVHARD 传全组。失败场景或重复 token 会中止。分组运行用相同输入/配置与输出目录，分别传 `--shards 8 --shard i --workers 16`，完成后用相同参数加 `--merge` 生成 `scores.csv` 和 `summary.json`。各个分片保存输入和原始结果哈希，一致的完整分片可续用。所有分数以 `[0,1]` 记。

```bash
python3 -B src/native/score.py --version v2.2 --split TRAIN --reference-audit \
  --interval 0.1 --verify-reference 5 --predictions cache/native/train-smoke.npz \
  --output evidence/native/train-reference-check
```

v2.2 源码为 `ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2` 的 `359c7f72304bfa8273e754224a213d3751bd2340`，依赖沿用 Alpamayo 既有评分 overlay。v1.1 使用 `ReCogDrive/1015-query_fp32_baseline` 冻结的 devkit 与 scorer config。默认 v2.2 训练缓存为 `ReCogDrive/1102-navsim_v2_epdms_evaluation/metric_cache_v2`，核对到 1,192 个日志、103,288 个期望的 NAVTRAIN token 目录，逐日志抽验至少一个实际 `metric_cache.pkl`。旧版 NumPy 兼容仅在读取已知本地指标缓存时重定向序列化模块名。见 [缓存覆盖](../../evidence/native/v2-train-cache-coverage.json)。

DSW CPU 对每种版本各验证了 2 个 TRAIN token × 5 个真实轨迹，复用一次 tracker 的 singleton 进度与独立官方调用一致，综合分最大绝对误差为 0。另在同一 TUNE 日志的 2 个原始时刻各通过 v1.1 与 v2.2（1 对 EC），在 1 个完整 NAVHARD 组的 12 个原始/合成时刻通过 v2.2 reactive 与官方汇总。冒烟采用工程输入，未参与训练、挑选、指标门槛判断。见 [TRAIN v1.1](../../evidence/native/train-v1-reference-smoke/summary.json)、[TRAIN v2.2](../../evidence/native/train-v2-reference-smoke/summary.json)、[TUNE v1.1](../../evidence/native/tune-v1-engineering-smoke/summary.json)、[TUNE v2.2](../../evidence/native/tune-v2-engineering-smoke/summary.json) 和 [NAVHARD](../../evidence/native/navhard-engineering-smoke/summary.json)。

## 现成训练标签的适用范围

### DriveSuprim

词表为 `/mnt/zhangt_workspace/ddp_drs_assets/drivesuprim/test_8192_kmeans.npy`，SHA-256 `cc44a31e75a53406db59f026f0358de97931e726f10254542f98d2a87a38ad35`。该二进制与发布源码提交 `80fe792d7654a596d92e20d030d1650f6f605c02` 同名文件逐字节同一，40 个 0.1 秒位置，选 8 点时使用 `4::5`。发布生成入口明确指定 `navtrain`，实际 shard token 与 85,813 TRAIN + 17,475 TUNE 完全相同，与 NAVTEST、NAVHARD 交集为 0。词表拟合语料和日志列表未能核实。NVIDIA Hydra-MDP 原方法报告从 700,000 条 nuPlan 轨迹聚类，未能确认 DriveSuprim 同名资产拟合采用了哪些日志。 [DriveSuprim 生成文档](https://github.com/William-Yao-2000/DriveSuprim/blob/80fe792d7654a596d92e20d030d1650f6f605c02/docs/score_generation.md) · [Hydra-MDP 原始技术报告](https://opendrivelab.github.io/Challenge%202024/e2e_Team%20NVIDIA.pdf#page=3)

`static_scores_navtrain_sharded/train/<token>.npz` 含 `[8192]` 的 NC、DAC、TTC、EP、DDC、LK、TLC、HC 分项标签。原始作者发布的 `navtrain.pkl` 保存 `pdm_score`，转换后的 shard 只保留八项，float16 原始精度提升到 float32 储存。`StaticBank(...).get(token, candidate_ids, interval=.5)` 支持逐 token 读取，输出绝对候选、原始索引和 `[K,8]` 标签。保留 `allowed_tokens` 限制训练读取。

### Register64 / DrivoR

`register64-r64d-off-formal-v2/candidate_bank/{train,val}/` 按 rank 保存 LMDB，全部 103,288 token，旧训练 99,192，旧 holdout 4,096。旧 train 含本研究 TUNE 16,809，旧 holdout 含本研究 TRAIN 3,430。使用 `register_reader(split, allowed_tokens=...)` 取交集，按本研究的 TRAIN/TUNE 调度。库提供每场景 64 条 ego-relative 0.5 秒物理轨迹、八个 v2 donor 分项、额外单轨迹 comfort 和当时 scorer 的 aggregate。该动态库没有 EC，使用该生成流水线的整池分母。实际读取 train 和 val 各一个记录。读取需要 `lmdb 1.7.5` 的 CPython 3.12 manylinux wheel，已授权安装到 `cache/native/deps`，仅下载 299,449 字节 wheel。见 [动态记录与依赖回执](../../evidence/native/register64-records.json)。

DrivoR 和 ReCogDrive 的历史 v1 逐场景成绩都是真实 NAVTRAIN，全 103,288 行 valid。PDMS 为 96.5161 和 94.8795 分，输入各自训练后模型的单条动作。历史成绩可作来源核对，不能替代按同一拆分和版本取得的实验对照。静态/动态成员核对、历史来源、逐项成绩均见 [bank-membership.json](../../evidence/native/bank-membership.json)。

## 参考进度机制初步审计

旧 DriveSuprim 提交 `624d2ab` 的 `PROGRESS_MODE=gen_gt` 对动作 (i) 取 (m_i p_i / \max(m_i p_i,r))，其中 (p_i) 是沿中心线的模拟进度，(m_i) 是 human filter 前的门控乘积，(r=m_{ref}p_{ref})。最大值不超过 5 米时该版置 1。稍早提交对零门控例外处理。旧代码和发布文档都支持按候选与参考二者归一化的解释。当前冻结 NAVSIM v2.2 singleton 在同一分母下用未遮蔽的 (p_i) 作为分子并截到 1，human filter 在后处理。仅从 donor 消除候选池分母的起始假设由此作废。 [DriveSuprim 旧版公式](https://github.com/William-Yao-2000/DriveSuprim/blob/624d2abb5789462a562936c61244c3569465b5c7/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py#L237-L268)

`calibrate.py` 在 20 个按 token 顺序固定的 TRAIN 样例上对公开标签诊断。对每场景选 4 个分布在未饱和区间的旧分数轨迹，另取与其不重叠的候选独立调用。13 个场景符合旧 masked two-way，3 个参考不超过 5 米，4 个产生不一致。87 个留出候选中，5 个 donor 过滤后乘性门控与原生过滤前门控不同。即使 4 个拟合候选与原生参考的相对残差都低于 0.00032，仍有一个留出候选进度误差 0.36768。直接使用 donor 过滤后门控的可比较留出点最大误差为 0.02818。同一动作原生 40 点与下采样 8 点的 EP 最大差为 0.05055。样例用于发现机制反例，无法估计总体频率。见 [逐候选审计](../../evidence/native/calibration-dsw-train-v2/calibration-train-0000.json)。

```bash
python3 -B src/native/calibrate.py --split TRAIN --limit 20 --audit-tokens 20 \
  --anchors 4 --workers 4 --output evidence/native/train-denominator-audit
```

诊断支持同参数按 `--shards N --shard i` 分片写 CSV 和回执。`--token-list` 仅接受指定 NAVTRAIN 子集，`--audit-tokens` 在每分片固定前 N 个 token 调用原生 40/8 点评分。审核输出包含原始门控、donor 过滤后门控、估计分母对原生参考的误差、留出误差、阈值及 human filter 标记。训练监督可直接使用原生 oracle 的重新打分产物，避免把旧分数直接迁移为正式 singleton 监督。

## 命令几何和执行几何的近邻核对

冻结种子 `20261202`，在 TRAIN 内对录制会话和 token 分层按哈希固定选 256 个场景，覆盖 130 个源录制会话。各场景共同使用 2,048 条固定近邻候选和 64 条不重叠的查询。对每条查询按 40 个同刻后轴位置的平方位移找前 8 个近邻。用命令轨迹、原生 LQR 与自行车模型的执行轨迹、以及跨录制会话置换纵向速度和加速度后的执行轨迹各做一遍。实际与置换执行保留本场景的横向状态及转角。面板的转角初值均为 0，置换纵向速度的平均绝对变化为 3.84 m/s。所有臂读取同一场景的同一套历史 DriveSuprim 查询和候选分数。

| 误差／分歧率（比例） | 命令 | 实际执行 | 置换纵向状态后执行 | 实际减置换，按录制会话配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 历史加权代理分 MAE | 0.05598 | 0.03653 | 0.03993 | −0.00340 [−0.00488, −0.00201] |
| 零门控状态不同 | 0.06554 | 0.04213 | 0.04644 | −0.00431 [−0.00633, −0.00245] |
| 历史 EP MAE | 0.04316 | 0.03006 | 0.03192 | −0.00186 [−0.00286, −0.00099] |

历史代理分为 `NC·DAC·DDC·TLC × (5 EP + 5 TTC + 2 LK + 2 HC) / 14`。采用执行轨迹改变了 76.62% 查询的第一近邻。历史加权代理误差相对命令减少 0.01945，配对区间 [−0.02174, −0.01737]。错配纵向状态也带来较大改善，真实纵向条件带来较小的额外改善。这一结果只衡量离线标签的邻域一致性，模型选轨和原生协议得分仍依赖独立评测。见 [预定面板](../../evidence/native/neighbors-train-256/panel.json)、[逐场结果](../../evidence/native/neighbors-train-256/scene-data.npz)、[全指标汇总](../../evidence/native/neighbors-train-256/summary.json) 和 [实际与置换配对结果](../../evidence/native/neighbors-train-256/direct-comparison.json)。

```bash
OPENBLAS_NUM_THREADS=1 python3 -B src/native/neighbors.py \
  --seed 20261202 --scenes 256 --anchors 2048 --queries 64 --topk 8 --workers 6 \
  --output evidence/native/neighbors-train-recheck
```
