# 多政策原生 NAVSIM 评分

`score_many.py` 在一个场景只解压并反序列化一次 metric cache。每个 CPU worker 持续复用官方模拟器、scorer 和交通 policy；不同命令仍调用官方单动作 `pdm_score`。同场景、同时间网格的相同 float64 物理命令共享原始评分。`action_id` 随政策输出，遍历顺序、缓存复用或相同的编号不改变各动作评分。每个政策分别计算 v2 单阶段 EC，或 NAVHARD 双阶段反应式 IDM、轨迹端点和第二阶段伪闭环权重。

## 选模面板

通过固定盐 `20261202` 对 TUNE 源录制会话及日志名排序。开发预算 1,600，先确保 6 个源录制各取一个完整日志，再按哈希装入预算内的完整日志。其余 26 个源录制完整用于确认。39 个属于开发源录制的剩余场景单独归档。面板生成只读成员、日志、会话和帧号。

| 面板 | 场景 | 日志 | 源录制 | 名义 0.5 秒对 | 原生 EC 对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发 | 1,577 | 25 | 6 | 1,285 | 1,285 |
| 确认 | 15,859 | 158 | 26 | 13,080 | 13,069 |

原生 EC 对数来自完整日志的已验收 ReCogDrive 原生 IL 与 RL 过去运行。正式运行根据解码后的场景时间戳重新计算。面板可由 `python3 -B src/native/tune_panels.py` 复核。见 [开发清单](../../evidence/native/tune-panels/dev.json)、[确认清单](../../evidence/native/tune-panels/confirmation.json) 和 [开发录制剩余清单](../../evidence/native/tune-panels/unused-dev-recordings.json)。

## CPU 队列

输入是一个政策 JSON 清单。每个名字代表一次固定政策、epoch 和种子。相对预测路径以清单所在目录解析。

```json
{"policies":[
  {"name":"new-e03-s42","path":"/absolute/new.npz","interval":0.1},
  {"name":"baseline-s42","path":"/absolute/baseline.npz","interval":0.5}
]}
```

NPZ 使用 `token[N]` Unicode、`poses[N,T,3]` 浮点以及可选的 `action_id[N]` 整数。`T=40` 时为 0.1–4.0 秒，`T=8` 时为 0.5–4.0 秒，坐标均是当前后轴自车局部的可直接执行命令。同一 TUNE 评分可以混合两种原生时钟。`seal` 保存预测文件哈希、评分代码哈希、所有评测 token 和分片配置。TUNE 全集预测可通过固定面板提取同一集合。正式 `TEST` 或 `NAVHARD` 使用完整官方覆盖，不传 `--panel`。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd /mnt/workspace/ICML-2027-candidate3/1202-vla-action-head
args=(--split TUNE --version v2.2 --panel evidence/native/tune-panels/dev.json \
      --predictions /absolute/policies.json --output evidence/native/dev-policies-run1 \
      --shards 4 --block 16)
python3 -B src/native/score_many.py seal "${args[@]}"
# CPU shard jobs use --shard 0 through 3, one command per shard.
python3 -B src/native/score_many.py score "${args[@]}" --shard 0 --workers 8
# Run after all shard complete.json receipts exist.
python3 -B src/native/score_many.py merge "${args[@]}"
```

每分片进度包含场景缓存数、唯一动作评分数、政策行数和累积 CPU worker 用时。未完成分片原样重跑可复用已验收的块，临时 I/O 或 worker 错误会有界重试。并行时最多预送每 worker 两个块。汇总按每政策读一遍原始块，最终生成逐政策 CSV 和包含覆盖数、分项、EC 对数及聚合分的 `summary.json`。同一场景在不同政策下预测的轨迹用于该政策自己的 EC 或端点权重。`--workers 8` 是给 CPU 队列的起步参数，目标并行度与吞吐仍需实际节点测量。

## 等价性与吞吐

DSW 单 CPU worker 在 62 个真实 TUNE 场景、6 政策、4 个不同命令/时钟的对照中，缓存读取从 372 降至 62，原生调用从 372 降至 248。v1.1 每字段和汇总逐位一致，40.67 s 降至 14.20 s。v2.2 每字段、模拟状态、完整日志内 51 对 EC 和汇总逐位一致，两次中位用时从 107.51 s 降至 37.52 s。完整 NAVHARD 工程组的 12 个观测、3 个固定策略分别核对了原始分项、端点、状态、第二阶段权重和最终乘积，35.79 s 降至 23.23 s。NAVHARD 验证使用工程命令。

v2 单阶段汇总借用 r035 的批量 EC 调用，上游对 10 组完整 NAVTEST 归档的 EC 逐行一致，最大评分差 1.11×10⁻¹⁶。本地 62 场景×6 政策的快／逐对汇总逐位一致。两阶段沿用官方逐组流程。真实设备吞吐尚未测。 [v1.1 对照](../../evidence/native/many-v1-tune-parity/parity.json) · [v2.2 单阶段对照](../../evidence/native/many-tune-parity/parity.json) · [本地批量 EC 复核](../../evidence/native/many-tune-parity/fast-ec.json) · [上游批量 EC 全面板证明](/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/FAST_EC_GATE.json) · [NAVHARD 对照](../../evidence/native/many-navhard-parity/parity.json)

## 原生基线归档

- TUNE 两个面板各有 ReCogDrive 2B 原生 IL/RL 的同版本 v2.2 分项及五个固定噪声结果，以及 DrivoR 25 epochs 的 v1.1 分项。二者通过完整日志筛选，保留原生 EC 相邻关系。DrivoR 的原始 0.5 秒命令已转换为全 TUNE NPZ，可排同一评分入口得到同面板 v2.2。 [TUNE 基线](../../evidence/native/baselines/tune.json) · [DrivoR TUNE 预测入口](../../cache/native/baselines/tune-policies.json)
- NAVTEST 提供 12,146 场景的 ReCogDrive 2B 原生 IL/RL 原图前视、种子 20261202 的配对预测，以及 DrivoR 25 epochs 的预测。前两者的 v1.1/v2.2 与 DrivoR v1.1 已验证历史成绩、完整覆盖和对应模型来源。DrivoR v2.2 可在固定政策后排队复算。 [原生动作及来源](../../evidence/native/baselines/navtest-prediction-inventory.json) · [NAVTEST 预测清单](../../cache/native/baselines/navtest-policies.json)
- NAVHARD 对原生 ReCogDrive 2B IL 和 RL `BASE` 共 10 份五噪声历史分项 CSV，以官方 225 组映射复核全部聚合和两阶段分数。历史 RL 的未编辑动作走同一发布动作头，保留现成轨迹的根种子 20261008。DrivoR 的 NAVHARD 预测未在已核实归档找到。完整历史测试表只供最终固定比较。 [历史测试基线](../../evidence/native/baselines/historical-test-outcomes.json)
