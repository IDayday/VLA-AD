# 服务器任务　运行八类意图 DiT v1

从原分支 research/recogdrive-experiments 进入 research/recogdrive-pareto/noisemap19-intent-learning。第一轮直接做新模型训练。不要启动 MOSS、重新求解轨迹或等待其他预实验。上一轮残差头的停止条件不适用于本次实验。

## 1　先跑通再比较

沿用 [C2 原环境和输入路径](../noisemap19-grpo-results/REPRODUCE.md) 及 [052f87b 的复核说明](../noisemap19-exploration-results/REPRODUCE.md)。PILOT82 指向已有 samples.json 的目录，LAST 指向原多解实验的 roads 和 acohort.json 所在目录。使用已挂载私有缓存、原始 NAVSIM 的 PYTHONPATH、C2_CKPT 第 15,000 步和原有 IL 权重。仅在受控机器读本地缓存。为接下来的命令设置 WORK 为仓库外可写的绝对路径，子目录须全新。单进程单卡，禁止在同一个进程里并发调用采样函数。

~~~bash
set -euo pipefail
: "$WORK" "$PILOT82" "$LAST"
test -n "$WORK" && test -d "$WORK" && test -w "$WORK"
umask 077
python -B test_cpu.py -v
python -B audit.py | cmp - derived.json
python -B train8.py --mode census > "$WORK/mf8-counts.json"
RUN_ROOT="$WORK/mf8-smoke" bash launch.sh --mode smoke --arms c2,intent,prior,balanced --budgets
RUN_ROOT="$WORK/mf8-pilot" bash launch.sh --mode pilot --arms c2,gt,multi,intent,prior,joint,balanced --budgets
python -B report.py "$WORK/mf8-pilot" > "$WORK/mf8-pilot-paired.json"
~~~

- census 只需 NumPy 和两套旧缓存，先记录训练与开发的覆盖，不以联合命中率或某类数量作停训门槛。若原缓存未挂载，修复路径，不生成假输入。
- smoke 取训练前 16 帧、开发前 4 帧，训练两轮。自动检查零初始化适配器对原生部署的六个随机张量逐带复现、同键重复、非零梯度及一个真实训练见证的计划回放。小样本类回退标准源在这里很常见，不能用 smoke 比优劣。
- pilot 用整折、每轮每帧一个扩散目标，8 轮，batch 4，AdamW，学习率 0.001，固定末轮。若显存不足，统一降到 2，记录新设置并从全新 RUN_ROOT 重跑所有臂。主干与高层选择器在低层比较中固定。各轮记录训练损失和类别曝光，保存第 1、4、8 轮适配器。
- 算力紧张时先去掉 --budgets，保留 1+8+16 个评估请求。优先跑 multi、intent、joint、balanced 和 c2。gt 与 prior 为补足归因的对照。单独 smoke 失败时先修复实现并复验，保留错误和修复记录。

| 训练臂 | 监督 | 显式条件 | 类高斯 |
|---|---|---|---|
| c2 | 原 C2 冻结 | 无 | 无 |
| gt | GT 单轨，训练相同适配器 | 无 | 无 |
| multi | 每帧均匀抽一个已验证候选 | 无 | 无 |
| intent | 同 multi | 有 | 无 |
| prior | 同 multi | 无 | 有 |
| joint | 同 multi | 有 | 有 |
| balanced | 帧内类别轮换，类内抽一个 | 有 | 有 |

## 2　请求、执行和选择各自统计

每帧先单独为最高概率类别生成一条轨迹。另取同一初始基础高斯和五个去噪创新分别请求 8 类，每类一次，用于条件干预。再独立取 16 个噪声键，每类两次。加 --budgets 后再用相同的 16 个键分别做 Top-3 最大余数和 Top-1 全部分配。总成本为每帧每臂 25 或 57 次，不把诊断用的样本加入 16 槽池。每条候选的打分使用同一 V1 评测器，失败不补。代码计算一次独立单轨请求，评测时为吞吐合并同场景回放，启动时核验样本重放。

以 natural 为主，turn_only 单列，帧内先汇总，再来源日志等权。每个指标同时输出符合分母的帧数和日志数。主要读数如下。

- hit 在该帧原库有见证的类别中，既通过 F 且跟踪后类别等于请求的比例。无见证帧记缺失，另报数量。plan_hit 看计划类别，不代表执行。
- pair 仅在至少两个见证类的场景上计算。若 n 类有见证、h 类命中，则为 h(h−1)/[n(n−1)]。同一噪声下始终生成同一类时该值为零。单个噪声键验证不了稳定性，要换独立键。
- controlled_matrix 的行是请求，列为实际 0 至 7 与失败。witness_matrix 只统计目标有见证的请求。注意这些矩阵是原始次数。
- single_PDMS、single_NC 和 single_F 包含全部帧，禁止事后选优。route_witness 为全分母已见路由比例，single_known 是有任一见证的帧比例。无意图臂的单轨请求码被忽略。
- 每个 16 槽池看实际类别数、对已见集合的覆盖、是否有解、F、NC、平均分与可行最高分。空池最高分按零计，配合 any 阅读。请求多样性本身不加分。最高分为离线可达量，不能作为部署分数。

## 3　复测和交付

pilot 跑通，先回传各臂结果。根据 [P1](P1.md) 进行一次开发判断，冻结设置后复测。无需等一步更新通过。下列命令包含三个独立训练种子，使用同一复测噪声键，另换键评估的结果不得当作新训练种子。

~~~bash
for seed in 19 37 71; do
  RUN_ROOT="$WORK/mf8-repeat-$seed" bash launch.sh --mode repeat --seed "$seed" \
    --arms c2,gt,multi,intent,prior,joint,balanced --eval-key 91 --budgets
done
python -B report.py "$WORK/mf8-repeat-19" "$WORK/mf8-repeat-37" "$WORK/mf8-repeat-71" \
  > "$WORK/mf8-repeat-paired.json"
~~~

report.py 使用相同场景和类别分母，按训练种子和来源日志交叉重抽 4,000 次，输出逐种子差与研发性 95% 区间。单种子区间只反映场景差异。若需要验证不同随机带的稳定性，同一训练种子使用 --eval-key 137 重跑至另一个目录，核验训练记录一致并单独汇报。

在同一分支的相邻新目录 noisemap19-intent-learning-results 提交匿名结果。含执行命令、代码和权重摘要、counts.json、checks.json、options.json、逐臂 learning.jsonl 和 summary.json、配对差、训练耗时、失败项和下一步建议。严禁提交原始缓存、地图、token、轨迹、逐帧分组或权重。长程 GRPO 留待 [P2](P2.md) 的观察结论。
