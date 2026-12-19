# 八类意图 DiT v1 运行记录

[主结果](README.md) · [复测决定](decision.md) · [任务书](../noisemap19-intent-learning/SERVER_CODEX.md) · [原始训练和评测代码](../noisemap19-intent-learning/) · [本轮增量代码](src/)

## 公开检查

在本目录运行 `python3 -IB verify.py`。只需标准库。它复核清单、登记、训练曝光、冻结权重一致性、分母、混淆矩阵、指标差值与有效性检查。此仓库只保存匿名汇总，重新重抽日志、训练或生成轨迹需要原始受控环境。原训练程序及任务书保留在父提交 `781e0c0b8bce67afbe54ad331209d0e4ed9bb7d2`，未改生成器、标签、训练损失、分折或 V1 评分。权重仅发布 SHA-256。

## 输入和命令

沿用 [C2 原环境](../noisemap19-grpo-results/REPRODUCE.md) 的 Python、PyTorch、地图、V1、ReCogDrive、冻结输入、历史工程及环境变量。C2 为第 15,000 步，IL 为原始冻结参考。PILOT82 指既有 samples.json 所在目录，LAST 指包含 roads 与 acohort.json 的目录。WORK 为仓库外全新绝对目录。输入是两库全量候选的既有跟踪分片，未调用新求解器。所有训练臂使用同一组日志，没有使用正式测试集或 NavHard。每个进程可见一张卡，独立规划器与有状态的评分器，完全串行调用采样。使用两台已有 16 卡节点。任务书指定单卡监督训练，未启动生产 GRPO 的 wait15 或 road4 流程，未改部署默认项。

以下从本目录开始，先运行 CPU 检查与缓存普查。需要完整单卡训练环境运行 launch.sh。原任务的串行入口也可直接使用。以下给出本轮的独立进程拆分，不能在同一输出目录混用两个入口。

```bash
set -euo pipefail
unset PYTHONOPTIMIZE
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export WORK PILOT82 LAST
: "${WORK:?}" "${PILOT82:?}" "${LAST:?}"
export INTENT_CACHE_ROWS=1350
result=$PWD
cd ../noisemap19-intent-learning
python -B test_cpu.py -v
python -B audit.py | cmp - derived.json
python -B train8.py --mode census > "$WORK/mf8-counts.json"
CUDA_VISIBLE_DEVICES=0 RUN_ROOT="$WORK/mf8-smoke" bash launch.sh --mode smoke --arms c2,intent,prior,balanced --budgets
bash "$result/src/runner.sh" pilot 19.43
bash "$result/src/extra.sh" crossfit
export PYTHONPATH="$PWD:$result/src:${PYTHONPATH:-}"
cd "$result"
python -B src/assemble.py smoke
python -B src/assemble.py pilot
python -B ../noisemap19-intent-learning/report.py "$WORK/mf8-pilot" > "$WORK/mf8-pilot-paired.json"
python -B src/summary8.py pilot
python -B src/validation.py pilot
python -B src/schedule.py
python -B src/marginal.py
cd ../noisemap19-intent-learning
EXTRA_LAST=0 bash "$result/src/extra.sh" candidate dry
```

开发折的模型权重、运动先验和路由器只在训练折拟合。额外校准同时在 B 节点执行，只使用训练来源。两帧开发上的 dry 为独立性公式与特权参照的接口检查，不作为复测。完成[开发判断](decision.md)后，以下两条分别在 A 与 B 节点执行，均以任务目录为当前目录、共享 WORK。每组 7 个独立单进程，每台节点两组，另两卡各自承担一个附加评测分片。测量过程中不替换正在执行的脚本。

```bash
P2_BASE=0 bash "$result/src/runner.sh" repeat 19.91 37.91
P2_BASE=2 bash "$result/src/runner.sh" repeat 71.91 19.137
```

主比较复测三个训练种子共用评测键 91。种子 19 在键 137 下重训，检查各轮训练记录、先验、路由器和所有检查点哈希一致。开发种子 19、键 43 的最终适配器亦与复测种子 19 比对。网络结构和训练数据不因评测键变化。每个训练进程重复拟合相同路由并冻结，合并时严格要求组内路由、先验、检查和逐帧路由输出相同。组装后 options.json 将 arms 字段恢复为七臂列表，其他字段与任务原参数相同。每臂独立的 summary.json、learning.jsonl 取自原生输出，冻结 C2 没有学习日志。合并使用私有目录内软链接，发布时只复制允许的汇总文件。

```bash
cd "$result"
python -B src/assemble.py repeat
python -B src/assemble.py stability
python -B ../noisemap19-intent-learning/report.py "$WORK"/mf8-repeat-{19,37,71} > "$WORK/mf8-repeat-paired.json"
python -B src/summary8.py repeat
python -B src/validation.py repeat
python -B src/cohort.py train cal eval
python -B src/retention.py
python -B src/probe.py
```

以上命令产生的汇总位于 WORK 下的 release 子目录。另有 [finish.py](src/finish.py) 专门校验本轮私有命令回执并生成运行清单，其中检查了开发外层命令的历史异常。新的复现实验应记录自己的命令状态，无需复现该错误。将新汇总复制到独立结果目录后，可在该目录的 src 子目录放入 [figure.py](src/figure.py)，运行 python -IB src/figure.py 重绘概览。

## 统计口径与复核边界

- [逐臂汇总](repeat_metrics.csv)在每帧内先对随机种子等权，再在每条日志内平均，最后等权汇总日志。各臂分母一致时与先分种子再平均相同。natural 包括两个来源池共有的 6 帧，turn_only 仅包括额外富集帧。按帧去重，两个层的来源日志可能重叠。历史 NavTrain 日志均可能有既往训练曝光。
- [主配对](mf8-repeat-paired.json)及[补充对比](repeat_validation.json)按来源日志和训练种子交叉配对重抽 4,000 次，单种子只重抽来源。未对多重比较校正。三种子、少量来源只用于研发。旧路由概率与场景真值的对比以轨迹库是否见证为准。未见证不表示动作不可行。
- 每帧每臂 57 次。单轨独立请求一次。另八类共用同一初始基础随机数与五步创新，先验臂按类别变换初噪。随后均分、Top-3、单类各用相同 16 个独立键。回放按场景合并，失败不补。F 要求 NC、可行驶区域、TTC、舒适、方向均至少 0.999999。NC 均值为原始分数。池最高分只取 F 通过者，空池记零，并另报非空率。单轨始终用第一条独立请求。
- 每个请求的控制矩阵行对应请求类，列为真实跟踪后 0–7 类和未通过 F，原始计数未按日志加权。witness_matrix 只保留同帧有该类见证的请求。hit 只在至少一类有见证的帧上定义。pair 对至少两类有见证的帧计算 h(h−1)/[n(n−1)]。h 为同一随机带上按要求执行且通过 F 的见证类数。pair 不能当作至少两类命中的帧比例。计划命中不要求 F，故与 hit 的差异含约束失败。实际计划到跟踪的类别变化另报。见[分类指标](repeat_classes.csv)和[键间稳定性](same_weights_two_keys.csv)。
- [八折训练内校准](calibration.json)每次按日志完全隔离，重新拟合高斯、路由器和类别轮换适配器。每帧每类一次独立试探用于学习每类路由置信度与严格命中率，另随机指定一类独立采 16 次测首次命中。分箱边缘为 0.02、0.05、0.10、0.20、0.35、0.50，相邻小箱合并到至少 50 个训练帧。覆盖规则先给平均命中率至少 0.10 的类各一条，无符合者回退 Top-3。对照公式用 p(1−p)ⁿ。实测方案按训练日志外的 16 抽曲线把边际增量单调化，按高低两层分配，[分层计数](marginal.json)公开。校准为探索性估计，稀有类没有逐类外推。异质性与置信度分箱都会影响独立外推，不能据此断定噪声本身相关。
- [附加调度](p2_allocations.csv)仅用类别轮换模型种子 19，另取键 239 的均分参考 16 槽，与 91、137 独立。先用它定义已见类。救回为空参考找到首个 F 通过者。类内增益为已见类合并最优减参考最优，新类增益为新类超过合并后已见类最优的正差。无参考时这两项对全分母贡献为零。严格新增要求同时达到 0.90 并高出至少 0.02，另列 0.01。补充调度的特权单类根据独立参考最佳执行类选取，空参考回退概率最高类，需额外 16 次，不能参与同成本排名。相同键先在原帧配对，键间取平均后按日志重抽。两键稳定命中要求同一类别在两次都达标。额外 8 类同噪声请求重放核对 balanced 与 intent 的计划、跟踪、F 和分数，调用原地图车道走廊查询，歧义、保持和改变分报。走廊改变不能代替变道权限认定。
- [运行清单](manifest.json)中节点命令时长、每臂模型时间、评分时间有重叠。每臂 train_s 包含适配器初始化、反向和保存，total_s 另含生成与回放。加载、缓存、启动检查及路由训练另计入节点任务墙钟。每层嵌套计时不能相加解释为端到端时间。类别曝光为丢弃条件前，空类包括 GT 回退。训练损失的目标噪声随臂不同，绝对值不能直接排名。所有原轨迹、模型、逐帧分组与日志留在受控环境。
