# 服务器任务书　先并行启动，再分别判断

> **2026-12-20 更新**　课题一按[完整 Stage 2 多解与意图监督任务书](../noisemap19-intent-sft/SERVER_CODEX.md)执行。以下冻结 C2 的训练和分数门槛仅保留为历史记录。课题二继续按原安排并行。

在 IDayday/VLA-AD 的 research/recogdrive-experiments 分支，从 research/recogdrive-pareto/noisemap19-intent-v2 运行。沿用[旧七臂受控环境](../noisemap19-intent-learning-results/REPRODUCE.md)。**优先并行启动 A、B、C，任何一路的数据缺失不阻塞另外两路。** 不重造轨迹，不改生产训练、默认部署或旧归档。下列命令使用 Bash。保留 GPU、依赖版本、日志与脚本所在提交。

## 通用约定

- WORK 为全新、仓库外的绝对路径，V1_WORK 指上轮私有 WORK，不能指向公开 release。PILOT82 下有 samples.json，LAST 下有 roads、acohort.json。三者与新 WORK 分开。A 只需要旧八折缓存和 PILOT82。
- 运行 P1 沿用原生 VLA-AD 的 PYTHONPATH、LAST、PILOT82、BANK_ROOT、NOISE_INPUT、ARCHIVE_ROOT、TRAIN_FEATURES、METRIC_ROOT、IL_CKPT、C2_CKPT、NUPLAN_MAPS_ROOT、OPENSCENE_DATA_ROOT。C2 仍取第 15,000 步。使用新标签库时，LABEL_ROOT 指向含 COMPLETE.json 和 execution 分片的私有目录。见[索引复现](../noisemap19-intent-labels/REPRODUCE.md)。
- 所有变量按所在节点的既有路径 export。CPU 检查需 Python ≥3.10 和 NumPy。P1 和 P2 评分使用旧 VLA-AD 环境。P2 生成使用独立的官方环境。每进程独占一张可见卡，不并发修改同一模型的采样器。输出使用新路径，断点只复用已完整校验的阶段。

~~~bash
set -euo pipefail
unset PYTHONOPTIMIZE
umask 077
: "${WORK:?}"
[[ "$WORK" = /* ]]
mkdir -p "$WORK"
export CODE="$(pwd)" WORK
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
python -B check_cpu.py
(cd ../noisemap19-intent-learning-results && python -IB verify.py)
(cd ../intentcoverage19 && python -IB verify.py)
(cd ../noisemap19-intent-labels && python -IB verify.py)
~~~

## A　立即读回旧实验，无需 GPU

~~~bash
python -B retry_oof.py --work "$V1_WORK" > "$WORK/paired-retry-oof.json"
bash p2_pipeline.sh archive cal
~~~

第一行读 crossfit-0 到 crossfit-7 的 held.npz。自动核对抽取的随机类、来源日志隔离和全部五个历史累计计数。主读数为 1、2、4、8 次失败后同帧独立重试对随机换类及换最高其他类，另列首类本为 Top-1、有多少日志和帧。若旧交叉拟合缓存已清理，可依照[原命令](../noisemap19-intent-learning-results/REPRODUCE.md)仅在单独工作区重建 crossfit，同时继续 B、C。第二行另需 LAST。旧多解库中请求已见类必然匹配，缺类按空槽记零，均匀概率下 Top-1 固定选第 0 类，参照已包含全部已见类。该命令只作接口正对照，其 NC、严格新增和调度排名不得报告为模型结果。

## B　课题一，冻结检查点干预与新训练可同时跑

**B1**　V1_WORK 内保留 mf8-repeat-19 等原合并目录名及其所指向的 shards。不要把公开 weights.json 当作权重。单独设置 CUDA_VISIBLE_DEVICES 和原 C2 环境。

~~~bash
export SLOT=B PG_MICROBATCH=2 NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
python -B probe_v1.py --run "$V1_WORK/mf8-repeat-19" --limit 2 --out "$WORK/probe-smoke.json"
for s in 19 37 71; do
  python -B probe_v1.py --run "$V1_WORK/mf8-repeat-$s" \
    --arms c2,intent,prior,joint,balanced --out "$WORK/probe-$s.json"
done
~~~

先读 replay_max_abs，原布线复现误差过大必须定位。对照 [P1](P1.md) 逐种子报告，不把一组检查点内多次采样当作独立训练种子。错配的两套评分是相同的物理轨迹。若成本受限，先完成种子 19 全部干预。

**B2**　V2 的新七臂默认为 c2、intent、center、scene、retain、equal、quality。每臂独立从同一初始化训练，单进程可顺序跑齐。不同训练种子及 legacy 与 bank 可分卡并行。保留三种子与两个独立评测键。

~~~bash
RUN_ROOT="$WORK/smoke" bash launch_v2.sh --mode smoke
RUN_ROOT="$WORK/pilot" bash launch_v2.sh --mode pilot --data legacy
python -B report_v2.py "$WORK/pilot" > "$WORK/pilot-paired.json"
RUN_ROOT="$WORK/bank-smoke" bash launch_v2.sh --mode smoke --data bank
RUN_ROOT="$WORK/bank2048" bash launch_v2.sh --mode pilot --data bank --limit 2048
python -B report_v2.py "$WORK/bank2048" > "$WORK/bank2048-paired.json"
~~~

smoke 取 16 训练、4 开发、2 轮。比较阶段固定 batch=4、8 轮、AdamW .001，λ=1，末轮，开发键 43/73。legacy 对齐原始训练 718 帧，须核对 intent 的键 43 与 v1 pilot。新库用训练折按日志均衡取样，不引入开发或复测日志。记录 teacher_pass、train_empty、每轮各类曝光、训练时间和教师成本。所有空码一致性只作实现检查。每个模型每键每帧 1 次独立自主单轨、8 次同噪干预、16 次均分。单轨禁止用额外 24 条择优。

**B3**　开发阶段确定配置并写入 decision.md 后原样复测。即便开发无正向结果也保留全部臂和负结果。下列为 legacy 基准。bank2048 通过开发质量检查后，在独立输出路径加 --data bank --limit 2048，禁止混合不同训练配置出一个区间。

~~~bash
for s in 19 37 71; do
  RUN_ROOT="$WORK/repeat-$s" bash launch_v2.sh --mode repeat --seed "$s"
done
python -B report_v2.py "$WORK"/repeat-{19,37,71} > "$WORK/repeat-paired.json"
~~~

固定评测键 91/137，先帧内平均，再来源日志与种子配对重抽 4,000 次。报告 natural、turn_only，包含 stable_two 原始分母和每种子分子、双键交集 pair、前后四类分层、单轨 PDMS/F/NC、丢失和新增、零分、均分池。若需声称真实变道，复用[原走廊复查代码](../noisemap19-intent-learning-results/src/)对匹配 4/6 的输出另做走廊保持、改变、未知和许可复核。当前主脚本只输出运动代理。

## C　课题二，独立公开策略

按 [MF_SETUP.md 第一节](MF_SETUP.md) 获取固定上游版本、LFS 权重和独立官方环境。使用以下编排时替代该文第二节的手工导出。可分别开两个 shell，指向相同 CODE 和 WORK。先在单独临时 WORK 的两个 shell 均 export LIMIT=2，完整跑一遍 cal 的 tokens、export、score 和 analyze。确认首帧官方前向、单条对批量、评分一致性全部通过。之后换新 WORK，两个环境均 unset LIMIT，开始正式开发。

**VLA-AD 环境**只需 PILOT82 生成清单。评测还需 METRIC_ROOT、旧地图和 V1 的 navsim 等环境依赖，不读取 C2 权重或多解标签。生成环境另需原相机和 LiDAR，单有视觉特征缓存不够。

~~~bash
cd "$CODE"
for f in cal train; do bash p2_pipeline.sh tokens "$f"; done
~~~

**官方 MF 环境**使用 MF_SETUP 的 MF、NAVSIM_DEVKIT_ROOT、OPENSCENE_DATA_ROOT、PYTHONPATH，先跑 cal。

~~~bash
cd "$CODE"
python -B mf_export.py --repo "$MF" --check-only
for f in cal train; do bash p2_pipeline.sh export "$f"; done
~~~

**回 VLA-AD 环境**。cal 导出完成即能开始评分与分配分析。train 只需键 91。每个分折评分重放真实轨迹，不使用官方最终打分头的分数。

~~~bash
cd "$CODE"
bash p2_pipeline.sh score cal
bash p2_pipeline.sh analyze cal
bash p2_pipeline.sh score train
bash p2_pipeline.sh router cal
~~~

开发 167 自然帧×384 条，训练 570 自然帧×128 条。检查 cal-search.json 内的参考余地、四种配额、retry_or_switch 和 retry。cal-router.json 是三种子每臂 1,600 步的有限池实验，使用相同帧序列、16 帧×16 槽。每个学习曲线点按期望及 Top-1 顺序报告回报、F 和 NC。独立模拟成本、缓存重用次数和策略逻辑查询数分列。锁定设计后再对 eval 263 自然帧按相同顺序执行 tokens、export、score、analyze 和 router，复用原来的 train-91.npz。不要向模型传评测支持掩码。解释边界与真实多步 RL 后续要求见 [P2](P2.md)。

## D　提交要求

在原分支新增独立结果目录，附命令、依赖与设备、输入版本摘要、模型和代码哈希、分母、失败计数、真实耗时、匿名配对汇总、所有种子学习曲线和可独立运行的复核脚本。注明哪些是原始实测、旧缓存重算、预计算有限池学习或真实新增生成。没有运行的项目注明具体原因，不用合成结果占位。不要上传原始 token、道路日志、权重、场景级数组、私有路径或整个 WORK。发布前检查候选回放与分类一致、折间隔离、评测零分和成本完整。
