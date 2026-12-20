# 服务器执行单　先量化裁剪损失，再训练意图评分器

[问题与模型](README.md) · [旧环境](../noisemap23-scorer-results/REPRODUCE.md) · [脚本](run.sh) · [评分模型](scorer24.py) · [拟合](fit24.py) · [评估](evaluate24.py)

优先级为第 0 步免训练、第 1 步复用已有标签、第 2 步独立采集再确认。新代码只优化 K=16。K=1 沿用冻结基线。不得拿已经生成的候选给只允许调用一次的路由器。上一轮四卡联合训练出现过停滞，本版每个训练任务只用一张设备，不启动 DDP。不同配置可单独调度。

## 0　复核与免训练决策

G 是原分支 Git 根。OLD 是 1c8aeb4 对应的私有输出根，含 FullParts、Dense4096、extra、recovery/rebuilt，以及相应 live1/live16。NEW 仍是 fc35ede，Z 仍是 2cf6a9b，P1 是原训练根。使用原 VLM 缓存与环境变量，OUT 另建在仓库外。旧权重、结果与划分只读。

```bash
set -euo pipefail
umask 077
export G P1 NEW Z OLD QROOT NAV8 FEATURE_LOCAL HIGH IL_CKPT BANK_ROOT METRIC_ROOT
export OUT="$(dirname "$P1")/intent-scorer24-run01"
export P="$G/research/recogdrive-pareto"
cd "$P/noisemap24-intent-scorer"
mkdir -p "$OUT"
bash run.sh check
bash run.sh routing --batch 8
bash run.sh fresh plan --limit 16384 > "$OUT/plan.json"
```

check 复核 23 的已提交结果、本次目标算术、11 项合成测试。routing 只用冻结检查点及已有 8,192 条轨迹，不用再解码或回放。它重算 one.pt 的生成前排序和 pool.pt 的真实候选评分。现场结果已有时核对赢家槽位、摘要和 88.80 的精确值。任何不匹配先排查旧目录、分片和计算精度，不能把近似复原填入正式对照。

先回传 routing.json，重点填两张表。

1. 8 个 Q 类内赢家与全局 Q 前 8 的最高 S 差、winners_oracle、local_loss、global_loss、winners_lost_W90、winners_keep1/3。只有代表上限足够高时才考虑压成八条。若上限低于 93，仍保留 free 对照。
2. m 取 1、2、3、4、8。各报 vM_S、delta、oracle、prune_loss、rerank_loss、keep1、keep3、lost_W90、vs_flat_oracle。keep1 和 keep3 指至少保留一条距离全池最佳不超过 1 分和 3 分的轨迹。lost_W90 是全体场景键中原有 W90 却被全部删掉的比例。另按八个请求报告实际分布。严禁将固定全池掩码当作重分配 16 个候选后的结论。

## 1　先利用已经付过仿真成本的数据

旧 FullParts 只用原 6,546 个拟合帧，故用它做冻结父模型。第二层使用原 extra 26,222 帧，有三键八类回放，不需新增仿真。已排除父评分器训练帧，仍共享原训练日志。**不能将这批标签用于拟合以 Dense4096 为父模型的误差校正器。** Dense4096 已用它们训练。D0 生成器在原 85,109 帧训练过，此处的分离仅针对两层评分器。

```bash
bash run.sh fit smoke --tier pilot --arm intent --batch 4 --eval-batch 8 --steps 2 --interval 2 --workers 0
for arm in plain flat pair intent; do
    bash run.sh fit "P_$arm" --tier pilot --arm "$arm"
done
```

- 单卡，批量 64，2,048 步，宽度 128，四头注意力，两层集合网络。AdamW，2e-4，衰减 0.01，预热 10%，余弦，裁剪 1，种子 19。每臂 2,097,152 个候选训练槽，不能当作独立标签。若内存受限可先设 `--workers 0`。验证每 512 步，原 1,646 帧三轮换，训练和验证按日志等权。冒烟也完成内验证。中断后用同一命令加 `--resume`，要求已有 last.pt 与相同数据和配置。
- 冻结父评分器，在全部 16 条上算 Q。新模型按 S 软标签 BCE、0.5 倍辅助项的平均 BCE 训练。plain 仅用这些。其余各臂再加 0.5 倍八个代表的 S 软标签 BCE，及带权代表间分差平方误差。flat 只有全局上下文，pair 加配对，intent 再加具体意图嵌入。辅助预测全部使用相同标签，评估时不读取真值。
- 主读出 free 保留 16 条。只按内验证 free 交付 S 选点，平手取早，锁定后再运行下列命令。leaders 复用同一权重强制每类仅父模型赢家可被选择，做机制诊断。所有臂首轮先按 19 固定，不用开发集挑 α 或检查点。早停依据、真实算力与耗时必须回传。

```bash
bash run.sh pool P_plain
bash run.sh pool P_flat --other "$OUT/P_plain"
bash run.sh pool P_pair --other "$OUT/P_flat"
bash run.sh pool P_intent --other "$OUT/P_pair" --other "$OUT/P_flat"
```

预注册比较按顺序为 pair − flat、intent − pair、flat − plain。主比较均用 free。每个 pool.json 同时包含相对冻结父评分器的变化、同一权重 free 与 leaders 的差、两种规则的切换分解。检查 leaders 相对父模型的 within_change 应为 0。若配对有正向趋势，再加 `--arm sham`，它把相隔四类的候选当伙伴。用 `--arm id` 检查不配对只加请求 ID 的效果。假配对有固定结构，只是负对照。

## 2　用最强 Dense4096 和独立的真实 16 槽再确认

先完成 8 帧，再扩大到 16,384。若只剩很少算力，优先回传第 0、1 步，不能把试验父模型的改进量直接加到 88.80。

[采集脚本](fresh.py) 从同一批拟合日志的剩余 34,930 帧取固定前缀，排除内验证日志、外部日志、原 6,546 帧和扩量 26,222 帧。按 91/137 部署的同一生成方式，独立随机键 24061907，每个槽位独立噪声，8 个请求各两条。只用原始提案作为评分器输入。全量不使用外部开发日志。每个块首帧逆序重评分，并以单条方式核验 3 个位置。16,384 帧需 262,144 条生成和 263,379 次含核验的评分。

```bash
for n in 8 16384; do
    bash run.sh fresh generate --limit "$n"
    bash run.sh fresh score --limit "$n" --workers 14
    bash run.sh fresh verify --limit "$n" > "$OUT/verified-$n.json"
done
for arm in flat pair intent; do
    bash run.sh fit "D_$arm" --tier dense --limit 16384 --arm "$arm"
done
bash run.sh pool D_flat
bash run.sh pool D_pair --other "$OUT/D_flat"
bash run.sh pool D_intent --other "$OUT/D_pair" --other "$OUT/D_flat"
```

8 帧单进程。扩量时可将 generate 改为每卡各跑 `CUDA_VISIBLE_DEVICES="$card" bash run.sh fresh generate --limit 16384 --rank "$rank" --world 8`，rank 从 0 到 7。全部结束后再 score。score 也可按相同原理独立分片，注意 CPU 总数。已完成前缀块会核验后跳过。需全量时 `--limit -1`，另建训练名称。pilot 和 dense 的父模型、标签与候选噪声机制不同，不能当作单因素扩量对照。主张额外数据有用时，再用相同训练帧和额外步数继续拟合原结构作计算量对照。

## 3　实测交付与独立确认

不使用外部池选择部署模式。真实解码只跑 free。按下列示例执行主组。若要比较 pilot 两个配置的实际效果，换为对应 P_ 名称即可。

```bash
for tag in D_flat D_pair D_intent; do
    bash run.sh generate "$tag"
    bash run.sh score "$tag" --workers 14
done
bash run.sh compare D_flat
bash run.sh compare D_pair --other "$OUT/D_flat"
bash run.sh compare D_intent --other "$OUT/D_pair" --other "$OUT/D_flat"
```

真实生成可同样使用 rank/world，每卡分片。每臂 8,192 条生成，只给独立回放进程交付的 512 条。compare 需 OLD 下同父模型的 live1 与 live16 归档。检查新同槽计划与真实结果完全一致，检查 live_minus_batched，非零时定位平局、dtype、批次与候选顺序。pool 是诊断，actual-16 是最终成绩。上一轮 K=1 专用权重保持不变，任何新 K=16 收益都不能改写 K=1 分数。

回传每臂 run.json、fit.json、pool.json、actual-16.json、父子权重摘要、训练时间与峰值显存、环境和失败情况。原始日志 ID、候选、逐条回放、噪声、缓存和权重不进 Git。每帧先平均两键，13 条日志等权，10,000 次配对 bootstrap。另用评分器种子 37、71 同期重复主对照。三种子不是三批独立场景。唯一独立确认在锁定协议后使用未参与调参的日志或完整 NAVTEST。开发面板不能代替正式榜单。

- 主终点为真实 S。另报 W90、F、W、WS、NC、DAC、进度、TTC、同池 regret、给定父模型的 gained 与 given_back、new90 与 lost90、rescue_below60、net_gate_loss、within1/3。相对 D0，F、W 配对差下限均 ≥−1 个百分点，WS ≥−0.5 分。未通过不能直接部署替换。
- pair 与 intent 需分别超过各自直接对照，才归因于配对与 ID。提升只发生在 plain 时，按额外场景读取或数据受益报告。若主要收益来自让某类从来不被选，查其 W90 供给及执行混淆。若 free 提升但 leaders 失败，保留全部 16 条。
- 本次在 CPU 上复验归档、合成训练和评估接口。尚无私有环境的新分数。真实采集、设备兼容性、吞吐与现场回放均须先小规模验证。
