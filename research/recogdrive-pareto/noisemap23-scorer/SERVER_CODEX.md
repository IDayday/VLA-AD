# 服务器任务单　先验证评分，再改变生成

[研究依据与判别逻辑](README.md) · [原实测环境](../noisemap21-direct-results/REPRODUCE.md) · [入口](run.sh) · [数据](records.py) · [训练](learn23.py) · [缓存](cached23.py) · [现场](eval23.py)

执行本目录，替代 noisemap22 的 build、fit、audit 矩阵。只沿用其旧结果核验与精确重建脚本。课题一只跑 V1，不训练 RL，不在 NAVTEST、NAVHARD 或外部开发日志上选参数。新成绩待服务器回传。

## 0　保持输入只读

重新使用 2cf6a9b 的私有环境，包括 NumPy、PyTorch、原 ReCogDrive 和回放依赖。路径全部为绝对路径。G 是原分支仓库，P1 是原训练根，NEW 是 fc35ede 存档，Z 是完成 2cf6a9b 的私有根，含 main/models/top1、main/live、view/direct。NAV8 是原始候选表目录。HIGH 是原高分目录，其上一级有 v1.npy 和 merged.json。FEATURE_LOCAL 存放原 vision.dat、small.dat、complete。沿用原 QROOT、IL_CKPT、BANK_ROOT、METRIC_ROOT。若缺 view，按原实测环境说明由 restore.py 在另一路径建立兼容只读视图。

```bash
set -euo pipefail
umask 077
export G P1 NEW Z QROOT NAV8 FEATURE_LOCAL HIGH IL_CKPT BANK_ROOT METRIC_ROOT
export P="$G/research/recogdrive-pareto"
export OUT="$(dirname "$P1")/d0-scorer23-run01"
cd "$P/noisemap23-scorer"
mkdir -p "$OUT"
bash run.sh check
bash run.sh expand plan --limit 26222 > "$OUT/plan.json"
bash run.sh bank --count 16 --epochs 10 --seed 19
```

check 应通过旧回传复验、历史 Edge 摘要和本轮 19 项 CPU 测试。bank 是独立的 CPU 统计作业，可与首轮训练并行。若库文件不可用，第一轮不依赖库。按[质量说明](QUALITY.md)并行制表，只回传两份 dose，不启动 SFT。旧 D0 的标签、轨迹、场景输入或日志切分指纹不匹配时停止相应分支，排查路径。禁止跳过校验或把另一个模型的缓存拼入。

## 1　首轮固定四组

在同一机器先跑单 GPU 冒烟，随后按可用资源启用单机多 GPU。NPROC 只控制训练进程数。64 为全局批量，卡数须整除它。先用同一 NPROC、种子、验证间隔和步数跑完四组。若显存不足，在全部对照中一致减小批量并反比例增加步数、预训练步数、验证间隔，记录差异。全 token 读盘较重，每次 2,048 × 64 次取帧的原始视觉数据约 1.13 TB，另有验证。用本机缓存，观察共享内存与 I/O，必要时 `--workers 0`。进程数大于一时先验证 DDP 能完成验证和保存。

```bash
NPROC=1 bash run.sh fit smoke --steps 2 --interval 2 --batch 4 --eval-batch 4 --workers 0
export NPROC=4
bash run.sh fit smokeDDP --source narrow --pre-steps 2 --steps 2 --interval 2 --batch 8 --eval-batch 4 --workers 0
bash run.sh fit MeanParts --memory mean --recipe parts
bash run.sh fit FullParts --memory full --recipe parts
bash run.sh fit FullScalar --memory full --recipe scalar
bash run.sh fit FullChain --memory full --recipe chain
```

如只用单卡设 NPROC=1。无库可把 smokeDDP 的 narrow 改为 repeat。冒烟也会走完整内验证流程，不计成绩。每个训练目录首次必须不存在。中断后仅在 last.pt 存在时使用相同参数加 `--resume`，它核对训练配置与行顺序。完成后核对 fit.json 中 complete 为 true，保存 run.json、dose.json、fit.json、两个检查点的 SHA256、软件版本、峰值显存和耗时。dose 按全局确定性批次重建整程读数，未完成不要当作已执行。预训练和主训练的去重数分别统计，不要简单相加。

| 比较 | 检验的问题 | 主要读数 |
|---|---|---|
| FullParts − MeanParts | 未池化序列是否支持更准的条件判断 | 同标签同参数量，K=1 和 K=16 分开，看跨日志交换序列的下降 |
| FullParts − FullScalar | 分项训练和公式组合是否优于直接总分 | 只把 K=16 作为目标对照。两路都用同一 V 标签，K=1 仅反映共享投影迁移 |
| FullChain − FullParts | 用同一候选真实 NC、DAC 加权后，能否减少严重高估 | 公式相同，观察交付 S、可避免低分、门控与进度欠分 |
| FullChain − FullScalar | 条件分解能否超过同样以期望 S 为目标的简单回归 | 若持平或落后，保留简单基准，不能声称理论保证有限样本收益 |

默认宽度 256、四层、AdamW 2e-4、权重衰减 0.01、10% 预热加余弦、裁剪 1、种子 19、主阶段 2,048 次更新。按日志等权，6,546 帧拟合，1,646 帧内验证。每次每类从三键取两条给 Q，三次轮换覆盖三种配对。V 总是用全部三键的类均值。每 512 步用固定三种轮换做内验证，K=1、16 各按实际硬选择 S 保存最高的 one.pt 和 pool.pt，平手取早。公式主读出 α=0。两份权重可能来自不同步，须各报步数，若声称单一权重兼顾两种预算需另做同一步比较。

**预先固定** FullParts 为迁移基准，FullChain 为新方法主对照，优先做这两组的真实调用。FullScalar 和 MeanParts 同样要完成训练与缓存评估。外部开发集只用于诊断。若要选最好配置，先用内验证冻结选择记录，不能看过开发集再指定主假设。

## 2　缓存与真实调用分开

缓存从旧 D0 的 48 键构造。前 32 键四次锁定 8×2 同池，后 16 键估 K=1 期望。期望和现场 91/137 两键结果分两表。交换检测只替换来自其他日志的 VLM 序列，保留自车和几何，可能导致不自然组合。下降说明依赖该输入，不能证明使用了正确的物体或因果关系。

```bash
bash run.sh cache FullParts --other "$OUT/MeanParts" --other "$OUT/FullScalar"
bash run.sh cache FullChain --other "$OUT/FullParts" --other "$OUT/FullScalar"
for tag in FullParts FullChain; do
    for k in 1 16; do
        bash run.sh generate "$tag" "$k"
        bash run.sh score "$tag" "$k" --workers 14
    done
done
for k in 1 16; do
    bash run.sh compare FullParts "$k"
    bash run.sh compare FullChain "$k" --other "$OUT/FullParts"
done
```

generate 默认一张卡。多卡改为每卡各一个进程，设好 CUDA_VISIBLE_DEVICES，传 `--rank 0 --world 4` 等，四个 rank 均完成后再 score 一次。每臂每档 512 个决定，K=1 解码 512 次，K=16 解码 8,192 次，每档只将 512 条最终轨迹回放。计时含新评分器和逐槽生成，不含 VLM 特征提取或模拟器。旧版用三种子集成，新版单种子为首轮筛查。新旧差不能解释为单一改动，主结论依靠同期匹配对照。

真实 91/137 全池需额外复原一次。此步骤可与训练并行。只重建与核验，不在 22 训练模型。恢复目录已存在时复用成功的步骤，不要重复写入。

```bash
(
    cd "$P/noisemap22-scene-value"
    export OUT="$OUT/recovery"
    bash run.sh previous
    bash run.sh recover
    bash run.sh rescore --workers 14
    bash run.sh report
)
bash run.sh pool FullChain --other "$OUT/FullParts" --other "$OUT/FullScalar" --other "$OUT/MeanParts"
```

检查原三臂的获胜槽位、轨迹、标签和 8,192 条全集指纹。若复原失败，单独报告原因，缓存与新生成的交付核验可以继续。pool 的主读出要同现场同权重同键点数比对。若不同，检查批推理精度、近似平局、候选顺序和随机数流，保留两套结果。不得将缓存上限或批量选择直接写为实测部署分数。

## 3　固定训练预算检验扩量

优先跑以下三臂。即使新目标暂时落后，也统一用 FullParts 作数据量对照，避免同时改变数据和目标。无预训练参照为首轮 FullParts。预训练只更新 Q 及共享投影。预训练结束重置优化器和日程。其后 2,048 步仍用原 D0。候选库不能代替某请求在冻结生成器上的真实行为分布。

```bash
for source in repeat narrow wide; do
    bash run.sh fit "Pre_$source" --source "$source" --pre-steps 1024 --recipe parts
done
bash run.sh cache Pre_narrow --other "$OUT/Pre_repeat" --other "$OUT/FullParts"
bash run.sh cache Pre_wide --other "$OUT/Pre_narrow" --other "$OUT/Pre_repeat" --other "$OUT/FullParts"
```

- 每臂预训练 1,048,576 个候选输入，后续 2,097,152 个 D0 候选输入。repeat 重读旧 D0，narrow 同 6,546 帧但换成[已有库](BANK.md)，wide 同一批允许的训练日志，增加可用帧。repeat 与无预训练的对照含额外更新和日程。narrow 与 repeat 同时改变候选多样性和来源。wide 与 narrow 同时改变场景密度和每帧重复次数。不能宣称纯粹的样本量定律。
- 看 dose 里实际涉及的不同帧、日志、条目、总曝光，内验证学习曲线、主指标与误差分解。若 wide 的收益仅见于预训练损失，优先检查分布偏移。若有稳定迁移，再做 `bash run.sh fit Mixed --recipe parts --mixed`，额外 16 条库轨迹单独前向，权重 0.5。该臂增加了输入和计算，单列。
- **分布内扩量单独做**。若预算只够做一次扩量，且首要问题是 K=1，优先下方 Dense。它是这里直接增加 V 真实监督场景的方案。先验证 8 帧，再继续。详见[分片与成本](EXPAND.md)。

```bash
for n in 8 26222; do
    bash run.sh expand plan --limit "$n" > "$OUT/extra-plan-$n.json"
    bash run.sh expand generate --limit "$n"
    bash run.sh expand score --limit "$n" --workers 14
    bash run.sh expand verify --limit "$n" > "$OUT/extra-verify-$n.json"
done
bash run.sh fit Dense --extra 26222 --extra-dir "$OUT/extra" --recipe parts
bash run.sh cache Dense --other "$OUT/FullParts"
```

Dense 用 32,768 帧、相同总步数和全局批量，主阶段恰好四遍。若仍在上升，追加 FullParts 与 Dense 各一组从头 4,096 步的对照，不能只延长大数据臂。预训练三臂及 Dense 的确认实验均按第 2 节对各臂执行 generate、score、compare 和 pool，使用同期参照。真实收益与基线差很小时，先补种子 37、71 的成对重复，不能用一个种子的一次胜负决定扩量。

## 4　回传、验收与下一步决策

- 可回传旧值复核、bank、plan、剂量、每步汇总、缓存与现场对比、哈希、运行时间、失败记录。只提交脱敏统计和执行说明。保留原始特征、索引、逐轨结果、噪声、日志 ID、检查点在私有目录。独立目录记录本次提交号、实际命令、环境、种子、选点规则及未执行项。
- 主要终点为真实交付 S，固定 91/137 两键先帧内平均，13 条日志等权，按日志做 10,000 次配对 bootstrap。报差值与 95% 区间，单独列各训练种子。初筛含多重比较，13 条日志不足以证明普适性。确认配置用未参与选择的独立日志或锁定后单次 NAVTEST，再讨论超过 A。K=1 至少对旧 MSE-1、D0、A、IL，K=16 至少对 Direct-16、MSE-16、MSE-1、A。若同配置的 live1 已完成，K=16 还会自动配对该配置的单次生成结果，跨预算不比较同槽。
- 保护条件沿用旧口径。相对 D0 的 F、W 配对差下限均 ≥−1 个百分点，WS ≥−0.5 分。另报 NC、DAC、TTC、进度、舒适与方向失效情况。A 和 IL 没有请求语义。未经保护核验不替换主模型。单次真实增益、意图执行率、覆盖三项各报。冻结且固定请求的 16 条候选覆盖按构造相同，评分器只能改变命中和交付。
- cache.json 和 pool.json 读 `class_loss`、`within_loss`、`forced_W_cost`、`capture` 或 `capture_pct`、`net_*`。forced_W_cost 为有 W 解时强制选最佳 W 解损失的 S，无 W 时回退最高 S，另报 has_W。`missed90_loss`、`no90_loss`、`already90_loss` 相加等于真实 regret，分母是全部场景。`rescue_below60` 是有 90 分解却交付低于 60 分时的全样本欠分。`missed_top4` 与 `reachable_top4` 把漏选拆成前四已经丢失和前四仍可救回。pool 的 switch 固定另一臂类内或选类规则做对称分解，并核对两项之和。
- 若主要坏解已排在前四之外，优先修场景与候选交互。前四有好解却经常错选，再考虑小集合精排。若换场景有影响却真实 S 不涨，不能认定信息充足。若 S 上升但 W90 降，检查是否靠请求执行偏差获利。若分布内扩量提高 V 但 Q 不变，检查类内两条的排序与严重误选，再决定是否做真实未来监督。所有改变 D0 权重的试验都必须重新生成对应标签。

本地验证覆盖 CPU PyTorch 合成数据、全尺寸前后向、训练与检查点、缓存选择、分项恒等式、分片和时间表。未用真实私有数据训练，未验证 GPU、跨进程通信或 NAVSIM 回放。先完成冒烟，遇到不兼容请保留错误与最小复现。
