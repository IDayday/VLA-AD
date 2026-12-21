# 服务器执行单　先复用旧池，后决定是否重新回放

[研究判断和公式](README.md) · [上一轮数据口径](../noisemap24-intent-results/REPRODUCE.md) · [实测归档](../noisemap24-intent-results/runs.json)

**固定 D0、Dense4096、16 条、8 类各 2 条和三种子。首批只跑两项诊断、四次拟合和内验证。** 全部以 11967f0 为数据版本。私有目录沿用环境，原始文件只读。结果另建目录，避免覆盖或把权重、逐条轨迹、token、绝对私有路径上传。

## 0　先锁口径

在原服务器环境中，G 为本分支 Git 根，OLD 为 1c8aeb4 对应 23 的私有归档，NEW、Z、P1、NAV8、FEATURE_LOCAL 沿用 24。R24 必须指向上次真实运行根目录，含 fresh、D_flat、D37_flat、D71_flat 及另六个主臂。示例按旧任务单默认位置填写，若上轮换了位置，以归档摘要为准。

```bash
set -euo pipefail
umask 077
export G P1 NEW Z OLD QROOT NAV8 FEATURE_LOCAL HIGH IL_CKPT BANK_ROOT METRIC_ROOT
export P="$G/research/recogdrive-pareto"
export R24="${R24:-$(dirname "$P1")/intent-scorer24-run01}"
export OUT="$(dirname "$P1")/decision25-run01"
cd "$P/noisemap25-decision-audit"
test -d "$R24/fresh" && test -f "$R24/D_flat/best.pt"
test -f "$OLD/recovery/rebuilt/labels.npz"
bash run.sh check
bash run.sh union
CUDA_VISIBLE_DEVICES=0 bash run.sh components --batch 8
```

- check 可脱离私有环境单独运行。复核 15 组旧汇总、[新算术](evidence.py) 和 11 项合成测试。
- union 直接比对十份赢家存档、同池标签、划分摘要及原 S 区间。报告每个种子的四赢家事后上限、均值、九新加一旧的并集、损失重叠、全体一致但选错的损失。mean_seed.union_S 点估计应 ≤90.26637。all9_plus_parent 不受这个上界约束。distinct_slots 是槽位个数。fixed_parent_groups 是父模型固定严重、中等、其余三组的全体加权净变化，三项加和必须等于总变化。only_rescue_ceiling、except_rescue_ceiling 给出两种事后修复范围的区间。
- components 无需新仿真。要求 checked_live 的两个键均为真，复原父 Q 的 S=88.80283 和原统计，全部替换得 96.56397。先检查槽位、摘要和分数一致，再读结果。返回 NC、DAC、NC+DAC、TTC、EP、NC+DAC+TTC、全替换和全部 32 个子集的 S、ΔS、F、W90、gain/harm，以及五项 shapley_S。核对贡献之和等于 7.76114。按最高两条预测的分差 <1、[1,5)、≥5 分分别报损失，标明有 ≥90 而交付 <60 的样本中，所有好解预测都 <60、<80、<90 的占比贡献。阈值嵌套，不能加总。所有真值替换仅限分析。
- 发现身份、键、候选槽、精度不一致时先排查私有版本，记录错误和修复方式。不要用相近值替换或跳过核验。两项诊断不参与调训练参数。

## 1　种子 19 的完整先导

旧 flat 权重直接读取。direct 只去掉原分数加法，utility 只增加软选轨损失，both 同时改变两者，blind 在 direct 上遮蔽父预测输入。均按旧 flat 的样本顺序、宽度 128、batch 64、2,048 步、4 次验证。温度 0.05，新增项权重 0.5。训练 16,384 帧来自 R24，读取前三项摘要 rows、plans、outcomes 必须与 D_flat 一致。每臂独立单进程，不使用 DDP。以下示例用四张可见卡并行，可在一张卡上串行。

```bash
fit_seed() {
    local seed="$1" card=0 arm pid rc=0
    local -a jobs=()
    for arm in direct utility both blind; do
        CUDA_VISIBLE_DEVICES="$card" bash run.sh fit "$arm" "$seed" \
            >"$OUT/fit-$seed-$arm.log" 2>&1 &
        jobs+=("$!")
        card=$((card+1))
    done
    for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
    return "$rc"
}
fit_seed 19
CUDA_VISIBLE_DEVICES=0 bash run.sh inner
```

仅在中断且 last.pt 完整时用 `bash run.sh fit both 19 --resume` 等续训。每个 best.pt 都是该新模型自身的最高内验证 free_S，平手选早。inner-pilot.json 同时单列保持父模型的选择。禁止把回退分填成新模型成绩。内验证用原 1,646 帧和三轮换，每个模型的分数须复现其 fit.json。每个种子都报告实际候选、同父模型取优的上限及可分解损益。

**资源决策**。以下是行动阈值，不能当显著性或预期涨幅。若四个新臂相对父模型都不涨，且没有一臂的 joint_oracle 比旧 flat 的 joint_oracle 高至少 0.5，就先停同输入训练，交付两个诊断和先导，转入数据证据对照。若某臂增加可挖掘空间但实际退化，要同时报告 given_back。若继续，补齐整个矩阵，不只补表现最好的臂。单种子筛查失败不能作否定假设的论文证据。

## 2　固定协议复验

```bash
fit_seed 37
fit_seed 71
CUDA_VISIBLE_DEVICES=0 bash run.sh inner --full
```

读取 inner-full.json。三种子先在帧内平均，配对重抽日志。主比较为 both 减 Dense4096。副比较为 direct−flat、both−utility、utility−flat、both−direct、blind−direct 和交互项。不要用多次比较的最高点替代主比较。若 37、71 两次复验方向与 19 不一致，单列分歧。报告以下决策依据。

| 观察 | 优先解释与下一步 |
|---|---|
| 去旧加法后 gained 明显增加，given_back 不增，交付上升 | 当前残差读出影响改选，进入同池复算 |
| 同一读出加选轨损失后收益可重复，且无新增大错 | 保留该目标，检查上升是否仅在旧赢家附近 |
| joint_oracle 上升，但交付不升或门控恶化 | 新模型提供互补选择，缺少识别何时换轨的证据，优先补事件或时序特征 |
| 全部变化很小，分量替换对 NC/DAC/TTC 敏感 | 暂停同质重训，准备真实历史与重复当前帧的匹配对照 |
| 主要是 EP 替换有效 | 排除安全门控对 EP 的泄露，另算双方 NC、DAC、TTC 均通过的分差 |

每次给出 S、W90、F、W、WS、changed、changed_request、gained、given_back、joint_oracle、large_loss、bias 和四个损失分项。rescue_delta、mid_delta、rest_delta 按父模型固定分组，合计等于 S 变化。new_collapse 是原先交付 ≥60、池中有 ≥90、新交付 <60 的全体占比。inner 的 gate_loss 等是相对满分的分项，开发池的 net_* 是相对同池最佳，分别报告。

## 3　只有通过内验证才扩大评测

inner_point_screen 仅按相对父模型平均 ΔS>0 且 ΔF、ΔW、ΔWS 不低于 −1、−1、−0.5 作预算筛查。both 为主，若没有通过就保留原模型。其他通过者标为探索性。先锁定臂、三种子权重哈希、采样键和 free 读出，再看开发池。不在开发面板更换检查点、权重、温度、掩码或阈值。

```bash
arm=both
for seed in 19 37 71; do
    ref="D${seed}_flat"
    if [[ "$seed" == 19 ]]; then ref=D_flat; fi
    CUDA_VISIBLE_DEVICES=0 bash run.sh pool "$arm" "$seed" --other "$R24/$ref" --batch 8
done
```

若已预先决定跑现场，三种子都跑，不能按上面三个点筛选。现场执行入口示例使用单设备单分片。多卡按上一轮方式改为各卡不同 rank、相同 world，全部完成后再 score。

```bash
for seed in 19 37 71; do
    ref="D${seed}_flat"
    if [[ "$seed" == 19 ]]; then ref=D_flat; fi
    CUDA_VISIBLE_DEVICES=0 bash run.sh generate "$arm" "$seed" --rank 0 --world 1
    bash run.sh score "$arm" "$seed" --workers 14
    CUDA_VISIBLE_DEVICES='' bash run.sh compare "$arm" "$seed" --other "$R24/$ref"
done
```

独立生成和回放才记作真实交付。对照[原导出代码](../noisemap24-intent-results/code/export.py)核对每个赢家槽位、八点轨迹和九项标签。先在每个场景键上平均三种子，双键在帧内平均，再等权重抽日志 10,000 次，报告 95% 区间。对照 Dense4096、原 flat、D0 和 A，分别注明 K。D0 的 F/W/WS 配对差下界分别 ≥−1/−1/−0.5 才通过保护。再用预留独立日志作一次锁定确认。13 条反复使用的开发日志只用于诊断。任何用真值重排的数值均不填入真实成绩列。

## 4　交付

在同分支新增 noisemap25-decision-results，按实际完成阶段提供 README.md、运行参数与版本摘要、union.json、components.json、inner-pilot.json、可用时的 inner-full.json、每臂 fit.json 及实际产生的 pool.json、actual-16.json。记录未运行的阶段和触发条件。只提交脱敏汇总、重算脚本与哈希。不要覆盖历史结果。
