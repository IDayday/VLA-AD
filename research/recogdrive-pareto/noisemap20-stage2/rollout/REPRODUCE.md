# 复核与复现

保留同级 grpo 目录，在本目录执行 `python -IB verify.py`，仅需标准库。该程序重算预定设置的唯一变动、训练调用数、权重关联、差中差、匹配覆盖与统计文件摘要。

受控重跑先按[标准 GRPO 的步骤](../grpo/REPRODUCE.md)完成环境与对照。沿用其 W、GC、S2、GCACHE 等变量和冻结的原始 SFT 文件。W 是标准组的私有输出根目录。将 FW 指向全新的私有实验目录。训练端 4 个评分进程与 2 个输入线程，单设备串行累积 16 个四帧组。平均分与每步曲线位于 public，训练时保留完整优化器。原配置参考、教师、对数概率计算与部署温度均固定。先验的张量对齐核验在 D0 与无请求 B 上运行，A 与 B 共用无请求实现。每臂首两次及每 256 次检查快速评分与原评分，三个 192 步训练各完成 56 次同帧核对，均没有触发回退。

```bash
set -euo pipefail
umask 077
cd "$S2/rollout/code"
mkdir -p "$FW"/{public,eval}
for a in D0 B
do
    python -Bu paired_floor.py "$FW" parity "$a"
done
for a in D0 B A
do
    python -Bu paired_floor.py "$FW" train "$a" --steps 192
    python -B "$GC/pilot/training_record.py" "$FW" "$FW/public" "$a"
    cp "$W/eval/$a"-0-*.npz "$FW/eval/"
    for n in 32 64 128 160 192
    do
        python -Bu "$GC/pilot/pilot_eval.py" generate "$FW" "$a-$n"
        CUDA_VISIBLE_DEVICES="" python -Bu "$GC/pilot/pilot_eval.py" score "$FW" "$a-$n" --workers 18
    done
done
arms=(D0-128 B-128 A-128)
for rank in $(seq 0 7)
do
    python -B "$GC/pilot/pilot_pool.py" "$FW" "$rank" 8 "${arms[@]}"
    python -B "$GC/pilot/repeat_pool.py" "$FW" "$rank" 8 "${arms[@]}"
done
(
    export CUDA_VISIBLE_DEVICES="" WORKERS=14
    cd "$FW/pools"
    python -B "$R/code/score_curve.py" "${arms[@]}"
    cd "$FW/repeat"
    python -B "$R/code/score_curve.py" "${arms[@]}"
)
python -B compare.py "$FW" "$W"
python -B matched.py "$FW" "$W"
```

每组 192 × 64 × 16 次训练候选，新增共 589,824 次。原配置复用已归档结果。第 0 步复用同一初始权重的单轨。单轨新增 3 × 5 × (256 × 4 + 992 × 2) 次部署。第 128 步三组的控制和覆盖另作独立回放。D0 每帧 145 条，A 和 B 每帧各 81 条。小组实际生成含开发与转弯的 512 帧，复核另有 992 帧。只在自然复测组 256 帧及复核组报告表内结果。单轨分数、训练候选、控制池得分均分开计算。
