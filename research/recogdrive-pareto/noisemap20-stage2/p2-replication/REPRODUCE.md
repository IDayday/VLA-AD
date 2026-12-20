# 第 100 轮路由学习复跑

先用 `python -IB verify.py` 校验打包的统计量和成本。复现完整运行需要[正式 SFT 环境](../../noisemap19-sft-results/REPRODUCE.md)、[第 100 轮的实测逐类池](../p2-allocation/REPRODUCE.md)、[第 50 轮路由代码](../p2-learning/README.md)和两轮的训练折观测输入。训练时冻结规划器，按当前路由重新生成所有轨迹。由生成器依据请求直接采样，所有结果在训练时使用当前 V1 回放，不用验证池的分数更新模型。

在本目录启动。SW 是独立的私有运行目录。输出目录 OUT 只接收汇总。以下按串行列出每组执行的动作，独立进程可以放在不同设备。每个规划器和种子的进程同时训练四种分配。

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
: "${P1:?}" "${QROOT:?}" "${NAV8:?}" "${FEATURE_LOCAL:?}" "${SW:?}" "${G:?}"
P="$G/research/recogdrive-pareto"
src="$PWD/../p2-learning/code"
bank="$P1/bridge/100"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 P P1 QROOT NAV8 FEATURE_LOCAL G
paths="$PWD/code:$src:$PWD/../grpo/code/pilot:$PWD/../grpo/code:$PWD/../p2-allocation/code:$P/noisemap20-mf-online/code:$P/noisemap19-intent-v2:$P/noisemap19-sft-results/code:$G:${PYTHONPATH:-}"
export PYTHONPATH="$paths"
mkdir -p "$SW"
python -Bu code/make_drivers.py "$src" "$SW/drivers"
for mode in relative bounded fixed; do
    drv="$SW/drivers/$mode"
    run="$SW/$mode"
    (cd "$drv" && sha256sum -c files.sha256)
    for m in D0 neg; do
        for seed in 19 37 71; do
            python -Bu "$drv/train_pairs.py" "$m" "$seed" "$run" --epoch 100 --steps 1600 --workers 10
            CUDA_VISIBLE_DEVICES='' python -Bu "$drv/audit_training.py" "$run" "$m" "$seed" 1600 --epoch 100
        done
        python -Bu "$src/single_pass.py" "$run" "$bank" "$m" --epoch 100 --workers 8
    done
    CUDA_VISIBLE_DEVICES='' python -Bu "$src/single_pass.py" "$run" "$bank" join --epoch 100
    CUDA_VISIBLE_DEVICES='' python -Bu "$drv/check_differences.py" "$run"
    PYTHONPATH="$drv:$paths" CUDA_VISIBLE_DEVICES='' python -Bu code/temperature_repeat.py "$run" "$bank"
    python -Bu "$src/held_contrasts.py" "$run" "$bank" 1600 --all
done
python -Bu "$src/noise_decomposition.py" "$SW/fixed" "$bank" --limit 1600
python -Bu code/paired_training.py "$SW" --limit 1600
for step in 0 1600; do
    python -Bu "$src/group_direction.py" "$SW/relative" "$bank" --step "$step" --groups 2048
    python -Bu "$src/group_direction.py" "$SW/relative" "$bank" --step "$step" --groups 2048 --replicate
done
export PYTHONPATH="$paths:$PWD/../p1-transfer/code:$PWD/../p1-value/code:$PWD/../value/code:$P/noisemap20-intent-value"
for m in D0 neg; do
    python -Bu code/extension_bank.py "$SW/extra100" "$m" --epoch 100
    CUDA_VISIBLE_DEVICES='' python -Bu code/extra_recheck.py "$SW/extra100/extra" "$m"
done
python -Bu code/extension_eval.py "$SW" "$bank" fixed relative bounded
```

`code/collect_learning.py` 接收 SW、bank、OUT 及 `--extension`。随包附上的 startup.json 是 3 步开发记录，归档脚本合并时会读取原预检的私有记录。复算训练与评测不依赖这些记录。执行 `python -IB tables.py` 从本目录统计生成汇总表。使用未舍入数字计算配对差。原面板与另外 31 条日志独立报告，均属开发验证。

## 逐帧交叉排序复核

在前述环境中把 BL 指向第 50 轮三项训练的共同工作目录，使用两次训练实际产生的权重和对应验证池。执行 `python -Bu code/split_rank.py "$BL" "$SW" "$P1/bridge" rank`。只复用既有留出轨迹，无需加载规划器。公开的 `python -IB verify_rank.py` 对照两轮原始表逐项检查四格相加、末步相对起点、均分相对独立、首选变化和配对区间。
