# 固定请求 GRPO 验算

从本目录执行 `python -IB verify.py` 可离线核验文件清单、权重关联、请求恒定、数值检查、预算和公开结果。执行 `python -IB tables.py` 可由公开汇总重做主表。只有后面各节需要受控训练环境。使用全新私有输出目录，保留第 50 轮的 SFT 及选类产物。

## 依赖与检查

沿用[正式训练环境](../../noisemap19-sft-results/REPRODUCE.md)和[上阶段目录](../../noisemap20-stage1/README.md)。需要已生成的第 50 轮[匹配价值头](../matched-value/README.md)和[完整选类头](../../noisemap20-stage1/value/README.md)、原有 P1、QROOT、NAV8、BANK_ROOT、TRAIN_FEATURES、评测缓存及地图。将 G 指向仓库根目录，R 指向部署副本，GR 指向本次独立输出根目录，GCACHE 指向至少有 125 GiB 空间的本地空目录。保留原数据与模型的访问权限限制。只对可信训练文件运行序列化工具。

```bash
set -euo pipefail
umask 077
export P="$G/research/recogdrive-pareto"
export S="$P/noisemap19-intent-sft"
S1="$P/noisemap20-stage1"
S2="$P/noisemap20-stage2"
GC="$S2/grpo/code"
export P1 QROOT NAV8 BANK_ROOT TRAIN_FEATURES GCACHE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$S2/matched-value/code:$S2/p2-learning/code:$S1/value/code:$S1/p1-transfer/code:$S1/p1-value/code:$P/noisemap20-intent-value:$GC/pilot:$GC:$S1/p2-allocation/code:$P/noisemap20-mf-online/code:$P/noisemap19-intent-v2:$P/noisemap19-sft-results/code:$R/code:$G:${PYTHONPATH:-}"
W="$GR/pilot"
mkdir -p "$W"/{eval,pools,repeat,train,public} "$GCACHE"
cd "$GC/pilot"
python -B pilot_data.py
python -B parity.py --graph --arm D0 --out "$W/par1.json"
python -B parity.py --graph --arm B --out "$W/parB.json"
python -B rehearse_check.py "$W/rehearsal.json"
```

[原生训练链检查](code/preflight.py)用 `--arm`、`--ckpt`、`--out` 逐组检查原始部署与训练链。单独的 [采样交叉实验](code/samplers.py)以相同初噪和创新改变标准差下限与裁剪，不更新模型。使用 `--epoch 50` 和同一个独立私有目录，依次对 A、B、D0、VR、FullFP、High 生成，最后以 score 合并。

## 更新与评测

所有组先锁定第 50 轮和种子 19。按各组自己的上限运行。复跑如需暂停，须保留完整滚动状态。每个生成进程只看到一张卡。下例按单卡依次执行，生成分片也可在不同设备上并行，全部结束后再评分。

```bash
for arm in A B D0 VR replay extra
do
    end=128
    steps=(32 64 128)
    case "$arm" in
        A|B|D0) end=192; steps+=(160 192) ;;
    esac
    python -B pilot_train.py "$arm" "$W/train" "$end"
    specs=()
    case "$arm" in
        A|B|D0|VR) specs+=("$arm-0") ;;
    esac
    for step in "${steps[@]}"
    do
        specs+=("$arm-$step")
    done
    python -B pilot_eval.py generate "$W" "${specs[@]}"
    CUDA_VISIBLE_DEVICES="" python -B pilot_eval.py score "$W" "${specs[@]}" --workers 18
done
python -B training_record.py "$W" "$W/public" A B D0 VR replay extra
for rank in {0..7}
do
    python -B refresh.py collect "$W" --rank "$rank" --world 8
done
CUDA_VISIBLE_DEVICES="" python -B refresh.py join "$W" --world 8
python -B pilot_eval.py generate "$W" refresh-128
CUDA_VISIBLE_DEVICES="" python -B pilot_eval.py score "$W" refresh-128
python -B after_swap.py "$W"
```

再生成独立候选池，用部署环境的 `score_curve.py` 逐帧重放。256 帧的零步固定池沿用第 50 轮 SFT 原结果，复核集零步重新生成。

```bash
CUDA_VISIBLE_DEVICES="" python -B pilot_eval.py score "$W" HR-0 HR-128 HR-192
python -B baseline_equivalence.py "$P1/value-study" "$W"
python -B evaluate_pilot.py "$W" "$W/results.json"
pool=(A-{32,64,128,192} B-{32,64,128,192} D0-{32,64,128,192} VR-{32,64,128} extra-{32,64,128} replay-{32,64,128})
repeat=(B-0 D0-0 A-128 B-128 D0-128 VR-128 extra-128 replay-128)
for rank in {0..7}
do
    python -B pilot_pool.py "$W" "$rank" 8 "${pool[@]}"
    python -B repeat_pool.py "$W" "$rank" 8 "${repeat[@]}"
done
(
    export CUDA_VISIBLE_DEVICES="" WORKERS=18
    cd "$W/pools"
    python -B "$R/code/score_curve.py" "${pool[@]}"
    cd "$W/repeat"
    python -B "$R/code/score_curve.py" "${repeat[@]}"
)
python -B analyze_pools.py "$W"
python -B repeat_compare.py "$W"
python -B retention_drift.py "$W"
python -B motion_check.py "$W" D0-0 D0-128 D0-192 extra-128 replay-128
python -B motion_drift.py "$W"
python -B witness_gap.py "$W"
python -B choice_headroom.py "$W" D0-0 D0-128
python -B independent_keys.py "$W" D0-0 D0-128
for rank in {0..7}
do
    python -B confirm.py "$W" 8 --rank "$rank"
done
CUDA_VISIBLE_DEVICES="" python -B confirm.py "$W" 8
```

## 数值和成本

- 对照[预检](preflight/)和[梯度复算](par1.json)，权重摘要、固定请求、创新和输入帧要相符。相同种子在不同加速卡、不同驱动上不要求梯度浮点逐位相等。若权重与源文件摘要不符，先排除混读目录。
- [逐组训练记录](training/)给出每个检查点的费用和训练诊断。全局 64 帧、每帧 16 个候选，三个 192 步组与三个 128 步组共 960 步。初次价值拟合和刷新各耗 32,768 次。监督回放每组额外 512 条，未调用轨迹评分器。离线重放、预检和补充验证均不能算入策略训练样本。
- 读数以原协议为准。预实验不共享未来验证结果，部署不会加载同帧候选池、分数或可行解库。复跑输出继续保留在私有目录。
