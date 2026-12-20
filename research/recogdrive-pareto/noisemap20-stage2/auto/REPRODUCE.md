# 复核与私有重做

在本目录运行 `python -IB verify.py`。脚本核对两组汇总、训练次数、文件摘要、共同终点、分项和三组差值的加法关系。重做需先使用[试验环境](../grpo/REPRODUCE.md)的依赖与目录变量，准备第 50 轮完整训练缓存、匹配价值头、原始单轨、轮转和复测零步结果。原始试验读取 `$P1/grpo/pilot`。沿用节点上 `FEATURE_LOCAL` 指定的已核验特征。为 AW 指定独立空目录。以下为顺序运行写法，实际训练各臂独立，可分卡。只在授权数据环境运行。

```bash
set -euo pipefail
umask 077
: "${AW:?}" "${FEATURE_LOCAL:?}" "${P1:?}" "${S2:?}"
cd "$S2/auto/code"
export PYTHONPATH="$PWD:$PYTHONPATH"
mkdir -p "$AW"
python -B prepare.py "$AW"
python -B library.py "$AW"
for arm in joint explicit; do
    python -B train_auto.py "$AW" "$arm"
done
for arm in bank same; do
    python -B train_auto.py "$AW/library/$arm" explicit
done
for dir in "$AW" "$AW/library/bank" "$AW/library/same"; do
    mkdir -p "$dir"/{eval,pools,repeat}
    names=(explicitRaw explicitMatch explicitOnly)
    arms=(explicit)
    tags=(explicit-4)
    if [[ "$dir" == "$AW" ]]; then
        names+=(jointRaw jointMatch jointOnly jointAuto)
        arms+=(joint)
        tags+=(joint-4)
    fi
    python -B deploy_auto.py "$dir" single "${names[@]}"
    CUDA_VISIBLE_DEVICES="" python -B deploy_auto.py "$dir" score "${names[@]}" --workers 15
    for mode in pools repeat; do
        for rank in {0..7}; do
            python -B deploy_auto.py "$dir" "$mode" "${arms[@]}" --rank "$rank" --world 8
        done
        (cd "$dir/$mode" && CUDA_VISIBLE_DEVICES="" python -B "$R/code/score_curve.py" "${tags[@]}")
    done
done
python -B analyze_auto.py "$AW"
python -B diagnose_library.py "$AW"
```

分别检查 `$AW/report.json` 与 `$AW/library/report.json`。有条件重做时应核查训练和评测折隔离、固定目标、冻结权重和分数。新序列化的权重和压缩文件、运行时长可改变文件摘要。仓库仅收录程序、方案与汇总。
