# 复核标准差下限在 ManeuverFlow 的迁移

用 `python -IB verify.py` 校验公开报告。首先按[组相对训练](../../noisemap20-stage1/mf-relative/REPRODUCE.md)和[32 键复测](../../noisemap20-stage1/mf-expectation/REPRODUCE.md)准备私有输入及原始基线。保持官方生成环境、V1 评分解释器、旧版 V1 地图以及 O、BANK、MF、P 等变量。代码和私有输出分别独立存放。与先前实现相同，训练阶段按每个最新策略重采样全部轨迹。三个种子依次执行，每批并行四种分配。

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
here=$PWD
s="$P/noisemap20-stage1"
m="$s/mf-relative/code"
a="$P/noisemap20-mf-estimator/code"
z="$P/noisemap20-mf-online/code"
v="$P/noisemap19-intent-v2"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$here/code:$z:$v:$MF"
python -Bu code/relative.py
python -Bu code/train_pairs.py --out "$O/minscale" --workers 7
python -Bu "$a/infer_one.py" "$O/minscale" "$O/held-minscale" --workers 7
export PYTHONPATH="$here/code:$s/mf-expectation/code:$m:$s/mf-joint/code:$s/mf-fixed/code:$a:$z:$v:$SCORE_PATH"
export NAVSIM_DEVKIT_ROOT="$SCORE_VLA" CUDA_VISIBLE_DEVICES=''
mkdir -p "$O/audit/minscale" "$OUT/code"
for seed in 19 37 71; do
    "$SCORE_PYTHON" -Bu code/relative_audit.py "$O/minscale" "$O/audit/minscale" --seeds "$seed" --kind relative
    "$SCORE_PYTHON" -Bu "$z/check_scoring.py" failures "$O/audit/minscale/redo-$seed.json" "$O"/minscale/"$seed"/b*.npz
    "$SCORE_PYTHON" -Bu code/full_reference.py "$O/minscale" "$O/recheck/minscale" --seed "$seed" --workers 21
done
for fold in cal eval; do
    "$SCORE_PYTHON" -Bu code/full_reference.py "$O/held-minscale" "$O/recheck/held-minscale" --fold "$fold" --workers 19
done
cp code/full_reference.py "$OUT/code/"
cp "$O/minscale/math.json" "$OUT/"
"$SCORE_PYTHON" -Bu "$m/panels.py" --run "$O/minscale" --held "$O/held-minscale" --out "$O/report-minscale"
"$SCORE_PYTHON" -Bu "$m/compile_run.py" "$O/minscale" "$O/audit/minscale" "$O/report-minscale" "$OUT"
"$SCORE_PYTHON" -Bu code/reference_sum.py "$O/recheck/minscale" "$O/recheck/held-minscale" "$OUT"
"$SCORE_PYTHON" -Bu "$m/compare_live.py" "$O/held-relative" "$O/held-minscale" "$OUT"
"$SCORE_PYTHON" -Bu code/expectation.py "$O/replicate" "$OUT/expectation"
python -IB code/baseline.py "$s" "$OUT"
```

先完成的块可以分段并行复核，使用 `--start` 和 `--stop` 指定从零计的半开区间。每个种子 64 块，每块 25 步。直接部署复核中的观测、初始路由、同请求动作、五项 F 检查以及分数门槛均与上阶段基线交叉核对。32 键结果只对相同条件均值积分，未将评分反馈给部署策略。保留基线的未舍入汇总和摘要，便于从本阶段公开文件复算。
