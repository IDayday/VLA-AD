# 重放选类诊断和独立读出

标准库执行 `python -IB verify.py`。复算需[正式训练环境](../../noisemap19-sft-results/REPRODUCE.md)中的原始特征、代码与 V1 数据，原全量和高分 D0 的同一轮固定权重，以及[匹配检查结果](../high-100/REPRODUCE.md)。下述命令从本目录启动，设 VR 指向新的私有工作目录，DIAG 是单独的私有诊断目录。P1 和 QROOT 指向两组原始训练根目录。仅加载可信权重。

```bash
set -euo pipefail
umask 077
export P1 QROOT NAV8 FEATURE_LOCAL
export PYTHONPATH="$PWD/code:$P/noisemap19-sft-results/code:$G:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for epoch in 100; do
  mkdir -p "$VR/reports/$epoch/progress" "$DIAG/$epoch/loss" "$DIAG/$epoch/calibration"
  python -Bu code/route_loss.py "$epoch" "$DIAG/$epoch/loss"
  python -Bu code/check_route.py "$epoch" "$DIAG/$epoch/loss"
  python -Bu code/calibration.py "$epoch" "$DIAG/$epoch/calibration"
  for arm in full high; do
    dir="$VR/$epoch/$arm"
    mkdir -p "$dir/progress"
    for rank in $(seq 0 15); do
      python -Bu code/extract.py "$dir" "$arm" "$epoch" "$rank" 16
    done
    CUDA_VISIBLE_DEVICES='' python -Bu code/label.py "$dir" --workers 36
    CUDA_VISIBLE_DEVICES='' python -Bu code/fit_value.py "$dir"
    CUDA_VISIBLE_DEVICES='' python -Bu code/internal.py "$dir" "$VR/reports/$epoch/$arm-internal.json"
    for rank in $(seq 0 7); do
      python -Bu code/solo.py "$dir" "$arm" "$epoch" "$rank" 8
      python -Bu code/solo.py "$dir" --progress "$arm" "$epoch" "$rank" 8
    done
    for d in "$dir" "$dir/progress"; do
      CUDA_VISIBLE_DEVICES='' python -Bu code/label.py "$d" --solo --ranks 8 --workers 24
    done
  done
  python -Bu code/evaluate.py "$epoch" "$VR/$epoch" "$VR/reports/$epoch"
  python -Bu code/evaluate.py "$epoch" "$VR/$epoch" "$VR/reports/$epoch/progress" --progress
done
```

GPU 分片可经[运行入口](../runtime/README.md)按设备隔离。16 个抽取分片和 8 个复测分片的编号由数据索引决定，不对应特定的物理设备。每一轮的原路由和两条估计规则都使用同一个检查点。读出为训练折上独立拟合的小网络，不能加载到规划头恢复训练。动作与评分保留在私有目录。

公开目录的 route-loss、route-calibration 和 value 分别对应各轮 loss、calibration 及 reports 输出。progress 的 results 加上 progress 后缀，重复的 fit 文件只保留一份。见[反馈](code/protocol.md)、[线性对照](code/calibration.md)、[读出设计](code/design.md)及[进度规则](code/progress.md)。


第 100 轮还需对照单条与原始混合批宽。将新评分与各自对应的原始档案匹配，保留原有超差统计，逐帧检查通过与跟踪分类。这一复核单列开销。

```bash
for arm in full high; do
    for rank in 0 1 2 3; do
        python -Bu code/repeat_width.py "$VR/width" 100 "$arm" "$rank" 4
    done
    CUDA_VISIBLE_DEVICES='' python -Bu code/label.py "$VR/width/100/$arm" --solo --ranks 4 --workers 24
done
python -Bu code/audit_width.py "$VR" 100
```
