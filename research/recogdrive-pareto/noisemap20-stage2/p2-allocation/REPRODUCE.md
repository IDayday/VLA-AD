# 配对分配实验

标准库在本目录执行 `python -IB verify.py`。完整复算需原始 SFT 模型与 V1 环境、正式分折和第 20 轮全量 D0 的自然组行顺序。先按照[正式环境](../../noisemap19-sft-results/REPRODUCE.md)设置 P1、QROOT、P、G、NAV8、FEATURE_LOCAL 等变量。原始数据只写入私有目录。以下从本目录运行，WORK 为一个新的可写位置。

```bash
set -euo pipefail
umask 077
here=$PWD
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$here/code:$here/../p1-value/code:$P/noisemap20-intent-value:$P/noisemap20-mf-headroom/code:$P/noisemap19-intent-v2:$P/noisemap19-sft-results/code:$G:${PYTHONPATH:-}"
mkdir -p "$WORK/100" "$OUT/100"
for model in D0 neg High; do
  for rank in $(seq 0 7); do
    python -Bu code/export_bridge.py "$WORK/100" "$model" 100 "$rank" 8
  done
  CUDA_VISIBLE_DEVICES='' python -Bu code/score_bridge.py "$WORK/100" "$model" 100 --workers 32
done
python -Bu code/bridge_analysis.py "$WORK/100" "$OUT/100"
```

独立分片可在不同设备执行。完整计分使用原始多边形和状态转换，另以加速路径复查所有轨迹。抽查未缓存单轨与批生成的一致性。归档的 checks.json 记录模型、输入分片、随机键和评分审计。三模型列、帧和随机流配对必须全相同，路由分数可因模型而异。先按[课题二原始分配](../../noisemap19-intent-v2/p2_schedule.py)计算每个组，再复用[全池分析](../../noisemap20-mf-headroom/code/diagnose.py)核对相同单元。16 槽主表使用 4,000 次重抽，全池事后诊断使用原口径 10,000 次重抽。
