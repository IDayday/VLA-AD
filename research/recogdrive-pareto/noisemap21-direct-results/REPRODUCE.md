# 固定 D0 第 200 轮的选择器复验

以 [639d833](https://github.com/IDayday/VLA-AD/commit/639d833e44efdef586b2609309ff2ec4f3058b7b) 为代码基准。环境和原始归档沿用[上轮说明](../noisemap20-value-results/REPRODUCE.md)。以下命令中的 Z 是全新私有工作目录，V 是本结果目录。按[任务书](../noisemap21-direct-value/SERVER_CODEX.md)导出 G、NEW、P1 和真实执行所需变量。保留旧归档只读。私有工作目录必须独立于数据源。首次执行分成以下阶段。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export P="$G/research/recogdrive-pareto"
export H="$P/noisemap21-direct-value" V="$P/noisemap21-direct-results"
export OUT="$Z/main"
mkdir -p "$Z/export"
cd "$H"
bash run.sh check
bash run.sh fit
bash run.sh replay
export PYTHONPATH="$H:${PYTHONPATH:-}"
python "$V/code/restore.py" "$NEW" "$Z/view"
python "$V/code/curves.py" "$NEW" "$P1" "$OUT" "$Z/export/curves.json"
```

拟合输入来自 8,192 帧、三把键、八个意图，丢弃每帧第 25 项 solo，失败保留。输入按日志划分，6,546 帧训练，1,646 帧内验证。18 次拟合各 24 轮，批量 128，三种目标使用相同的初始化、批序和更新数。首次顺序拟合约 302 秒。原入口只记录验证曲线，第二次在相同算法上记录每批更新前的训练目标，按样本数加权汇总。逐数组断言两种选模结果的权重、轮次和完整验证记录与首次拟合一致。训练目标含不同附加项，数值不宜横向比较。曲线使用原始 0–1 分制的验证 S 及多输出 MSE。仅用训练内 Top-1 选模部署，各臂先平均三个初值的预测再选最大值。

原 direct 汇总未保留 keys，导致第一次 assess 在读取旧基线时报错。restore.py 从原 D0 的 8 片和 IL、A 各 16 片逐片检查键序、模型、行和选类，按原评分顺序对齐，生成单独的兼容副本。评估仅将旧基线参数切换至副本。原始文件、模型和新生成分片均未修改。现场多卡使用 [run.sh](../noisemap21-direct-value/run.sh) 的 live 分支环境和原评分器模块搜索路径。各节点启动 16 个独立进程，合计 32 片，每片 8 帧。先运行 K=1，再 16，再 8。每次调用显式设定本进程设备，每个进程内部依次处理 direct、mse、rank 三臂。下面示例中 rank 为 0–31 中的一个，card 为对应的本地设备号。所有进程完成当前预算后，再在独立 CPU 进程评分。

```bash
CUDA_VISIBLE_DEVICES="$card" python -Bu "$V/code/shard.py" "$rank" "$k"
# Per budget after joining all 32 shards
for arm in direct mse rank; do
  CUDA_VISIBLE_DEVICES='' python -Bu live.py score "$OUT/live/$arm-$k" --workers 14
done
python -Bu assess.py "$Z/view" "$P1" "$OUT/live" "$OUT/direct-$k.json" --live-k "$k"
```

每次选择仅回放最终交付轨迹。首槽复用单次生成噪声，其余槽独立。同预算各臂共享同一组键和槽，分别重新生成。计时从输入和噪声就绪后至完成选轨，包含并发影响与首次执行开销，未含特征提取、读取、噪声生成和模拟器回放。分片总用时是各次计时之和。跨设备延时无专门隔离，不能外推车载吞吐。

```bash
python "$V/code/audit.py" "$Z/view" "$P1" "$OUT" "$Z/export" 1 16 8
(
  cd "$P/noisemap20-selector"
  export OUT="$Z/prev"
  for stage in check fit replay fair compare; do bash run.sh "$stage"; done
)
python "$V/code/inputs.py" "$NEW" "$P1" "$Z/prev" "$Z/export"
```

早一版 [b73b3ac](../noisemap20-selector/SERVER_CODEX.md) 的 9 个轻量模型和 6 个价值头只做缓存对照。独立入口按原训练规则运行，fair 可与 fit 并行，compare 等两边完成后执行。输入、曲线和版本见 [inputs.json](inputs.json) 和 [curves.json](curves.json)。原始权重、轨迹、特征、逐帧结果、日志与资源身份留在私有环境。不同运行的时间与含计时字段的文件摘要会改变。
