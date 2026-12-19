# 复核

在本目录运行 `python -IB verify.py`。该命令只需标准库，核验文件、两次查询的计数、两种权重下的平均、导数分块恒等式和逐类均值。它不读取具体场景。

私有重放沿用[训练环境](../noisemap20-mf-online/REPRODUCE.md)与[审计环境](../noisemap20-mf-estimator/REPRODUCE.md)。O 指向此次新采样实验目录，BANK 指向既有自然帧目录。P 指向仓库下 research/recogdrive-pareto。需要 fixed/19 和 fixed/37 两个完整目录、train.npz、旧训练折的 train.txt 和 train-91.npz。旧训练折只读标识、来源日志和冻结路由概率，不读其得分。标准噪声和 R 来自两次实际的新采样训练。

```bash
set -euo pipefail
: "${P:?}" "${BANK:?}" "${O:?}" "${OUT:?}"
export PYTHONPATH="$P/noisemap20-mf-estimator/code:$P/noisemap20-mf-online/code:$P/noisemap19-intent-v2:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
python -B code/directions.py "$OUT/summary.json"
```

程序逐块核验 SHA-256、场景抽样顺序、实际请求顺序、均匀边际和训练折路由概率。用 CPU 重新计算先验并与缓存概率核对，绝对容差 3×10⁻⁶。自测对测试日志的全部目标作干预，确认用于它的跨日志预测不变。汇总保留两个种子的私有块清单摘要，未发布场景标识、原始轨迹和权重。

summary.json 的每帧查询次数对每个种子分别计。derivative 下的 joint、mean、scale 分别使用全部、均值和标准差对数方向，三者各自单位化，所以只有 cross_square 可直接相加。positive_logs 是两份记录交换后的有符号平均大于零的日志数。by_class 按八个请求分列，不乘离散概率。各类对应的合计若需还原 prior，须先在每帧乘该帧的原始概率。
