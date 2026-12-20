# 扩充 D0 的候选评分表

本入口只扩充价值模型的训练集，冻结原始 D0-200。对每个新增场景独立抽三把键，每把键在八个意图间共用。沿用旧版的 [生成与分片约定](../noisemap21-direct-results/REPRODUCE.md) 和 [分折规则](../noisemap20-selector/ranker.py)。相同场景反复读取、重复训练轮次、独立场景数、仿真实际处理条数分开计数。

## 数量与隔离

| 阶段 | 拟合帧 | 内验证帧 | 拟合可用候选数 | 新生成 |
|---|---:|---:|---:|---:|
| 复用旧数据 | 6,546 | 1,646 | 157,104 | 0 |
| 新增 26,222 帧 | 32,768 | 1,646 | 786,432 | 655,550 |
| 可选全量 | 6,546 加 eligible | 1,646 | 总拟合帧乘 24 | 仅增量 |

只选 split=0，排除旧 8,192 帧及内验证涉及的全部日志。外部日志不得与拟合日志重合。原分折的 group、split、训练与验证行、生成器及标签 SHA 均须匹配。新帧按固定种子 232610 打乱，8 帧冒烟、26,222 帧和全量数据共享递增前缀。全量实际可用帧数取 plan 返回的 eligible。新增收益主要衡量同一批日志中的场景密度，不等价于增加同等数量独立日志。

每帧严格沿用原曲线生成器的 25 条输出，键为 631107、631117、631127，最后一条 solo 仅保留在原始分片内，不交给价值头。中档新增可用标签为 629,328 条。104 块的首帧分别将 25 条逆序回放，再单独回放槽位 0、11、23，共增加 2,912 次验证评分。含正常运行共 658,462 条模拟器评分。每块首帧还会执行一次关掉生成器上下文复用的数值一致性检查，另计 104 × 25 次生成计算，未产生独立样本。上述成本均含冒烟部分，成功分片可复用。

## 执行

在本目录、原私有实验环境中执行。G 是仓库根，P1 是原始设计与训练根，NEW 是 fc35ede 冻结归档，OUT 是本次独立输出目录，均为绝对路径。保留原 GPU 和 NAVSIM 依赖。以首次 n=8 跑完冒烟后，将 n 改为 26222，必要时再以 -1 扩到全部可用帧。plan 和 verify 仅依赖 NumPy 及已归档的文件。

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export G NEW P1 OUT QROOT NAV8 FEATURE_LOCAL HIGH IL_CKPT BANK_ROOT METRIC_ROOT
export P="$G/research/recogdrive-pareto" ST="$G/research/recogdrive-pareto/noisemap20-stage1"
export S="$P/noisemap19-intent-sft"
cd "$P/noisemap23-scorer"
d="$P/noisemap20-stage2"
export PYTHONPATH="$P/noisemap20-value-results/code:$d/attribution/code:$P/noisemap20-intent-attribution:$d/matched-value/code:$d/value/code:$d/p1-transfer/code:$d/p1-value/code:$P/noisemap20-intent-value:$d/p2-allocation/code:$P/noisemap19-sft-results/code:$S:$G:$P/noisemap20-value-exploration:${PYTHONPATH:-}"
python -B -m unittest -v test_expand
n=8
args=("$OUT/extra" "$NEW" "$P1" --limit "$n")
python -Bu expand.py plan "${args[@]}"
python -Bu expand.py generate "${args[@]}"
CUDA_VISIBLE_DEVICES='' python -Bu expand.py score "${args[@]}" --workers 14
python -Bu expand.py verify "${args[@]}" | tee "$OUT/extra-verify-$n.json"
```

多卡时将中档 generate 命令改为每个进程独立设置设备和全局 rank，例如 `CUDA_VISIBLE_DEVICES="$card" python -Bu expand.py generate "${args[@]}" --rank "$rank" --world 16`。16 个 rank 从 0 到 15，全部完成后再运行一次 score 和 verify。score 亦可按块指定独立的 rank 与 world，须确保总 CPU 并发没有超出预算。8 帧冒烟只用一个 rank。分片绑定顺序和内容，不绑定执行进程数。任务中断时复用同一目录及输入，已成功的分片会重新核验并跳过，发现不一致立即停止。

读取端使用 `ids,x,p,y,logs = expand.extra(folder,root,p1,limit)`，参数依次对应 OUT/extra、NEW、P1、新增帧数。返回新行编号、1,760 维观测、三键八类的 8×3 轨迹、逐条九项回放结果与日志号。按第一维对齐，原始 6,546 帧仍须由主入口保留。以训练阶段实际暴露给模型的候选数及新标签数分别计算收益。verify 表中 mean_match 仅统计回放类别与请求相同，不包含通过率条件。

只回传脱敏的 plan、verify、耗时、生成与回放计数和新实验汇总。轨迹、日志标识、特征及检查点留在私有环境。无私有模拟器时本地测试只覆盖分折、嵌套前缀、读写完整性、标签顺序/独立性及错误拒绝，不能替代实际数值核验。
