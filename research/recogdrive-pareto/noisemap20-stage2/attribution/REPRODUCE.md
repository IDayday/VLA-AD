# 复现选择、生成器与交叉试验

在本目录运行 `python -IB verify.py`，只用标准库。私有复跑使用[正式环境](../../noisemap19-sft-results/REPRODUCE.md)，先准备[原任务说明](../../noisemap20-intent-attribution/SERVER_CODEX.md)第 0 节要求的存档、[第 50 轮训练折读出](../../noisemap20-stage1/value/REPRODUCE.md)、[单轨扩展](../../noisemap20-stage1/p1-transfer/REPRODUCE.md)以及[第 50 轮 D0 初值的 992 帧轮转](../grpo/REPRODUCE.md)。保留高分与全量归档对应关系。P1 下的训练日志需已经过第 61 轮。仅在可信环境加载权重。

以下从本目录启动。OUT_NEW 为新私有目录，HIGH 指向高分子集的源表。指定原始 IL 权重、特征缓存、NAV8、训练和高分存档，各分片可分设备执行。生成和更新阶段使用单进程单设备，CPU 评分可按节点容量调整进程数。

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
: "${P1:?}" "${QROOT:?}" "${NAV8:?}" "${HIGH:?}" "${G:?}" "${FEATURE_LOCAL:?}" "${OUT_NEW:?}" "${IL_CKPT:?}"
P="$G/research/recogdrive-pareto"
ST="$P/noisemap20-stage1"
at="$P/noisemap20-intent-attribution"
x="$OUT_NEW"
g="$x/g19"
d="$x/controls"
src="$P1/route-value/50/full"
v="$PWD/../value/code"
bank="$P1/bridge/50/D0"
panel="$P1/value-study/transfer/50"
old="$P1/value-study/50/extended/replay.npz"
export P ST P1 QROOT NAV8 HIGH G FEATURE_LOCAL OUT_NEW IL_CKPT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/code:$at:$PWD/../matched-value/code:$v:$PWD/../p1-transfer/code:$PWD/../p1-value/code:$P/noisemap20-intent-value:$PWD/../p2-allocation/code:$P/noisemap19-sft-results/code:$P/noisemap19-intent-sft:$G:${PYTHONPATH:-}"
mkdir -p "$x/mechanism"
python -IB "$at/derive.py" --check
python -B "$at/test_audit.py"
python -B "$at/audit.py" pool "$bank" "$x/pool.json" --routes "$old"
CUDA_VISIBLE_DEVICES='' python -B "$at/audit.py" panel "$panel" "$x/panel.json" --workers 16
python -Bu code/fit_heads.py "$src" "$x/heads" "$QROOT/matched/50/verified.json"
python -Bu code/screen.py "$x" "$bank" "$old"
CUDA_VISIBLE_DEVICES='' python -Bu code/boundary.py "$src" "$x/width.json" --workers 18
for k in -2 -1 0 1 2 3 4 5 6 7; do
    python -Bu code/deploy_h.py "$x" "$k" --world 8
done
CUDA_VISIBLE_DEVICES='' python -Bu code/replay_h.py "$x" --world 8 --workers 18
python -Bu code/summary_h.py "$x" "$x/report"
python -Bu code/generator_table.py "$g"
python -Bu code/freeze.py "$x"
CUDA_VISIBLE_DEVICES='' python -Bu code/score_g.py "$x" G50 50 --workers 18
python -Bu code/controls_g.py "$x" "$d" G50 50
```

## 训练续接与核验

原始的训练进度文件每 100 步记录一次。当 665 步一轮与记录点重合，第 39,900 步的日志已经切到下一轮。原校验取每轮最后一行，造成第 60 轮首次更新前核对失败。第 39,300 到 39,800 步六次记录均为 8.153875737015366e−5，第 39,900 步是 8.091991964370105e−5。保留第 59 轮末模型、AdamW 动量、调度器、混合精度状态及全部明细。在新的 final 目录严格校验前九轮与原始文件相同，使用调度器实际还原的第 60 轮学习率，并比对第 61 轮日志。未手工改学习率，也没有跳过更新。仅将新产生的第 60 轮模型和摘要硬链接到原评测入口。

为了复现这一分段，`end59.py` 在第 59 轮保存完成后正常退出。它用于复跑。原运行由轮初保护检查中断。公开校验还逐项比对两个训练脚本的采样、计算、更新和数据类语法树。

```bash
for arm in G0 G1 G2; do
    python -Bu code/train_g.py "$g" "$arm" --probe 3
done
python -Bu code/audit_g.py "$g" --limit 0 --destination "$g/check-0.json"
for arm in G0 G1 G2; do
    python -Bu code/end59.py "$g" "$arm"
done
for k in 125 3325; do
    python -Bu code/audit_g.py "$g" --limit "$k" --destination "$g/check-$k.json"
done
for arm in G0 G1 G2; do
    python -Bu code/train_final.py "$g" "$arm"
done
python -Bu code/audit_final.py "$g" --limit 6650 --destination "$g/check-6650.json"
python -Bu code/mechanism_train.py "$x"
for e in 55 60; do
    for arm in G0 G1 G2; do
        for rank in $(seq 0 7); do
            python -Bu code/deploy_g.py "$x" "$arm" "$e" "$rank" 8
        done
        CUDA_VISIBLE_DEVICES='' python -Bu code/score_g.py "$x" "$arm" "$e" --world 8 --workers 18
        python -Bu code/controls_g.py "$x" "$d" "$arm" "$e"
    done
    python -Bu code/factorial.py "$x" "$d" "$e"
    python -Bu code/mechanism_eval.py "$x" "$e"
done
```

## 只在部署附表更新选类

```bash
for arm in G0 G2; do
    dir="$g/refit/$arm"
    mkdir -p "$dir"
    for rank in $(seq 0 15); do
        python -Bu code/refit_g.py "$x" "$arm" rows --rank "$rank" --world 16
    done
    CUDA_VISIBLE_DEVICES='' python -Bu "$v/label.py" "$dir" --workers 18
    CUDA_VISIBLE_DEVICES='' python -Bu code/refit_g.py "$x" "$arm" fit
    for rank in $(seq 0 7); do
        python -Bu code/refit_g.py "$x" "$arm" direct --rank "$rank" --world 8
    done
done
CUDA_VISIBLE_DEVICES='' python -Bu code/refit_score.py "$x" "$d" G0 G2 --world 8 --workers 18
```

原始脚本在每一阶段发车前以 sha256sum 留下代码版本。`code/bundle.py` 用于从本次原始环境导出白名单汇总，需要这些运行时锁定记录。公开版本随同统计表保留合并的 [run.json](run.json)。私有复现可直接读取 OUT_NEW 下的相对路径。检查点日期、运行计时、设备数值误差及文件封装元数据可能使重跑散列变化。

[选择和归因的预定比较](code/design.md) · [看过 55 轮后追加的机制分析](code/mechanism.md)
