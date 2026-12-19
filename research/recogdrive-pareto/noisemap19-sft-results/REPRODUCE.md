# 全量 Stage 2 的复核与复跑

[任务原文](../noisemap19-intent-sft/SERVER_CODEX.md) · [本次结果](README.md) · [训练前选择](code/decision.md)

## 公开核对

在本目录运行 `python -IB verify.py`，只需标准库。检查摘要、计数、共享骨干、训练表、覆盖前缀和配对区间之间的一致性。核对私有输入及模型重放需要下述环境。公开目录不含逐帧结果、日志标识、缓存、私有路径或权重。

## 私有复跑

研究分支以 259600d 的任务与原生 ReCogDrive 为基础。运行环境为 Linux、Python 3.12.3、PPU 版 torch 2.11.0、PyTorch Lightning 2.2.1、NAVSIM V1 和相应 NuPlan 依赖。准备相同版本的 2B 视觉特征、原版 IL 与地图环境，先设置以下环境变量。请使用原生环境的一致依赖，不混用扩散训练和流匹配权重。

| 名称 | 内容 |
|---|---|
| P1 | 共享的全新私有输出目录 |
| NAV8 | [全量库](../intentcomplete19/README.md) navtrain8_v1 |
| BANK_ROOT | 含 meta/train103.json、meta/test_s0.json 与 cache17e/verified.json 的数据根目录，重建测试特征逐块验哈希 |
| TRAIN_FEATURES | 冻结视觉特征，每帧 2,800 行、1,536 维 bfloat16 |
| FEATURE_LOCAL | 每个节点独占的本地临时目录，建议预留 1 TB |
| METRIC_ROOT | 含 metric_cache_train 与 metric_cache 的评分根目录 |
| IL_CKPT | 原版 IL，摘要见 summary.json |
| LABEL_ROOT | 仅旧库扫描需要，含 COMPLETE.json |

从仓库此目录启动。先做一次共享索引，在各节点分别运行 features.py。沿用原计划与见证执行类别，回放时用独立评分器判定 F。代码使用固定维度、完整来源集合与官方划分，其他版本需要重新核查。active.npy 在原版 IL 的规划头加载后写出。

```bash
source dlc.sh
python -B code/track.py
python -B code/schedule.py
python -B code/features.py
python -B - <<'PY'
from intent_model import create
import numpy as np, os
from pathlib import Path
h=create('B','il').action_head
np.save(Path(os.environ['P1'])/'active.npy',h.ddpm_alphas_cumprod.cpu().numpy())
PY
python -B code/scan.py
python -B "$S/bank_scan.py" --catalog --limit 256 --draws 128 --seed 1957 --out "$P1/train256.json"
python -B "$S/bank_scan.py" --catalog --limit 2048 --draws 512 --seed 1987 --alpha-bar "$P1/active.npy" --out "$P1/train2048.json"
python -B code/quick.py
for g in 1 5; do
  N=2000 COPIES=4 GAIN="$g" OUT="memory$g.npz" python -B code/quick.py
done
for name in quick memory1 memory5; do
  python -B code/quick_score.py "$P1/$name.npz" > "$P1/$name.json"
done
bash launch.sh 0,1,2,3,4,5,6,7 28877 D0 "$P1/ddp-test" --probe
bash launch.sh 0,1,2,3,4,5,6,7 28877 D0 "$P1/ddp-test" --probe --resume "$P1/ddp-test/checkpoints/last.ckpt"
bash mini.sh
bash code/navtest.sh A il "$P1/il-test"
```

快速继续 SFT 使用当时已落盘行中的前 8,192 与 1,024 帧。复跑时需保留原私有 mini-train.npy 和 mini-val.npy 才能保证一致，可跳过 mini.sh 中的抽表部分。训练表与全量缓存均已封存后启动正式训练。初版队列只用每卡一个任务，后增开第二组，用 second.sh 在本地持锁接续。复跑时直接按最终分工启动，**不依赖跨节点文件锁**。两张表中每个任务只分配一次。两张表共 16 个训练任务。

```bash
# 第一台 16 卡，每条队列的两个任务顺序运行
source dlc.sh
bash code/queue.sh 0 B-19 B-71 &
bash code/queue.sh 1 D0-19 D0-71 &
bash code/extraqueue.sh 0 D10-19 D10-71 &
bash code/extraqueue.sh 1 neg-19 D10-37 &
bash code/monitor.sh B-19 D0-19 D10-19 neg-19 B-71 D0-71 D10-71 D10-37 &
wait
```

```bash
# 第二台 16 卡
source dlc.sh
bash code/queue.sh 0 A-19 A-37 &
bash code/queue.sh 1 C-19 C-37 &
bash code/extraqueue.sh 0 B-37 A-71 &
bash code/extraqueue.sh 1 D0-37 C-71 &
bash code/monitor.sh A-19 C-19 B-37 D0-37 A-37 C-37 A-71 C-71 &
wait
```

每个进程组使用不同端口。完整恢复须使用同配置的 checkpoints/last.ckpt。epochN.ckpt 仅用于评测。训练、回放和调度日志写到私有空间。为了对齐先启动的 B 和 D0 第 1 轮，以下将监控输出映射到先前目录。

```bash
source dlc.sh
mkdir -p "$P1/epoch1"
for k in B D0; do
  if [[ ! -d "$P1/epoch1/$k" ]]; then
    ln -s "$P1/curves/1/$k-19" "$P1/epoch1/$k"
  fi
done
bash code/curve.sh "$P1/mini-control" IL:A:il "B128:B:$P1/il-B/checkpoints/last.ckpt" "D128:D0:$P1/il-D0/checkpoints/last.ckpt" --limit 64
python -B code/score_curve.py "$P1/mini-control/"{IL,B128,D128}
bash code/gap.sh "$P1/gap1" D0 "$P1/formal/D0-19/epoch1.ckpt"
```

旧七臂核验需设置 PILOT82、LAST 和 V1_WORK 并按任务书运行 legacy.py。上面的私有诊断和第 1 轮评分齐全后，用 `EXPORT="$P1/public" python -B code/freeze.py` 导出统计。后续用 compare.py 传入输出路径和匹配的 `B=目录 D0=目录` 等参数。resources.py 的窗口只对应本次运行，重测时单独记录窗口、卡数与评测重叠。文件名中的种子是训练种子，和评测键独立。
