# 完整标签复核和受控读取

[主报告](README.md) · [此前的来源分组](../intentcoverage19/REPRODUCE.md) · [实验环境](../noisemap19-intent-learning-results/REPRODUCE.md) · [接口](dataset.py)

## 使用已完成的标签

公开包在本目录运行 `python3 -IB verify.py`，只依赖标准库。完整数据留在原训练环境。LABEL_ROOT 指向本次独立私有目录，含 COMPLETE.json。读取只需 NumPy，数据文件按需映射。以下示例可在本目录执行。

```python
import numpy as np
from dataset import IntentBank

bank = IntentBank()
rng = np.random.default_rng(19)
for i in bank.scenes("train"):
    sample = bank.frame(i, "train", "execution")
    if len(sample["ids"]):
        order = rng.permutation(list(sample["bins"]))
        plan, label, plan_features = bank.draw(i, rng, 0, order)
        replay = bank.execution(i)
        break
```

- 将外部加载器中的场景标识作为 `token=` 传给 frame 或 draw 可检验对齐。行号 i 沿用 NavTrain 原训练清单，不能用打乱后的批内位置。每帧只生成一次类别排列，跨轮保持顺序，draw 的 epoch 从零开始。空目标返回 None。主类、候选、道路与分数只用于离线监督和核对。
- frame 的 group 为当前版本内部唯一键。execution 方法按原始候选顺序返回合格且保留的跟踪记录，与 frame 连接使用 group，不能按数组顺序匹配。continuous 字段顺序见 [CONTINUOUS](dataset.py)，frame 和 draw 给计划量，execution 给执行量。路程在初始后轴坐标系按八段欧氏距离求和，时间步长 0.5 秒。第八维为二秒累计路程减四秒总路程的一半。航向字段用度，原计划和执行位姿航向用弧度。
- `shape` 依据 [maneuvers.classify](../noisemap19-intent-learning/maneuvers.py) 计算计划标签，`tracked` 为 V1 几何执行类，`passed` 为 V1 五项通过状态，未执行时两者均为 −1。`selected` 为去重后可用的 V1 执行类。`v2` 与 `pace` 保留已有地图审计主类和速度档，`tier` 位 1 为严格、位 2 为条件，`primary` 仅对至少一条严格且通过本轮筛查的 V2 主标签有效。无有效标签统一为 −1。训练时另检查 split。审核视图直接展示原始值及 mask，含待核对记录。
- `sources` 按低位到高位记录 grid、archive、full、behavior、interaction、v1、sta、expert。对应的 `来源名.ids.npy` 将原审计各层引用映射到 group，`sta.slot.npy` 保留 targets32 原始候选位置。按 row、slot 核对同一计划。沿用父提交的同帧 24 个 float32 精确值分组，合并正负零。执行标签筛选另在同帧同类内按归档顺序去重，八个跟踪点的最大位置距离严格小于 0.25 米才排除后出现者。
- `mask` 的位值 1、2 表示已记录的借道返回、侧移回正。4、8 为跟踪后走廊返回、路线偏移回正。16、32 为计划对应两项。64、128 为跟踪和计划的自车系往返。任一位非零，两种训练视图均排除。既有地图主类为空的场景不会自动用计划形态填充地图真值。

## 保守筛查

走廊依据既有地图非分支连接关系。起始走廊可识别、中途连续至少 0.5 秒位于同一其他走廊、末尾至少 0.5 秒回到起始走廊，记为疑似返回。未知走廊不能作为离开的证据。对于简单路线，要求相邻投影回退不超过 0.1 米、起点和末尾半秒距路线都不超过 0.5 米，中间最大偏离至少 0.9 米，且超过两端最大偏离至少 0.7 米。执行按 10 Hz，计划按 2 Hz 检查。

补充形态筛查在初始车体系内要求末两点横移绝对值均不超过 0.6 米，前六点最大绝对横移至少 1 米且比末两点最大绝对横移多至少 0.8 米，末端相对航向绝对值不超过 12°。这一启发式对无地图记录也可用。阈值为本次暂缓训练的工程选择，尚无逐轨迹绕车真值用于估计查准率。

## 从原始库重建

沿用提交 c8412b2 的 [intentcoverage19](../intentcoverage19/) 输出，包含私有 local 索引与全部分层缓存。BANK_ROOT 是原始工作区，INTENT_CACHE 指向与 local 同轮生成的缓存。PILOT82 和 LAST 分别是原分折与原 1,250 帧回放目录。LABEL_ROOT 使用全新绝对路径。原始 NAVSIM、nuPlan、地图、METRIC_ROOT、NOISE_INPUT、环境和代码搜索路径沿用七臂复现实验。使用两台已有 CPU 节点，每台 80 个独立工作进程。没有模型更新、GPU 训练、新轨迹求解或正式测试集调参。

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" WORKERS=80
export RUN_ROOT="$LABEL_ROOT"
export PYTHONPATH="$PWD/../noisemap19-intent-learning:${PYTHONPATH:-}"
mkdir -p "$LABEL_ROOT"
python -B test_rules.py -v
python -B catalog.py
python -B build.py A smoke
# 分别在两个节点执行下一对命令。共用输出目录，任务按分片奇偶分开。
python -B build.py A all
python -B build.py B all
# 两侧都完成之后，仅在汇总端运行以下三项。
python -B labels.py
python -B audit.py
python -B inspect_bank.py
```

[build.py](build.py) 按 128 帧一片，一共 807 片。V1 使用同场景批量回放。每个进程前两帧及以后每 256 帧对照原始路径，快速路径异常或不完全一致时该进程回退并重新评分当前帧。666 次进入定期检查位置，5,895 帧用回退路径，后者含同一进程后续帧。此计数无法区分异常或数值不一致各自触发了几次。两节点外层命令均成功。与历史 V1 轨迹比较最大绝对误差小于 10⁻⁹。原 1,250 帧复查使用相同计划、顺序、F 和几何执行类。

| 记录来源 | 进入回放 | 通过 F | 排除回正后可入选 | 去重后入选 |
|---|---:|---:|---:|---:|
| full19 严格 | 552,320 | 493,189 | 491,703 | 491,570 |
| DriveSTA 既有 V1 合格 | 1,037,290 | 1,037,290 | 1,025,049 | 990,764 |
| full19 条件 | 132,284 | 122,449 | 0 | 0 |
| 旧搜索一 | 418,555 | 418,555 | 0 | 0 |
| 旧搜索二 | 348,712 | 348,712 | 0 | 0 |
| GT | 103,288 | 101,130 | 0 | 0 |

默认只允许前两行进入 execution。回放的记录数和跨库去重键数不同。DriveSTA 全部发布监督的形态映射另见 [summary.json](summary.json)。其中 targets32_execution 是按计划精确重合查到的所有执行视图目标，包括由 full19 提供的计划，与表中按保留来源计数的 990,764 条口径不同。

[audit.py](audit.py) 核对来源组、分折、回放与候选数，写入私有完成清单和公开统计。[inspect_bank.py](inspect_bank.py) 复读私有数据文件的 SHA-256，检查 768 次加载与抽样，拒绝非训练折抽样，并生成交叉表。NPZ 文件摘要用于校验这一份产物，复跑对比以数组内容为准。私有目录中的执行分片和 NumPy 文件为读取所需，临时 raw 与 catalog.npz 仅用于重建。
