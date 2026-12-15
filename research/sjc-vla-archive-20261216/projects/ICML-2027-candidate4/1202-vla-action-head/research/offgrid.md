# 偏好可行性证书和连续轨迹投影误差

## TRAIN 证书的独立复核

按原自建 TRAIN256 的场景身份与动作顺序读取 v1 官方 `score` 和保存的非负权重。用独立 float64 表达式重建每条满足 `q(A)−q(B)≥0.15` 的单位法向与阈值。根据八步各时刻、`38 m/s` 的速度上界及正弦、余弦的值域展开 32 维物理盒。速度限制给出对 `x/y` 的保守外包。盒子容纳模型生成的坐标，并允许额外的非物理组合。原 LP、原输出下界和原最优值均未进入重算。

若 `H x ≥ b` 且非负权重总和为 1，则任一盒内 `x` 的最大亏量至少为

```text
λᵀb − sup_{x in box} (Hᵀλ)ᵀx
```

盒支撑函数对每个坐标按 `Hᵀλ` 的符号取上端或下端。若计算值严格为正，这些偏好无法由盒内的一个理想点同时满足。重算使用保存的有效支持权重，另记录权重和及相应归一化下界。float64 独立下界与原报告的差值只用于交叉核对。

在 2,048 个 TRAIN 场景、1,024 个完整配对中，**1,822/1,822 份保存的 v1 K64 证书成立**。重算最小下界 `9.2671e-4`、中位数 `1.02075`，原记录最大绝对差 `7.55e-15`。以实际 `direct_actor.coordinates` 的 float32 输出重新代入并将每坐标盒边再放宽 `2e-5`，1,822 份仍为正。证据范围是原定义的动作分差、选定动作集和单理想点比较规则。余下场景在此次独立复核中没有正证书可验。[独立复核回执](../records/offgrid-certificate/summary.json) · [独立核验实现](../src/offgrid_certificate.py)

正向对照直接代入已知可行点。单赢家对照的 2,048 个盒内赢家均满足与低回报动作的全部相应约束，共 `97,930` 条。1,284 场有最高分并列，复刻原实验规则，在冻结排列中取最早赢家，分差阈值自然排除相同分的对。合成对照用负距离平方规定排序，在四种菜单大小上以专家坐标作为已知理想点。8,192 个盒内点和 `2,043,924` 条约束均通过。[逐行正向对照](../records/offgrid-certificate/controls.jsonl)

## 固定 TUNE512 的连续部署动作与投影

固定已登记的 512 个 TUNE 场景和 32 个 session。默认读取 `ordinary-s1`、`reversal-s1`、`sham-s1` 的最终 `TUNE-plans.json`。实际连续动作保持原始 JSON 数值，按提交定义为 2 Hz 的 `[8,3]`，直接进入两版官方评分器。其余四种候选先按 `direct_actor.coordinates` 的欧氏距离确定最近邻，之后用同场缓存重新仿真。

| 记录项 | 候选来源 |
| --- | --- |
| `actual` | 模型原始连续输出 |
| `clean64` | 冻结的每场 64 个候选，来自 TRAIN-only 的同一自建 256 库。菜单按可观测状态与全局覆盖构造 |
| `clean256` | 同一自建 TRAIN-only 256 动作全库 |
| `public2048` | 固定种子 `270643` 在共享 8192 词表中一次无放回抽取的嵌套 2,048 个 ID |
| `public8192` | 相同共享词表的全部 8,192 个 ID |

各场跨模型与库大小按库内动作 ID 去重。场内同一 `clean` ID 或 `public` ID 只计分一次。每个模型实际输出有自己的候选 ID。几何平方距离相差不超过 `1e-12` 时取较小动作 ID，并保存并列数。评分同场使用 NAVSIM v1 `score` 和 v2 `score_no_ec`，每个去重后的候选都独立对照官方 singleton。准备阶段只读预测、bank 和 TUNE 案例清单。公共词表成绩缓存没有读取。[输入和评分实现](../src/offgrid.py)

输出每个模型、每种库和每个 session 的几何距离、`score(nearest)−score(actual)`、绝对误差及 P90。Catastrophic 定义为官方 NC 或 DAC 任一为 0，分别给出由安全变为失败、由失败变为安全的个数及原始分母。v2 另列包含 DDC/TLC 的乘法门翻转。模型间按同一场做 `q(B)−q(A)`，交叉表显式分开负、真等分和正两类意见。分数差绝对值不大于 `1e-12` 归作等分。仅两侧都严格非零的场景进入反号率分母，另报全场比例及两类等分切换。单模型不产生模型对，两模型只有一个对，三模型也共享同一场景和有限冻结模型。[汇总实现](../src/offgrid_summary.py) · [等分测试](../records/offgrid-tie-controls.json)

## 有限动作后悔与连续实测的分解

以同场参考 `Q`、实际连续输出 `p`、最近动作 `a_B` 表示：

```text
Q − q(p) = [Q − q(a_B)] + [q(a_B) − q(p)]
          = 有限菜单内的选择后悔 + 几何投影对原生执行分的改变量
```

`clean64` 的 `Q` 是同 TUNE 场景、同协议既有官方 64 条完整成绩的最大值。重放选中的 64 库最近邻时会逐项与原缓存对齐。其他三库在本次未穷举打分。对 `clean256`，`Q` 取同场已验收的完整 `clean64` 加本轮实际打分的 clean 额外动作的最大值。对两个公开库，`Q` 是该库范围内本轮实际打分的所有模型最近动作的最大值。它们均为各库真 oracle 的下界，记录已原生打分的 ID 数量。参考得分并列时，保留真实最高分，记录并列中最小 ID。连续输出可能超过有限库参考，因此 `Q−q(p)` 保留符号。模型部署分始终取 p 的真实原生重算。 [参考与分解实现](../src/offgrid_summary.py)

## 运行和验收

在 `1202-vla-action-head` 从独立 CPU 作业运行。正式准备默认 512 场。需要增补其他策略时，重复传入 `--model NAME=PATH`，清单上的全部方法在准备阶段一起冻结。输入须是本任务内名称以 `TUNE` 开头的预测 JSON。小样本可用 `--limit 4` 并换独立目录。

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/offgrid_certificate.py --output records/offgrid-certificate-recheck
python3 -B src/offgrid.py prepare --output runtime/offgrid-tune

python3 -B src/offgrid.py score --input runtime/offgrid-tune \
  --output runtime/offgrid-tune-v1 --protocol v1 --workers 32
python3 -B src/offgrid.py score --input runtime/offgrid-tune \
  --output runtime/offgrid-tune-v2 --protocol v2 --workers 32

python3 -B src/offgrid.py summarize --input runtime/offgrid-tune \
  --v1 runtime/offgrid-tune-v1 --v2 runtime/offgrid-tune-v2 \
  --output records/offgrid-tune
```

CPU 已用 4 个真实 TUNE 场景和三个默认模型验收。从 60 个逻辑槽位得到 36 个场景内唯一候选。两版各 36 次官方 singleton 验证中，所有分项及总分误差均为 0，两版各重放 8 条已有 `clean64` 候选，缓存与重算分差为 0。该小样本验证接口与口径。正式 512 场尚未由本轮提交。[TUNE CPU 验收](../records/offgrid-tune-verified/summary.json)
