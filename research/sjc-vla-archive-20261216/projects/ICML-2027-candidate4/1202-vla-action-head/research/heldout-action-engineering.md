# 留出动作的独立验分

这项诊断问的是，在同一 TRAIN 场景里，只暴露 32 条原生已评分动作时，能否据此从另外 32 条只露几何的命令中选出高回报动作。主检验是同一 pair 共用的哈希随机 ID 双折。位置和速度划分另测几何分布偏移。两者都用同一批录制，结论只适用于该场景内有限菜单的留出动作。[冻结合同](heldout-action-contract.md) · [运行前 SHA](../records/heldout-action-contract-lock.json)

## 数据封存和解封

第一步根据原来的 pair 抽样和自建动作库恢复同样的 2,048 场 TRAIN、1,024 对、130 个录制。此时只读训练菜单位姿、ID 和标签身份清单。第二步把每一折 E 的已知分切出，分别传给 8 个预测进程。每个进程只加载自己的 E 分、E 与 D 的几何及命令 ID。它封存 12 种方法在全部 D 上的损失、并列掩码、不依赖 D 真分的固定选择、每个 E 边和满足位。两个反向折分别建文件与进程。第三步须先核验所有预测源、输入、封存文件及 SHA，才核验原生 TRAIN 分数矩阵并读取各折 D 分。它逐场独立用超平面系数重算每个位，并检查每条监督边的两端都来自 E。[分割和盲预测](../src/heldout_action.py) · [目标和单调界](../src/heldout_action_math.py) · [独立解封与汇总](../src/heldout_action_eval.py)

这个边界由输入数据结构、分进程执行和封存后复核实现。E 打包进程以 mmap 仅索引该折 E 的单一原生回报列。预测程序没有打开原生分数组，也没有申请操作系统文件访问隔离。各折和协议的 D 标签均在满 8 份盲预测封存后才由解封程序索引。

## 正式执行

在任务包根目录使用现有 Python 环境。推荐 8 CPU、无需 GPU，DLC 输出目录须为新目录。全量验证须看到 `VERIFIED_HELD_OUT_NATIVE_TRAIN_ACTIONS`，共 2,048 场、1,024 对、130 个录制，每协议每条件每折 2,048 行。每协议每条件的双折报告合并 4,096 个场景折，bootstrap 仍按录制块重抽。正式任务由父任务提交。小门的盲预测用 2 核耗时 13.4 秒，其中包含进程启动，解封约 0.42 秒。全量运行的建议排队预算为 5–10 分钟，实际吞吐待正式回执。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B src/heldout_action.py prepare --out runtime/heldout_action_full_geometry
python -B src/heldout_action.py predict --geometry runtime/heldout_action_full_geometry \
  --out runtime/heldout_action_full_blind --workers 8
python -B src/heldout_action_eval.py --geometry runtime/heldout_action_full_geometry \
  --blind runtime/heldout_action_full_blind --out results/heldout-action-full
```

## 结果口径

| 工件 | 复核内容 |
| --- | --- |
| `geometry.npz` | 原行、录制与 pair、64 个动作键、两种切分及实际投影范围 |
| `blind.npz` | 全部 D 损失、与评分无关的选择与并列、E 监督边、真实和洗牌的满足方向 |
| `reveal.json`、`complete.json` | 盲预测 SHA、先封存再核验 D 真分的时间戳、独立原生分数 SHA 与结果 SHA |
| 八份逐场 `.npz` | 两个动作分区、原生 E 和 D q、固定动作和并列跨度、oracle 高分位置、两种满足方向的强制低分位置 |
| `summary.json`、`by_recording.json` | D 后悔、准确命中最佳及进入高分层、相对两参照的录制 bootstrap、每折与双折、无信息分母、按录制点估计 |

`summary.json` 中每组 `all` 包含恒定 D 分和无显著分差 D。另给 `D_constant`、`D_subthreshold_nonconstant` 和 `E_no_material_edge`。uniform 的主后悔为 32 个 D 后悔的等概率均值，`regret_fixed` 留同一个预先固定的 realization。并列内最优和最劣的真实后悔仅刻画可变范围。按录制重抽给 2,000 次百分位区间，paired 差始终用同一批动作菜单与录制抽样。

单调界中的「坏点」是 D 中低于该折最高分减 0.05 的动作。两种界分别对应保留所有高分动作或至少保留一个高分动作。表中同时给坏动作加权比例、以有坏点场景为分母的等场景比例、覆盖与无坏点场景数。真实 E 方向与符号总数相同的随机 E 方向共用所有 E 边。界的 oracle 使用 D 真分定义高坏层，仅证明在这些布尔满足位上做单调接受的限制。它没有给连续候选、几何方法或实际部署策略提供性能上界。无有效 E 边时没有可区分的位，若有坏点，保留任一高点需接收全部坏点。

## DSW 工程门

两对 4 个真实 TRAIN 场景通过八份全覆盖封存、原生回报 SHA 校验和独立满足位复算。D 监督端点计数和满足位差异均为零。七种原训练目标与 PyTorch `level_loss` 逐行动作比较的最大绝对差为 `9.92e-7`。合成 oracle 样例得到保全两高点必收两坏点、保任一高点最少必收一坏点。另验证缺任一盲预测份时会在原生标签文件哈希或标签索引前停止。这些工程门未用于选择目标、阈值或调整切分。[真实完整回执](../records/heldout-action-dsw/complete.json) · [合成复算](../records/heldout-action-synthetic.json) · [缺项拒绝](../records/heldout-action-failclosed.json)
