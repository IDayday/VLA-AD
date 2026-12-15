# TRAIN 偏好半空间与高回报动作

本诊断问一条物理动作偏好是否会排除别的高回报动作。对象是固定的直接动作头几何、已有单轨仿真标签和已经登记的 TRAIN 场景对。没有训练模型或依据 V 结果选择动作库、分差阈值和选边规则。[冻结配置](../config/witness-audit.json)

## 数据与动作隔离

主面板采用独立的 256 条 TRAIN 专家轨迹代表、2,048 个匹配场景对。每对两端来自不同行程，使用既有相同的 64 个动作 ID。`q` 的主口径为官方 v1 `score` 与 v2 单阶段 `score_no_ec` 的平均，两种协议另报独立结果。读取已有单轨评分回执及相应 TRAIN 数组，避免重新仿真或使用外部标签替代主结果。[源菜单](../manifests/score-clean-4096-512/complete.json) · [官方标签](../results/clean-labels/complete.json)

每个场景对以固定种子将其 64 个 ID 切成 `E=24`、`W=20`、`V=20`，两端共享同一分配。动作分配仅依赖编号与 pair ID。E 生成偏好，W 用于选边，V 在第二步验收。`prepare` 写入独立的 `ew.npz`、`v.npz` 和 `selection.npz`，选边函数只接受 E/W 的几何、分数和可选 TRAIN 专家几何。`evaluate` 核对产物哈希和各场同一动作 ID 的三分区互斥后读入 V；V 几何最近邻的选取只接受轨迹，最后才查分。只对 TRAIN 生成诊断。[阶段入口](../src/witness_audit.py) · [选边与验算](../src/witness_audit_core.py)

额外入口 `--source public` 使用相同的 TRAIN 场景来源，按 pair 从公开 8,192 词表随机抽 64 个相同动作 ID。公共资料回报分别为 DA-WAM 发布 scalar 和 DriveSuprim 分项代理，报告清楚标记 `published_training_proxy`。只映射所需 TRAIN 候选，沿用已验收的两份打包清单。该入口用于轻量词表与标签口径复核。[公共缓存溯源与差异](scoring.md)

## 数学定义与全量分母

令 `a=φ(A)`、`b=φ(B)`、`x=φ(X)`。`φ` 直接调用 `direct_actor.coordinates`，使用固定八步位置和周期航向坐标。合格边经 `Δq≥0.15` 定向为 `A>B`，且 `||a−b||≥1e-4`。到 A 比到 B 更近的归一化半空间裕量为

```text
m(X) = (x − (a+b)/2) ⋅ (a−b) / ||a−b||
     = (||x−b||² − ||x−a||²) / (2 ||a−b||)
```

`m>1e-6` 为包含，`m<−1e-6` 为排除，其间为几何歧义。W 与 V 各用自身分区的最大 `q` 定义高回报 `q≥max(q)−0.05` 和低回报 `q≤max(q)−0.20`。同时具备至少两个高回报和两个低回报的场景进入充分分母。高、低之间的动作也保留统计。输出先报告全部场景、全部完整 pair、E 合格边、W/V 分区覆盖，以及同时达到充分条件的比例，再报告各条件分数。

在 V 上，所有合格 E 边均计算一次。主问题的直接分母是全部合格 E 边，其中出现任意一条 V 高回报动作位于严格负侧时记为矛盾。另报全高包含、全同侧、V 两侧都有候选和边界歧义。按边汇总之外，同时给场景平均、两端都有覆盖的完整配对平均，以及先在 session 内求均值再等权的平均。[几何恒等式实证](../records/witness-audit-geometry-check.json)

对于 W 高回报集合，质心 `μ` 是这些点在 `φ` 空间的均值。线性的有符号裕量满足 `m(μ)=mean_i m(x_i)`，因此**按质心裕量选边恰等于按高回报成员的平均裕量选边**。全成员支持等价于其凸包整体位于该半空间，也可由 `min_i m(x_i)>ε` 判定。全支持必然包含质心，质心在内仍可能有成员在外。合成核查给出质心裕量 `1` 而最小成员裕量 `−1` 的例子。[几何恒等式实证](../records/witness-audit-geometry-check.json)

## 选边、对照与可选动作

| 方法 | E 中挑选的方式 |
| --- | --- |
| 普通硬边 | 合格边中按 `Δq` 最大选，最多 8 条 |
| 随机硬边 | 这样合格的边中固定种子随机选，最多 8 条 |
| Witness | 在 W 只保留两侧均有至少 10% 候选的边，按 W 高包含率减低包含率选 |
| 匹配普通硬边、匹配随机边 | 与 witness 配平 `Δq`、`φ` 边长度、W 无标签正侧占比三个分层及各层边数，层内按分差或随机选 |
| 匹配打乱标签 witness | 保留 W 的轨迹、动作 ID 和分数分布，仅在场内打乱分数与动作对应关系；同分层、同边数选 |
| 匹配专家、匹配质心 | 同分层、同边数，按 TRAIN 专家或 W 高回报质心的归一化正向裕量选 |

分层宽度为 `Δq` 的 0.10、`φ` 距离的半个倍频程和 W 正侧占比的 0.15。每层至多选一半边，避免候选层用尽后对照被迫选出完全相同的子集。记录真实分差、长度、W 侧占比残差、边数和边 ID 重叠。主对比用各方法共覆的 W/V 充分场景。同一侧全占的边在高低包含差中自然得到零分，另单独报占比，帮助识别高包含仅由几何覆盖率造成的情况。还报告多个选中半空间交集中保留的高、低回报比例。

动作层另做四个选择，分别找最接近 W 高回报质心、W 高回报 medoid、TRAIN 专家的一个 V 动作，再与固定随机 V 动作比较。medoid 是 W 高回报动作中到同组其余动作的欧氏距离总和最小者。这些选取从几何得到具体物理动作 ID，随后查对应原生回报、相对该场 V 最大值的 regret、V 高回报命中率和质心、medoid 选到不同动作的比例。该离线选择诊断与半空间几何保留率分别解释。

## 运行和复核

从 `1202-vla-action-head` 执行。正式 clean 默认 2,048 对，依赖已有评分，使用 CPU。小样本使用 `--pairs 24` 和独立目录。`--source public` 默认 128 对，也接受 `--pairs`。冻结 `selection.npz` 后再运行 `evaluate`。

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/witness_audit.py prepare --source clean \
  --config config/witness-audit.json --output runtime/witness_audit-clean
python3 -B src/witness_audit.py evaluate --input runtime/witness_audit-clean \
  --output records/witness-audit-clean
```

`summary.json` 保存各协议的全量分母、充分数据覆盖、按方法的 V 包含和矛盾、近边界个数及对照残差。`rows.npz` 保存 token、session、log、pair ID、逐边统计及几何选择的动作和分数，可逐行复核。CPU 已用 clean 的 24 对和公开代理的 4 对检查接口，V 模块验证所有匹配对照严格配平分层及每层条数。本轮未提交正式运行，冒烟结果只用于核查口径和工程链路。[Clean CPU 验收](../records/witness-audit-clean-verified/summary.json) · [公开代理 CPU 验收](../records/witness-audit-public-verified/summary.json)
