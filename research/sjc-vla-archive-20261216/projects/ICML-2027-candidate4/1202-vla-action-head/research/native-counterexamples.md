# 同一状态的原生反例能否修正有限动作库

本诊断比较固定动作库在真实局部控制扰动上的分类与选择。主数据是预登记的全部 1,282 个 TRAIN 交集场景，来自 129 个源录制 session。每场同时有候选4仅用 TRAIN 拟合的 256 动作库、原生打分的 64 动作子菜单、以及独立冻结头在同一状态下提出的 56 个逻辑动作。原生 v1 PDMS 与 v2 的 `score_no_ec` 分开计算。阈值为 0.50、0.70、0.85、0.95，0.85 为主。备用头在两个动作库的精确标注交集均为 155 场，独立输出。公开 8192 代理没有纳入本次主量化。[候选与数据合同](proxy-certificate-contract.md) · [真实局部动作面板](onpolicy-engineering.md)

## 有限几何保证

沿用已登记的 32 维轨迹度量。对每个阈值，把原动作库分为高分 (G) 与低分 (B)。接受规则是最近好原型的平方距离加 (10^{-10}) 严格小于最近坏原型的平方距离。缺失集合的最近距离定义为无穷。坏优先处理重合或近似平局。由前八个方向的 48 个逻辑槽得到本场唯一命令，取真实分数跌线但原库接受者 (L)。冻结 (G)，只执行 (B \leftarrow B \cup L)。每个查询到 (B) 的最近距离只能下降，故接受集只能缩小。每个新增原型自身到 (B) 的距离为零，自身必被拒绝。好坏标签在同一嵌入坐标时，几何分类器只会输出一个结果，本规则保守判坏并记录冲突。

这条保证只涉及固定状态、冻结度量和有限参考库。外部验证使用完整留出的混合第九方向及其六个真实标签。中心和专家各自单列。中心可能与某条原生插入轴重合，回执显式标记，并另报剔除这类中心的结果。主混合验证过滤原生重复、低幅几何退化，以及和任一训练轴或中心在注册容差内重合的查询。名义六槽全保留的敏感性组独立报告。按自车速度低于 0.5 m/s 分层，同时记录低速重合。[逐场实现](../src/native_counterexamples.py)

## 对照与度量

| 对照 | 固定规则 |
| --- | --- |
| 原库 | 原有好坏原型均保持固定 |
| 单向反例 | 只给坏集合加入原库漏过的真实坏动作 |
| 全部真低 | 坏集合加入插入方向的全部真低动作 |
| 距离匹配真低 | 只用原库已拒绝的真低动作，在本场一对一匹配反例数及距中心的 XY RMS |
| 双向扩库 | 将插入方向全部真高和真低分别加入好坏集合 |
| 只增高 | 只将插入方向的真高加入好集合 |
| 最近邻分数收紧 | 从原库通过的独立查询中按原最近邻分数保留同数 |
| 几何边距收紧 | 从原库通过的独立查询中按原好坏平方距离差保留同数 |

匹配允许的绝对 XY 距离差为 `max(0.05 m, 0.25 × 反例距中心的 XY RMS)`，匈牙利算法先最大化匹配数，再最小化误差。归一化轨迹距离差用于判同及报告。无完整匹配的场景仍进入主表，匹配对照仅在完整匹配子集进行同场比较，报告覆盖数和匹配误差。覆盖收紧用同场反例方法的接受数量，两个对照均不读取第九方向的真实标签。其作用是提供同覆盖的排序控制。边界并列时按距离中心近、再按冻结槽号打破平局。

每组报告 false pass 的查询分母和通过分母、false fail、原生高分动作保留率、通过覆盖率，以及同场均值。对每个场景，仅用代理排序选择一条通过的混合命令；无通过则回退原中心，用独立真实分数计算相对中心的净收益及改善/受损场数。主阈值用 1,500 次配对录制 session bootstrap，给出对照差及 95% 区间。最外半径 2 端点与中心、专家分项分别报告，包括 NC、DAC、进展、TTC 等。该有限菜单选择是离线诊断，真实连续单轨头或闭环的改善需要独立实验。

## 真数据门和正式入口

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# Bounded real native64 check on DSW
python -B src/native_counterexamples.py --head main --bank 64 --limit 12 \
  --out runtime/native_counterexamples_main64_verified

# Formal CPU worker after the two full native256 score receipts exist
python -B src/native_counterexamples.py --head main --bank 256 \
  --out runtime/native_counterexamples_main256
python -B src/native_counterexamples.py --head main --bank 64 \
  --out runtime/native_counterexamples_main64
python -B src/native_counterexamples.py --head transfer --bank 256 \
  --out runtime/native_counterexamples_transfer256
python -B src/native_counterexamples.py --head transfer --bank 64 \
  --out runtime/native_counterexamples_transfer64
```

每次输出独立的 `summary.json` 与 `per_scene.npz`，包含全部逐场结果、原生分项、插入掩码、匹配掩码及同覆盖对照。建议分别在公共 CPU 作业提交，geometry 每进程一线程。256 分支逐版校验评分回执、256 动作原始 ID、token 顺序、文件哈希、同一 native64 子菜单回放及逐轨验证误差；没有完整回执时快速停止。正式不读留出测试或闭环分数。本任务不提交正式作业。

### 实测工程门

主头原生64的固定12场和备用头原生64的固定12场各有72个独立混合探针。主头另外对2场、每场完整256动作做真实原生回放，两个协议各512条。每版6次原生单例复核的全部分项最大差为0。两版完整库里相同64子菜单的分数与冻结历史记录逐项相同。三份回执同时通过同场覆盖匹配、插入动作来源、固定好集合的收缩及新增坏点自拒断言。

在主头64库的工程样本、阈值0.85，v1 的假通过由6减至2，接受数由31减至25，保留的真高由25减至23。v2 对应数为3至2、32至27、29至25。两场256库工程样本在两版均没有原始假通过，各损失一个原生真高动作。这些小门显示分类收缩可能伴随高分覆盖损失，只用来核对链路。完整1,282场的256库主统计等待公共评分回执，未提交本诊断的正式作业。[总验收](../records/native_counterexamples_acceptance.json) · [主64小门](../runtime/native_counterexamples_main64_verified/summary.json) · [主256小门](../runtime/native_counterexamples_main256_verified/summary.json) · [备用64小门](../runtime/native_counterexamples_transfer64_verified/summary.json) · [源码 SHA256](../records/native_counterexamples_source.sha256)
