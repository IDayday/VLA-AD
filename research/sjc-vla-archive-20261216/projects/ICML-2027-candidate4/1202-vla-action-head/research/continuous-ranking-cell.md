# 连续排序最优解能否选择高回报库动作

这里求连续点在原 32 维宽盒中把最坏显著偏好违约降至最低后，仍可选哪些原有库动作。它补上逐命令中心枚举与连续输出之间的差距。所有偏好和高低类来自同一 2,048 场 TRAIN 原生 64 命令。两协议分别计算。固定权重用全量，三组与逐坐标权重优先沿用原 512 场完整配对子集。[冻结合同](continuous-ranking-cell-contract.md) · [原离散分析](decision-cost-of-ranking.md)

## 量词与区间

令 `[L*,U*]` 为盒内全局最优 `F*` 的证书区间，`[L_j,U_j]` 为同度量闭格 `D_j≤D_i` 下命令 j 的证书区间。所有相同坐标的命令都共享该几何格。每条非恒等格约束保留，包括很接近但不同的坐标。对某个回报类，已证为空的格视为正无穷，少算的格用全局下界和未知上界。若全类格都核验，且 `min L_j−U*>1e-5`，该类在任何连续精确最优点都无法凭最近库动作被选中，允许对该类有利的并列。如果存在已核验 `U_j−L*≤1e-5` 的格，该类在声明容差内可达，并允许早停。其余单列为未决。

两类各有近优见证只支持容差内的非唯一性。回执另存同一个实核 `p,w` 上高低类同时是最近邻的情况。两个不同见证不被当作同点并列。上下界外扩后仍严格超过阈值才报排除，正好贴着容差不会被当作排除。输出点在盒中可连续移动，但实验未要求它对应可执行轨迹，也没有为任何离网点赋真实驾驶分。

## 独立重算

在 LP 坐标中使用 `t=w·p`，并以各坐标原盒中心与半径作线性缩放。目标边共享非负 slack，闭格边保持零 slack。全局和逐格各自保留稀疏偏好 `lambda` 与闭格 `gamma`。偏好质量用 2 的幂作分母，剩余质量给零目标行，使非负质量精确归一。闭格质量保持非负。先按坐标求盒上的线性最小，再按权重预算求最小。原求解器端用有界权重质量排序，独立校验端用标量权重预算对偶在各断点计算，直接从原始 φ 重建线性项。格不可行时，保留只由闭格 `gamma` 构成且在整个盒与合法权重预算中严格为正的证书。不得以求解器状态单独认定空格。

primal 权重用精确二进制定点数表示，按整数重算加权预算。实数取值按保存的二进制坐标解释。回放所有 64 个闭格约束，对浮点误差包络内的符号用原坐标的有理数乘积核对，保留等号。修正只在固定合法权重下向盒内原型混合，并再次核对闭格。重算目标使用独立的平方距离差式，逐格上界和支持下界作保守算术外扩，基础外扩 `3e-8`，另随稀疏支持数、格乘子总量、坐标幅度增大。独立结果使用自身回算的上下界。求解器给的浮点目标只存作诊断。[求解程序](../src/continuous_ranking_cell.py) · [独立回放](../src/continuous_ranking_cell_verify.py)

## 正式 CPU 任务

默认八个独立分片，仅需 CPU。每个分片同时保留完整原场景对，单分片 worker 数按实际核数设置。逐分片计算后直接独立回放。全部分片都有经核验的回执后再做一次聚合。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
i=0 # 各分片置成 0 至 7
out=runtime/continuous-ranking-cell-full
python -B src/continuous_ranking_cell.py --out "$out" --shards 8 --shard "$i" \
  --workers 24 --adaptive registered512
python -B src/continuous_ranking_cell_verify.py --root "$out" --shard "$i"
```

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B src/continuous_ranking_cell_verify.py --root runtime/continuous-ranking-cell-full --aggregate
```

如需扩到所有适应场景，使用新目录与 `--adaptive all`。同一份汇总保留 512 场和扩展集，不合并权重族、协议或旧证书分层。归档中 `shard*.jsonl.gz` 保存原命令槽及 ID、已算与早停格、LP 诊断量、`p,w,t` 和稀疏证书。每份 `-verified` 保存独立区间和判定。汇总给原离散高类排除向连续的转移、逐录制分母、2,000 次录制 bootstrap、完整配对计数以及有无原固定排序矛盾证书的分层。原离散高分阈值额外用了 `1e-9`，逐场确认在全部 2,048 场及两协议中未改变任何高分层命令的归属。 [阈值核对](../records/continuous-ranking-cell-high-band-agreement.json)

## 工程验收及估时

4 个真实 TRAIN 场景、2 协议、3 度量族，共 24 份场景级证明。验收涉及 523 个格、1,058 次 LP。独立回放未求解任何 LP。全局区间最宽 `6.07e-8`，全部非空有上下界的证书最宽 `1.72e-7`。合成用例覆盖排序有矛盾但高类可达、严格排除高类、恒分无边、重复坐标跨类并列以及盒外空格。4 场共约 6.46 核秒，按相同目标开销外推默认约 28 核分钟，扩至适应全量约 55 核分钟，另计回放、并发和文件系统。同四场按两个完整场景对分片后，独立验收的全部统计与单分片完全一致。两个分片的 LP 数分别为 910 与 148，说明实际成本会随场景而变。小门仅用于估时与验证实现，正式耗时需现场更新。[真实 CPU 回执](../runtime/continuous-ranking-cell-dsw/shard000-verified.json) · [合成证书](../records/continuous-ranking-cell-synthetic.json) · [双分片复核](../runtime/continuous-ranking-cell-shard-gate/summary.json)
## 完整结果与数值复查

全部 2,048 个 TRAIN 场景在两种原生分和三种度量下均完成。12,288 个场景、协议与度量组合都可独立通过原始坐标的证书复核。固定度量下，宽盒中所有把最坏比较误差拟合到全局容差 `1e−5` 以内的点，其最近命令都低于距库最高5分的门槛，这一现象出现在 v1 的 1,261/2,048（61.57%，录制自举95%区间59.22%–64.13%）和 v2 的 1,164/2,048（56.84%，54.20%–59.61%）。每场允许32个独立对角权重后，相应场景数仍为770和672。几何最近邻可以有利地选择所有并列的高分站点。盒包含非物理点，最优目标是整个盒的最佳排序违约；真实解码器受限后的最优值须另行讨论。[完整区间、集合可达性和录制分母](../runtime/continuous-ranking-cell-full/summary.json)

原始第四个分片有一次 HiGHS 内部错误，第一次尝试未发布数值。只重算这一分片，保留原LP、阈值和数据。两个数值子问题在 dual simplex 关闭 presolve 后求解，原独立程序对整个第四分片 3,072 个组合的上下界重新验收，都通过。其余三个已验收分片原样保留。每个回执绑定优化后端与原证书散列。[替代后端调用与源指纹](../runtime/continuous-ranking-cell-full/shard003.json) · [第四分片的独立核验](../runtime/continuous-ranking-cell-full/shard003-verified.json)
