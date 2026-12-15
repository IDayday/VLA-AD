# 实数单轨积分器的物理下界证书

本入口按原始 TRAIN64 动作、原 Torch 困难 16 边和两个单场协议复算。每个高分格保存一个正混合空集证书或有限损失下界。该下界适用于实数积分器的凸外包；凸外包中的点可没有对应的可执行控制。只有上界团队核准的真实实数轨迹和独立证书验证器能给出最终排除判定。 [冻结合同](kinematic-cell-contract.md)

## 物理约束的行号

第 t 步从 1 开始。v₀ 从原始 aux[16] 精确读取，并按原积分器截至 [0,35]。取 vₜ⁻=max(0,v₀−3t) 和 vₜ⁺=min(38,v₀+3t)，前后各自求和除四，得 ℓₜ 和 uₜ。曲率绝对值不超过 0.26+0.18，故累积的单步转角至多 aₜ=min(4/5,11uₜ/25)，本步中点角至多 Aₜ=∑(i<t) aᵢ+aₜ/2。Aₜ 及是否有向前行按从二进制 v₀ 得到的精确有理数决定。

在每个步内，下列四组方向使用相同顺序，表中的整数对均除以 5。

~~~text
(5,0), (-5,0), (0,5), (0,-5),
(3,4), (3,-4), (-3,4), (-3,-4),
(4,3), (4,-3), (-4,3), (-4,-3)
~~~

| 每步顺序 | 数量 | 待转换的不等式 |
|---|---:|---|
| 1 | 12 | d·Δxy ≤ uₜ |
| 2 | 12 | d·oₜ ≤ 1 |
| 3 | 12 | d·(oₜ−oₜ₋₁) ≤ aₜ |
| 4 | 2 | +Δy、−Δy 分别 ≤ uₜ min(1,Aₜ) |
| 5 | 0 或 1 | 若 1−Aₜ²/2>0，追加 −Δx ≤ −ℓₜ(1−Aₜ²/2) |
| 6 | 12 | d·(Δxy−cₜoₜ) ≤ rₜ+cₜaₜ/2，cₜ=(ℓₜ+uₜ)/2，rₜ=(uₜ−ℓₜ)/2 |

起点 XY 是 0、o₀=(1,0)。用 o=(1+√8·φ₍cos₎/1.5,√8·φ₍sin₎/1.5)，x=5√8·φ₍x₎，y=2√8·φ₍y₎。每条写成 Aᵢz≤bᵢ 并收集常项，随后 bᵢ 向外增加 2⁻³⁶(1+|bᵢ|+B‖Aᵢ‖₁)，B 为原 binary64 盒中坐标的最大绝对值。行号从 0 开始，不存在的向前行不占编号。系数、右端及行余量以扩展精度计算后交 LP 使用，证书重放直接用扩展精度。盒端点另由原 binary64 逐坐标向外做八次 nextafter，统一供新下界和父下界支持。该扩张覆盖原除法和 √8 在二进制实现的微小向内误差。

第 3 组来自圆上弦长至多弧长。第 4、5 组分别用 |sin θ|≤min(1,|θ|) 和 cos θ≥1−θ²/2。第 6 组把 Δxy−cₜoₜ 写成 (dₜ−cₜ)o₍mid₎+cₜ(o₍mid₎−oₜ)，两项模长分别不超过 rₜ 与 cₜaₜ/2。这些关系对完整实数速度与转角积分成立，使用的方向长为 1。

## 证书字段和独立重放

原 64 个坐标按父方案顺序读取。高分站点 j 的每个非重合竞争者 i 给出 bᵢ−hᵢ·z≤0，其中 hᵢ=(uⱼ−uᵢ)/‖uⱼ−uᵢ‖，bᵢ=hᵢ·(uⱼ+uᵢ)/2。竞争者 i 保留原 0–63 插槽号。完全重合是恒等约束，缺省有利并列保留该格。

每个格保存 index、type、tangent、gamma_ids、gamma、physical_ids、physical、lower、raw_bound、guard，以及 prior_source、prior_lower、prior_widened_lower。gamma 是 Voronoi 非负乘子，physical 是物理非负乘子。prior、tangent 和 empty 的含义如下。

- **tangent** 在 t 计算困难回归损失 F 和梯度 g。令 w=g−∑γᵢhᵢ+∑μᵢAᵢ。原始界为 F(t)−g·t+∑γᵢbᵢ−∑μᵢb₍phys,i₎+∑ₖmin(wₖLₖ,wₖUₖ)。减数值余量后取与 0 的最大值。
- **empty** 用同式去掉 F 和 g，本质是盒上混合残差下界严格大于零。tangent 为 null，lower 是已守护的正冲突余量，乘子总和须大于零。达到求解器不可行状态本身不能作为证明。
- **prior** 继承原宽盒切点与原格乘子，在八 ULP 外扩盒重算支持。若原高分格未提供局部证书则继承原全局切点，乘子为空。保留旧原始数值、外扩盒的认证数值与旧保护公式。每个非空新证书至少同该外扩旧界一样大。

新 tangent/empty 数值保护为 10⁻⁸(1+|F(t)|+B(1+‖g‖₁)+∑γᵢ(1+|bᵢ|+B‖hᵢ‖₁)+∑μᵢ(1+|b₍phys,i₎|+B‖Aᵢ‖₁))。继承 prior 使用原 10⁻⁸(1+|F(t)|+B(1+∑γᵢ+‖g‖₁))。LP 的尺度只影响寻参，写出的乘子已经按约束行尺度还原。LP 与至多 28 步的 SLSQP 只用来找乘子和切点。每格保存重算结果。可用旧物理 U+0.011 结束后续寻参；该阈值只管计算预算，最终判据只使用新上界。

父来源为 runtime/smooth-choice-full2048 的 summary-verified.json、16 个独立 shard-XXX-verified.json 以及各原始 shard-XXX.jsonl.gz 校验和。新行的 prior_shard 是其原始 gzip 基名。逐行保存 row、pair_id、session、token、protocol、hard_edges、initial_speed_mps、physical_row_count 和 cells。groups 按原 executable-witness 的排序配对交错取组；512 场面板取原配对排序每第四对，4 场为首末两对。 [求解入口](../src/kinematic_cell_solve.py)

## 工程验收与执行

合成验收 6,144 个实数型随机控制轨迹、12 个精确有理单位方向与解析前向约束，最坏已外扩物理残差 −7.5×10⁻¹⁰。人造后向高分点的物理空格有正混合间隙 0.503，负乘子被拒。静止合法格保留有限下界。四个真实 TRAIN 样本的八个场景/版本组合，82 个高格交了 79 个新切面证书和 3 个继承边界证书。154 次 LP 与切点优化在 4 CPU 上用 1.17 秒，包含数据核对约 2.48 秒。真实四场只是工程核对。 [合成回执](../records/kinematic-cell-solve-synthetic.json) · [真实执行](../runtime/kinematic-cell/lower/panel-4/group-00/solve.json)

~~~bash
cd /mnt/workspace/ICML-2027-candidate4/1202-vla-action-head
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B src/kinematic_cell_solve.py solve --panel 512 --groups 4 --group 0 --workers 32
~~~

正式将 group 分别设为 0–3，或者按同一原场景配对定义使用其他已登记的完整分片。输出位于 runtime/kinematic-cell/lower/panel-512/group-NN，每组完整提交 proofs.jsonl.gz 和 solve.json。工程验收未启动 512 或 2,048 场。四场计时给出的线性理想按 32 核理想并行约 20 秒/512 场，正式 32 CPU 工作预计数分钟，重读档案、难格和文件系统吞吐需纳入运行上限。全部证明归独立重放验收。
