# 单轨实数积分的上界见证

原四场 TRAIN 工程门在原生 v1 和 v2 下各确认 4 个实数损失上界、4 个闭高分格见证。每场固定的末层前特征均通过增广满行秩证明。所有保留见证均在原二进制宽盒内，也满足新增物理约束。四场只用于核验接口和数值。正式研究范围与扩展门见[研究合同](kinematic-cell-contract.md)。

| TRAIN 行 | v1 实数损失上界 | v1 高分动作菜单位 | v2 实数损失上界 | v2 高分动作菜单位 |
|:--|--:|--:|--:|--:|
| 0 | 0.082263423 | 13 | 0.075001528 | 55 |
| 1 | 0.112162533 | 36 | 0.106088444 | 36 |
| 4092 | 0.119292434 | 58 | 0.106741631 | 5 |
| 4093 | 0.096835708 | 30 | 0.130475300 | 37 |

v1/v2 保留见证上的物理行最大保守上残差分别为 `−9.83e−8`、`−9.43e−8`。与旧 CPU FP32 回放相比，平面坐标逐维最大绝对差分别为 `2.77e−6 m`、`3.22e−6 m`，同一困难回归损失的最大绝对差分别为 `2.55e−7`、`1.36e−7`。两进程四场分片耗时 2.79 秒。证书的完整数值见[四场逐场见证](../runtime/kinematic-cell/upper/panel-4/verified.jsonl.gz)及[四场回执](../runtime/kinematic-cell/upper/panel-4/complete.json)。

## 可复验内容

- 在同一真实 TRAIN 观测上，以冻结 `primary-s2` CPU FP32 actor 捕获真实的八步末层前向特征与两个控制 logits。选中的历史末层权重和偏置重新写入实际网络，前特征及输出轨迹逐位匹配历史归档。八行增广矩阵的每个 binary32 可精确映入奇素数域。保存非零八阶子式的列号、逐项原始位、模行列式与全部增广矩阵的 SHA-256。满行秩说明同场存在有限实权重能实现所记录的这组 logits。
- 原始 aux、logits、固定的菜单 φ 与收益采用其实际存储的二进制值。实数积分和困难16对回归的系数按源代码十进制文字定义。`mpmath.iv` 在 55 位十进制精度做外向舍入，保存端点时另外核对 binary64 外向转换。姿态积分用未折返的连续角度，φ 仍用其正弦和余弦。独立以 12 个有理方向、真实观测初速和精确物理常数复检所有必要约束。
- 每场每版损失上界和闭高分格可达性可由不同轨迹提供。`Ureal` 是 `U_witness.loss_interval` 的上端点。`R=true` 表示 `R_witness` 提供了封闭高分格见证。它保存被击中的菜单位、全局动作 ID、原始得分、比较过的非重合站点数和两站距离平方差的最小保守下界。原始分数带和硬边 ID 与先前各 TRAIN 场封存定义一致。未确认项保留占位及原因。
- `rank_certificate`、`aux_u32`、`protocols.{v1,v2}.hard_edges`、见证的 `logits_u32`、`phi_interval`、`xy_yaw_unwrapped_interval`、`physical.worst_raw_lower/upper` 和输入 SHA 足够定位及复验原输入。`physical.worst_raw_upper` 是所有实际方向行的最大原始残差上界。每条 φ 见证同时检查原二进制盒和向外扩 8 ULP 的盒。独立下界核验器使用同一 `Ureal` 重算扩展宽盒证书，`wide_box.prior_fp32_epsilon` 仅保留旧有限精度结果。
- 解析和合成门覆盖常速精确解、16 个随机积分控制、12 个单位方向、退化增广矩阵、损坏子式和模行列式的拒绝、损坏物理锚的拒绝、重合站点、闭格精确平分及解析损失。结果及源码 SHA 保存于[合成回执](../records/kinematic-upper-synthetic.json)。

## CPU 复跑

从任务包根目录执行，同一环境须可导入 PyTorch、NumPy 和 mpmath。原四场使用 `mpmath 1.2.1`。512 场按完整录制对交错拆成 4 个独立分片，各 128 场。每分片预留 8 vCPU、8 GiB，预计 1–3 分钟并计入共享盘抖动。正式 2048 场由 512 场合同门通过后按 16 个同规模分片执行。汇总会核对完整身份、所有分片 SHA、冻结权重及源码。分片和汇总回执均以独占发布保护已产出的证据。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
# DSW 4 场工程调用已执行
python -B src/kinematic_upper.py synthetic
python -B src/kinematic_upper.py run --panel 4 --group 0 --groups 1 --workers 2
python -B src/kinematic_upper.py aggregate --panel 4 --groups 1

# DLC 512 场，G 为 0 至 3，拆作四个分片
python -B src/kinematic_upper.py run --panel 512 --group "$G" --groups 4 --workers 8
python -B src/kinematic_upper.py aggregate --panel 512 --groups 4

# DLC 2048 场，合同门通过后使用，G 为 0 至 15
python -B src/kinematic_upper.py run --panel 2048 --group "$G" --groups 16 --workers 8
python -B src/kinematic_upper.py aggregate --panel 2048 --groups 16
```
