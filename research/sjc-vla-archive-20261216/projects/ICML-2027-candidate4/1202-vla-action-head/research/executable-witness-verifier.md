# 固定前缀真实读出的独立验收

核验器从原 TRAIN64 场景身份、原始 BF16 缓存和 24 维状态加载冻结 `primary-s2`。每次将一条存档的末层矩阵和偏置写回同一个 FP32 Linear，再以 CPU 单线程完整前向。必须与存档的 8×3 位级一致。原头和 25 个常偏置的权重、偏置及身份逐值验证。每个损失仅用原头、25 个常偏置、该协议与损失自身六个优化起点以及同协议的高站点追踪。 [锁定合同](executable-witness-contract.md) · [验证入口](../src/executable_witness_verify.py)

每场直接从最终线性层前捕获八个实际特征，经增广常数及独立 SVD 检查行秩。优化读出必须在 FP32 舍入容差内落在原右逆代表的行空间，且重建 logits 符合原搜索范围的 FP32 守护。发现不同处理器的单场数值差时，保留失败回执并在生产该见证的同环境再核验，以位级通过作为计入标准。 [合成篡改验收](../records/executable-witness-verifier-synthetic.json)

## 每场证据和总体口径

逐场独立重建原 φ、浮点选边、物理盒和闭最近邻。全部上界由真实回放轨迹和长精度损失求值向上保护。高格与全局下界从已完整独立签过的 2,048 场验证分片读取。旧 32 见证用同一目标重算以核对历史上界。

- `E` 表示固定前缀的盒内见证上界严格低于高格下界减 ε。
- `R` 表示同前缀至少一条实际见证拥有闭单元高分最近项，保留高、低并列的身份。
- `E_and_R` 表示两项同时成立。
- `compatible` 以实际高分见证的上界检验全局下界加 ε。其余保留未决。
- `family_excluded` 使用旧 32 和本场新上界的最小值，属于整个解码器族。与旧 32 的排除及固定前缀的证据分别呈报。

总体报告预定三个 ε 下的幅度、分母、录制覆盖及 5,000 次按源录制重采样的区间。512 场扩展门只数 ε=10⁻⁵ 下两版困难回归中某一版新增的 `E_and_R`，其中每场的旧 32 见证在同 ε 尚未排除。至少五场才开放 2,048 的审核。

## 已完成的技术门和命令

原四场从共享原始目录重放 318 条真实候选，耗时 3.353 秒。六个版本与损失组合的高项可达各为 4/4。主 ε 的困难 softplus 在 v1、v2 分别有 2、1 场同时证明可达与排除，困难回归两版均为零。四场已发布全部逐场、计数和冻结源 SHA。 [四场正式格式回执](../runtime/executable-witness/panel-4/summary-verified.json)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
# 有同组 solve.json 后在相同 CPU 镜像上执行
python -B src/executable_witness_verify.py verify --panel 512 --group "$G" --groups "$N"
python -B src/executable_witness_verify.py aggregate --panel 512 --groups "$N"
```

每个 `verify` 进程一个 CPU 线程。各组可与其他完整组并行。原始 `runtime/executable-witness/rows` 在所有面板共享，各组用求解回执绑定原始 NPZ 的 SHA。面板汇总重新核对每组回执、所有原档 SHA 及逐场身份。四场和全量命令分别使用 `--panel 4` 或 `--panel 2048`，后者绑定成功的 512 扩展门 SHA。
