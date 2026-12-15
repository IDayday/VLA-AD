# 平滑偏好闭格证书的独立回放

从原始 2,048 TRAIN 场的姿态、原生分数和会话身份重建三个目标。全材料 softplus 保留原有的有向显著边。困难 16 边按真实 float32 Torch 坐标和训练入口的 topk 完整重做，边序、零分差和重复坐标均保留。解析损失和梯度在 long double 下用原生双精度回报复算。普通 Torch 值对照仅核实实际训练公式、坐标及精度差。

对原始点重建每条完整闭 Voronoi 约束。验证器先检查归档的非负乘子，再复算凸切平面、盒支撑、规定舍入保护和上下界。验证器不求解新的优化问题。上界点须确实在原盒和对应闭格内，对舍入不明确的符号转为精确有理验证。有利并列保留。任何一格缺失都不能用来证明整个高分层被排除。全局上界点或某个高分格内上界可作为高分层的近优见证。阈值固定为 `1e-5`、`0.001` 和 `0.01`。

32 条真实物理见证逐条嵌入并重算。独立核验保留两种量词。盒内见证给盒内可执行域最优上界，全部注册见证给不限见证点的上界，分数排除语句的输出点仍限于原盒。物理下界只证明已证场景的排除，其余归未决。没有为离网轨迹计算新的真实回报。

每个分片只使用各自源收据声明的原始行。聚合验证 4 场工程门、原 128 平衡对的 256 场或全 2,048 场。逐阈值给按原录制成组的 2,000 次重采样、原有限 64 中心及同场最坏违约证书转移。工程门未用于扩大科学结论。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B src/smooth_choice_verify.py verify --root runtime/smooth-choice-dsw-gate \
  --shard 0 --physical runtime/smooth-choice-physical-smoke
python -B src/smooth_choice_verify.py aggregate --root runtime/smooth-choice-dsw-gate --panel-scenes 4
```

正式流程中每个已完成的 `shard-NNN.jsonl.gz` 调用一次 `verify --shard N`。全体核验后调用 `aggregate --panel-scenes 256` 或 `2048`，生成 `summary-verified.json`。所有输出和验证器程序均以 SHA 绑定。无全量任务提交。

## 真四场和合成门

四个原 TRAIN 场、两项原生协议共 24 条已核验目标记录。每种目标覆盖 82 个高分格且均有合法上界见证，256 个物理输出全部在原盒。存档上下界与独立重新计算的最大差为 `7.81e-14`。原有限 64 点最小值最大差为 `2.61e-7`。四场求解及独立回放耗时分别为 4.48 s、2.00 s。

| 目标 | 最大全局证书区间宽度 | 最大高类相对最优差的证书宽度 |
| --- | ---: | ---: |
| 全材料 softplus | 0.44027 | 0.44027 |
| Hard16 softplus | 2.85e−7 | 3.46e−4 |
| Hard16 regression | 0.08034 | 0.08035 |

因此不能把数值可核的每一份证书理解为已经足够紧。界交叠时保留未决。对称三点合成严格高类排除，其高分闭格边界上的混合并列精确可查。重复坐标和等分输入通过验证，Hard regression 保留等分 BCE 常数。膨胀下界、负 Voronoi 乘子和离开闭格的上界点均被拒绝。[合成验收](smooth-choice-verify-synthetic.json) · [真实独立回执](../runtime/smooth-choice-dsw-gate/shard-000-verified.json) · [验证与聚合](../src/smooth_choice_verify.py)
