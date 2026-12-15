# 固定接收端自车状态的视觉置换诊断

在 `command-swap-pilot` 冻结的 512 对 TUNE 场景上，用五个已保存的 s1 连续动作头直接推理。样本与实际命令置换对照共用 token 和两端的原始自车状态。每个动作仍在对应接收场景的官方缓存与仿真中评分。这个诊断针对固定观测下的 4 秒末端动作，结果适用于 TUNE 面板。[冻结配对](../results/command-swap-pilot/pair-data.npz) · [推理输入校验](../src/vision_swap.py)

## 固定条件

按 `π(I_s,e_s), π(I_t,e_s), π(I_t,e_t), π(I_s,e_t), π(I_s,ē), π(I_t,ē)` 保存六列，`ē=(e_s+e_t)/2`。当视觉置换时，同时用供体的视觉特征与有效视觉 mask，接收端 24 维状态逐元素保留。五臂均使用各自的连续动作头直接输出八个后轴位姿。用原 TUNE `256` 批的行位置和预测精度重放 factual，确保 GPU 批形状与原实验一致。[推理脚本](../src/vision_swap.py)

| 对照 | 每个接收端的比较 |
| --- | --- |
| 固定接收端 ego 的视觉置换 | 本场图像与供体图像使用同一个本场 ego |
| 固定接收端视觉的 ego 置换 | 本场 ego 与供体 ego 使用同一本场图像 |
| 同时置换 | 本场图像和 ego 与整套供体图像和 ego |
| 共同 ego 的视觉置换 | 本场图像与供体图像均使用两端均值 ego |

指标方向固定为本场条件减供体条件。报告 2 端都为正、两端均至少 +2 分、两端均至少 −2 分、逐端增加/减少/持平比例、平均得分差和预测位姿的实际偏移。NC 与 DAC 单独统计增加和损伤比例。双协议汇总将 v1.1 `score` 与 v2.2 `score_no_ec` 各赋 0.5，两个接收端同权。matched 相对 within 同时报告接收端计划的分数差、置换效应差和两端均超过 +2 的比例差。相机与 ego 的交互由两个单独变化的得分差之和，再减联合变化获得。[汇总定义](../src/vision_swap_summary.py)

旧 `corpus-pilot` 特征使用 384 维 IL 投影和左 padding。此前的同图扰动在左 padding 下出现小幅视觉数值差。本诊断冻结动作头读取的接收端 ego，量化已缓存视觉槽置换造成的变化。缓存的供体与接收端视觉槽可能包含各自 token 布局造成的数值影响。后续可用右 padding 的原始 1536 维特征、同一配对和对应新权重复测。新权重须备齐相同 TUNE token 的 factual 存档，`--models` 指定模型目录名，必要时用 `--matched-model` 和 `--within-model` 指定汇总对照。[左与右 padding 复核](raw_vlm.md)

## 工程验收

DSW 在前四个固定配对上，对五臂共 40 条 factual 轨迹逐行核对，全部与存档逐元素一致。ego-only 在保留任一接收端 ego 或使用共同 ego 的条件下，图像置换前后轨迹与官方得分均严格相同。两版对全部 240 条展开的轨迹做原生逐条对照，所有分项最大差为 0。与实际命令置换任务共用的 factual 两条轨迹在两个接收端的得分再次核对，各臂两版最大差均为 0。[GPU factual 证据](../runtime/vision_swap_smoke/prediction.json) · [评分与交叉复核](../runtime/vision_swap_smoke/summary.json)

相同样本的 CPU BF16 factual 复现出现最大 0.01263 m 的 waypoint 平面误差与最大 0.001157 rad 航向误差。当前完整提取采用已通过 factual 门的 GPU 路径。四对的 GPU 诊断 9.75 秒，v1 和 v2 的 3 CPU 冒烟各 12.61 与 21.26 秒。评分耗时包含 30 次/场景的逐条校核。四对结果只用于验证代码与评分链路。[CPU 对照](../runtime/vision_swap_smoke_cpu/prediction.json)

## 完整 512 对公共队列入口

推理单独申请 1 张 PPU、约 8 CPU 与 32 GiB。两个评分任务分别申请 0 GPU、24 评分进程及约 96 GiB。输入与输出留在同一个任务包，两个评分任务依赖有效 factual 预测回执，可并行领取。完整评分默认每接收端用 3 条独立原生预测复核，保留 30 条逐轨批量分项。汇总依赖两版验收文件，逐端差异表为 `endpoint-deltas.csv`，所有均值与比例为 `summary.json`。本轮完整 512 对尚待公共队列出具回执。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B src/vision_swap.py --out runtime/vision_swap_formal --device cuda:0

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B src/vision_swap_score.py --root runtime/vision_swap_formal \
  --protocol v1 --workers 24 --verify-per-scene 3

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B src/vision_swap_score.py --root runtime/vision_swap_formal \
  --protocol v2 --workers 24 --verify-per-scene 3

python -B src/vision_swap_summary.py --root runtime/vision_swap_formal
```
