# 复用已有探索反馈能否提高首选分数

[设计与判据](p2-readout/code/protocol.md) · [输入、训练成本及摘要](p2-readout/study.json) · [620 帧](p2-readout/panel-620.json) · [256 帧](p2-readout/panel-256.json) · [新增 304 帧](crosslog/README.md)

第 100 轮固定 D0 和 neg，各组分别使用各自探索到的反馈。复用 9,830,400 次训练反馈，另计算 620 帧选择前观测，无新增训练轨迹或训练评分。每组 3 个种子、4 种分配、2 种输入范围，共 48 个单独拟合的读出。以预期 R 最大的意图为首选，使用独立执行表估计一次执行结果。

| 完整观测 D0 | 均分减独立 R | 均分减原首选 R |
|---|---:|---:|
| 620 帧主比较 | +3.71 [1.99, 5.66] | +1.32 [−1.14, 3.62] |
| 256 帧 | +8.20 [0.10, 17.87] | +1.46 [−3.58, 6.27] |
| 304 帧 | +4.84 [0.36, 10.36] | +0.56 [−4.45, 4.17] |

三组都支持均分反馈比独立反馈更适合本次拟合。与原始首选相比区间均跨零，未达到预定的双重改善判据。不能把其中一个差值当成对现有策略的净改进。

## 复跑顺序

按[第 100 轮探索](p2-replication/REPRODUCE.md)与[冻结生成器选类](value/REPRODUCE.md)准备环境、route-repeat、bridge 和 route-value。以下命令从本阶段目录运行，out 指向一个新的私有目录。用相同私有输入核验时，保持原始步骤顺序和生成器校验值。

```bash
out="$P1/router-regression"
mkdir -p "$out"
export PYTHONPATH="$PWD/p2-readout/code:$PWD/p2-learning/code:$PWD/value/code:$P/noisemap20-mf-online/code:$P/noisemap19-intent-v2:$P/noisemap19-sft-results/code:$G:$PYTHONPATH"
python -B p2-readout/code/additional_obs.py "$out"
for op in gather_dm fit_dm test_dm; do
  CUDA_VISIBLE_DEVICES='' python -B "p2-readout/code/$op.py" "$out"
done
python -IB p2-readout/verify.py
```
