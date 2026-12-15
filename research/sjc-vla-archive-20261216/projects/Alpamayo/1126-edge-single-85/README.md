# 原生 Alpamayo 2 Edge · NAVSIM 输入校准

本任务使用官方 Alpamayo 2 Edge 从观测直接产生唯一轨迹。训练所得的状态或视觉残差头均归历史复合系统对照。此前 v010 的 85.58 / 85.84、v016 的 86.43 / 86.64 不适用于本口径。旧合成广角 77.36 / 75.70 源自原模型轨迹，旧驱动包含对超长推理文本强制补动作标记的兼容逻辑。

[当前正式报告](../doc/work-output/1126-edge-single-85/report.html) · [当前策略与回退历史](ACTIVE.json) · [版本索引](VERSIONS.md) · [历史复合系统实验](../doc/work-output/1126-edge-single-85/historical-trained-systems.html)

当前默认 **v023** 在完整 NAVTEST 的三个种子共 36,438 次请求中产生 36,437 条轨迹，有效均分为 **78.90 PDMS / 77.15 ePDMS**。一个原生解码失败已由原始单进程复现。主种子上的 12,146 个场景均有预测，v023 为 78.57 / 76.64，v018 为 77.51 / 75.56。完整分母上下界和各版本回退点见正式报告。

在任务包目录运行默认策略（示例输入为四个真实场景）。

```bash
CUDA_VISIBLE_DEVICES=0 python3 -B code/checkpoint.py run active checkpoints/v018-stock-wide/manifests/smoke.json work/manual-native --seeds 20261121 20261122 20261123
```

每个输入条目只需 token、raw_path、sensor_root、frame_index。每个种子的输出是规划后 0.5–4.0 秒的八个本车坐标系位姿。各版本固定配置、执行源码、基础权重身份和 SHA-256 见 checkpoints/。需要回退时可直接指定旧的原生版本，或调用 `python3 -B code/checkpoint.py activate v018-stock-wide --reason '回退至官方规划器广角基线'`。

## 完整评测与并发

每个配置提交一个覆盖 12,146 个场景的 16 卡计算任务。每张卡常驻 4 个独立的 2 Edge 推理进程。每个进程预取下一场景的图像，同一场景的三个种子复用输入张量，每个种子分别调用一次官方规划器。两个官方评分器各使用 16 个 CPU 进程，按已经落盘的轨迹启动评分。跨帧舒适度在该种子的完整预测集合上汇总。

运行入口是 `python3 -B code/submit_persistent_full.py`，会核验已登记的任务 ID。作业使用项目获配且安装专用领取标记的 DLC。v018 参照跑主种子 20261121，开发集冻结的 v023 跑 20261121、20261122、20261123。两个配置的全量直接对照使用共同主种子。保留每个场景的轨迹和各评分小批次，可在模型、清单和种子身份一致时接续。

[推理对照](records/native-contract/execution/PERFORMANCE.json) · [32 路评分复核](records/native-contract/execution/PIPELINE-VALIDATED.json) · [推理与评分的实际重叠](records/native-contract/execution/OVERLAP.json) · [执行代码存档](records/native-contract/execution/RUNTIME.json)

全量执行器遇到官方 Edge 在预算内缺少动作起始标记时，保留对应场景与种子的无输出记录。其他种子继续采用同一官方生成流程。评分表保留所有请求行，缺失行标为 NaN，同时报告有效轨迹均分、固定分母上下界及受前序缺失影响的跨帧项。[原入口复核](records/native-contract/execution/native-no-output/DSW-parity.json)
