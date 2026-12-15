# Alpamayo 2 Edge · NAVSIM 单轨迹适配

**完整 NAVTEST 已验收。** 推荐版本 `v010-original-visual` 的 v1.1 PDMS 为 **85.5843**，v2.2 单阶段 ePDMS 为 **85.8409**。总体为 12,146 个不同场景，三个预定种子各提交一条轨迹。两项评分使用同一批 36,438 条单轨迹。

[中文正式报告](../doc/work-output/1126-edge-single-85/report.html) · [独立验收](records/v010-original-visual/fulltest/ACCEPTED.json) · [选型冻结](records/v010-original-visual/fulltest/FREEZE.json) · [所有版本和配置](VERSIONS.md) · [回退说明](CHECKPOINTS.md)

## v016 全量补测

按同一协议追加的 `v016-visual-axles` 使用 v010 的相机、单轨迹解码和冻结前视特征，仅在视觉校准头的训练目标中增加前后轴横向误差。完整 NAVTEST 的 PDMS 为 **86.4337**，ePDMS 为 **86.6379**，较 v010 分别提高 **0.8494** 和 **0.7970** 分。三个固定种子的两项成绩均提高。可以用 `code/checkpoint.py run v016-visual-axles` 显式重放此版本。

[补测验收](records/v016-visual-axles/fulltest/ACCEPTED.json) · [与 v010 的逐种子配对及区间](records/v016-visual-axles/fulltest/VS_V010.json) · [v016 冻结档案](checkpoints/v016-visual-axles/CHECKPOINT.json)

## 运行与回退

从本任务包执行。输入清单中的每个条目需要 `token`、`raw_path`、`sensor_root`、`frame_index`；示例清单已列入所选版本。每个 rank 使用一张可见 PPU，输出位于本项目内。以下命令对四个真实示例逐一运行三个种子。每个种子的八个航点对应规划后 0.5 至 4 秒，单位为米和弧度。

```bash
cd /mnt/workspace/Alpamayo/1126-edge-single-85
python3 -B code/checkpoint.py verify v010-original-visual
CUDA_VISIBLE_DEVICES=0 python3 -B code/checkpoint.py run v010-original-visual checkpoints/v010-original-visual/manifests/smoke.json work/manual-v010 --seeds 20261121 20261122 20261123
```

显式指定旧版本可独立复现。要让 `run active` 默认使用旧版本，可执行下列命令；指针变更和原因会写入 [ACTIVE.json](ACTIVE.json)。

```bash
python3 -B code/checkpoint.py activate v008-original-residual --reason '回退至已正式验收的单轨迹校准版本'
```

## 科学复核

- [v010 冻结档案](checkpoints/v010-original-visual/CHECKPOINT.json) 记录部署代码、父版本、基础权重身份、训练配方、数据清单和增量权重的 SHA-256。原始 Edge 权重按项目手册只读加载。
- [训练会话](checkpoints/v010-original-visual/training/split.json) 与 [TUNE 开发和确认清单](records/round2-cohorts/) 可核对拟合、早停、选型和测试的隔离。图像编码与拟合配方位于 [f003](fits/f003-vision/)，完整训练权重和拟合回执也在对应版本中。
- [全量 v1 逐行分数](records/v010-original-visual/fulltest/v1-paired.csv) 和 [全量 v2 逐行分数](records/v010-original-visual/fulltest/v2-paired.csv) 均保留 token、种子、对照和主要分项。[32 个测试日志的 16 卡复核](records/v010-original-visual/fulltest/direct16.json) 对比从图像新鲜推理与全量计分所用轨迹。
- `python3 -B code/accept_full.py v010-original-visual` 从原始档案独立核对全部轨迹、两个评分表、会话隔离与硬件门。各分项的单位和定义见报告。实验顺序见 [PLAN.md](PLAN.md)。
