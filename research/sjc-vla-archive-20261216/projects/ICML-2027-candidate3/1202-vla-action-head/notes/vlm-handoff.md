# ReCogDrive 2B 冻结驾驶前缀

实验使用作者发布的 ReCogDrive-VLM-2B。IL 与 RL 规划器共用该驾驶 VLM，两条原生路径均将最终语言隐藏状态送入动作头。新实验固定最终 RMSNorm 后、原动作头 `feature_encoder` 前的 1536 维状态。权重文件实测 SHA-256 为 `79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c`，本地发布快照为 `16873acca08e3c04ab229b3d973f39aeba9db68d`。[原生 IL 模型清单](/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/il_baseline/resources/MODEL.json) · [原生 RL 模型清单](/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/configs/repair_final_baseline.json) · [本次权重校验](../evidence/vlm-smoke/weights.sha256)

每个样本读取当前前视相机和截至当前的四帧自车观测。VLM 输入为原生 InternVL 驾驶 prompt、历史位姿、当前导航指令与图像，生成阶段在此截断。NAVSIM 指令由地图上的希望路线确定，原协议沿路线中心线取 20 m 前向点判定方向。当前速度和加速度、归一到当前帧的历史位姿与导航指令另存为 24 维原生状态向量。后八个 0.5 s 原生位姿只用于 TRAIN/TUNE 独立标签，训练模型需要显式读取标签。训练标签为当前自车坐标的 `(x, y, yaw)`，单位为 m、m、rad。[NAVSIM 数据说明](https://github.com/autonomousvision/navsim/blob/main/docs/agents.md) · [NAVSIM 补充材料，第 2 页](https://danieldauner.github.io/assets/pdf/Dauner2024NIPS_supplementary.pdf#page=2)

| 资料 | 样本 | 可用内容 |
| --- | :---: | --- |
| TRAIN | 85,813 | 历史全量原图构建收据保留，抽样确认原先大块张量已清理。用本任务从原图重算 pre1536。 |
| TUNE | 17,475 | 与 TRAIN 的录制会话完全分离，沿用既有自然 TUNE。用相同前缀重算。 |
| NAVTEST | 12,146 | 原生 pre1536 gzip 及只由原图构建的 IL post384 可读抽样，作为对照。统一运行环境与空间布局使用本任务从原图重算。 |
| NAVHARD | 5,912 | 225 组官方映射，450 原始帧及 5,462 合成帧。已有旧运行的 post384 接口可供对照。统一使用当前前视与官方四帧历史。 |

TRAIN、TUNE、NAVTEST 的 token 和录制会话均无两两交集。NAVHARD 与 NAVTEST 有 367 个共享原始 token。NAVHARD 作为独立两阶段评测协议保存其完整映射和状态，不参与训练。清单按固定人口导出，不读取测试分数、旧轨迹或修复分支决定样本或模型。早期 Qwen-Drive 表征分析的 156 个原文/校正文配对经过训练走势及轨迹质量筛选，缓存覆盖范围和语义与全量无生成驾驶前缀不同。[样本清单](../cache/vlm-manifests/MANIFESTS.json) · [原图缓存历史收据](/mnt/workspace/ReCogDrive/1113-minimal_repair_workflow_cost_batch21/shared_prefix/raw_v2/COMPLETE.json) · [Qwen-Drive 表征计划](/mnt/workspace/Qwen-Drive/1128-batch3-rl-representation-analysis/PLAN.md)

## 训练、推理与并行提取

`prefix` 形状为 `[67,1536]`、FP16。0–63 为当前前视图从上到下、从左到右的 `8×8` 空间网格。先按原始 448 像素裁剪顺序重组各 tile 的 `16×16` 语言视觉 token，并按互不重叠的网格区域用 FP32 求均值。第 64 行为含全局缩略图在内的 image token 均值，第 65 行为非 padding 文本 token 均值，第 66 行为最后一个提示 token。`aux` 为 `[24]` FP32，按 12 维位姿、4 维指令、4 维动态状态、4 维指令的原生次序排列。

训练可直接读取经过覆盖验收的整段缓存。DSW 小样本用 `allow_partial=True` 显式打开。

```python
from vlm_loader import VLMFeatureStore, VLMTrainingDataset

observed, target = VLMTrainingDataset(f"{task}/cache/vlm-full-v1/TRAIN")[0]
observed_by_token = VLMFeatureStore(f"{task}/cache/vlm-full-v1/TEST")[token]
```

部署接口复用同一提取器。`states` 为从最旧到当前的 4 个记录，字段依次为 `ego2global_translation`、`ego2global_rotation`、`ego_dynamic_state`、`driving_command`。`image` 接收路径、PIL Image 或 RGB ndarray，外部调用用自己的环境初始化和任务内缓存路径。[部署和缓存格式源码](../src/vlm_prefix.py) · [加载源码](../src/vlm_loader.py)

```python
from pathlib import Path
from vlm_prefix import ReCogDrivePrefix, configure_runtime

configure_runtime(Path(task) / 'cache/vlm-deploy-runtime')
encoder = ReCogDrivePrefix('cuda:0')
features = encoder.encode(image, states)
```

任务入口准备按 `raw_path` 分配同一日志，降低对 CPFS pickle 日志的重复读取。每块在同目录写完数组后原子发布，已完成块按 manifest、源码、权重和 rank 身份校验续跑；每个 split 收齐并验重后发布 `INDEX.json`。一次正式运行中的进程数、块大小和目标路径固定。默认每卡两个进程，按 TRAIN、TUNE、TEST、NAVHARD 依序产出，约 25 GB 特征。目标节点应提供与 DSW 验证一致的 PyTorch/Transformers 和至少完整的 16 个设备，任务独立依赖位于 `cache/vlm-deps/`。[16 卡入口](../src/vlm_extract_16.sh)

```bash
bash "$task/src/vlm_extract_16.sh" "$task/cache/vlm-full-v1" TRAIN TUNE TEST NAVHARD
```

DSW 已提取并验证 16 个 TRAIN 样本的缓存读写。另抽取八个当前前视场景验证原生行为，包含 TRAIN 2 个、TUNE 1 个、NAVTEST 3 个与 NAVHARD 原始、合成各 1 个。同运行环境的原生 `ReCogDriveBackbone.forward` 与本实现逐位吻合，包括输入像素、prompt token、attention mask 和完整最终隐藏状态。历史缓存回放的 pre1536 余弦为 0.9901–0.9913，post384 余弦为 0.9870–0.9913。历史记录采用独立运行环境，差异来源未定位，本实验使用统一前向抽取。单卡预热后的七例耗时 0.366–0.427 s/例，包含原图预处理和特征回传。三个训练侧标签与既有原生标签最大绝对误差为 6.6×10⁻⁷。[单卡缓存证明](../cache/vlm-smoke/TRAIN/INDEX.json) · [真实原生对照](../evidence/vlm-smoke/PARITY.json) · [历史缓存文件盘点](../evidence/vlm-smoke/asset-inventory.json)
