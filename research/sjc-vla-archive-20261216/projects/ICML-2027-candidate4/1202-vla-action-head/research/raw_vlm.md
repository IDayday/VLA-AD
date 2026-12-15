# 公开驾驶 VLM 的原始 1536 维条件

该路径只从本地加载公开 ReCogDrive-2B 的 InternVL/VLM `model.safetensors`、分词器和模型配置。它直接调用发布视觉编码器和 Qwen2 decoder，读取最终归一化后的 `last_hidden_state`。公开 IL 的线性投影、动作头和两者权重均不参与读取或推理。模型权重 SHA256 已实读核对，严格载入发布张量。在同一固定位置输入上，直接 decoder 与发布 InternVL 包装器的原始末层状态逐元素一致。[原始编码](../src/raw_vlm.py) · [单卡证据](../records/raw_vlm_gpu_causal_gate.json)

## 图像和提示

保留原单前视相机、InternVL tiling、四帧因果历史、导航提示、有效 token ID、顺序和 RoPE 位置。将 padding 从左侧移至右侧，有效序列始终落在固定物理位置。输入宽度保持 2,800，尾部 padding 由 mask 屏蔽。52 个图像槽每 tile 使用保序 2×2 网格池化，最多保留 13 个 tile。12 个文本槽包括按原始顺序汇总的 11 段和单独保留的最后有效 token。图像与文本的池化在设备上以 FP32 计算，再转为 BF16 写入。图像槽可见前置固定系统提示和前序图像 token。图像槽处于可变的历史与导航文字之前。[输入布局与池化](../src/raw_vlm.py)

初始沿用左 padding 时，同图修改历史与导航使有效序列在存储中移动一个位置。真实视觉 token 的 RMS 差为 0.184 和 0.163，BF16 视觉槽的 RMS 差为 0.0317 和 0.0308。这组结果说明原入口存在数值差异。单凭此结果无法区分数值顺序变化与其它运行原因。[左 padding 诊断](../records/raw_vlm_gpu_gate.json)

右 padding 后，在 PPU-ZW810E、Torch 2.11、Transformers 5.12.1 的两个真实 TRAIN 样本上，修改历史并替换导航提示使有效序列长度各增加 1。原始视觉 token、池化 FP32 视觉槽及落盘 BF16 视觉槽均逐元素全等。对应文本槽的 RMS 改变为 0.328 和 0.442。保持图像之外的输入完全相同，水平翻转图像时 BF16 视觉槽的 RMS 改变为 1.250 和 1.295，全黑图像时为 2.423 和 2.445。设备池化同 CPU 参考相比最大绝对差均为 3.81e−6，mask、无效槽和最后有效 token 均通过核对。这项严格不变性在已实测的两样本和运行时上成立。[真实因果检查](../records/raw_vlm_gpu_causal_gate.json) · [CPU 布局检查](../records/raw_vlm_cpu_causal_gate.json)

## 缓存与并行入口

| 切分 | 场景 | 原子块 | 标签 |
| --- | ---: | ---: | --- |
| TRAIN | 85,813 | 671 | `gt` |
| TUNE | 17,475 | 137 | `gt` |
| NAVTEST | 12,146 | 95 | 推理输入 |
| NavHard | 5,912 | 47 | 推理输入 |

每个输入块字节与已冻结的 projected 特征输入清单完全相同，保持 128 条一块。完整四个切分预期 `z` 数据约 22.22 GiB。每个输出块包含 `z.npy`、`mask.npy`、`aux.npy`、`index.npy`、`token.npy`、`tiles.npy`、提交回执，并在训练侧含 `gt.npy`。普通 `PackedVLA` 直接读取 `[64,1536]`，把 BF16 的 uint16 存储位恢复为 FP32 张量。[原子分块](../src/raw_vlm_pack.py) · [源码校验](../records/raw_vlm_source.sha256)

```bash
src/raw_vlm.sh launch --root runtime/raw_vlm_causal_v1 \
  --split TRAIN TUNE --gpus 16 --processes-per-device 2

src/raw_vlm.sh launch --root runtime/raw_vlm_causal_v1 \
  --split TEST NAVHARD --gpus 16 --processes-per-device 2

src/raw_vlm.sh status --root runtime/raw_vlm_causal_v1
```

单节点 16 卡每卡两进程动态领取块，默认在 TRAIN 中穿插 TUNE，单 worker 复用 VLM 与最多两个源日志。块以独占锁领取，完整目录在写完后原子公布，重跑跳过已提交块。终评输入可在代表冻结后另行提取。早期左 padding 的计划保留诊断来源，正式绑定根目录是 `runtime/raw_vlm_causal_v1`。DSW 已实测四个切分各两个真实场景，现有 PackedVLA 直接读取新格式，8 个样本的 token、索引、状态、mask 和适用的 GT 与先前缓存一致。原始 1536 维的 16 卡吞吐需以本批现场回执为据。[落盘与读取验收](../records/raw_vlm_packed_gate.json)

## HUGSIM 原图入口

```python
from raw_vlm import RawVLM, RawVLMHUGSIM

frontend = RawVLM("cuda:0")
online = RawVLMHUGSIM(frontend, scenario_id)
pack = online.one(obs, info, step)
plan = learned_policy.from_features(pack["z"].float(), pack["mask"], pack["aux"])
```

每个 episode 建立独立历史，保持 renderer 的当前 `CAM_FRONT` 及原冻结 HUGSIM 因果状态适配。该入口仅使用原始 VLM 及本轮新头，仍由原控制器负责将 `[x前,y左,yaw]` 转入其控制输入。原始 1536 维 HUGSIM 在线读出还需用渲染场景做同版本闭环验收。[HUGSIM 协议](transfer.md) · [在线读出](../src/raw_vlm.py)
