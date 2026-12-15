# ChainFlow-VLA 85k 对照

本地权重为作者 `stage2_navtrain_9382.ckpt`，569,057,402 字节，SHA-256 `420bb9254d852234fbe59b7c14c1406157cdf5fde7a1b19bd78175f287748db5`。它来自 `AFARI-Research/ChainFlow-VLA` 的 `d00244bd0e2b12575251f4f47370034831b0d6c1` 发布版本，通过工作区 `net-run senior` 下载。代码检出 `0f3565f66546139a0183bc5807d5f7234ae2d4b0`，运行前检查跟踪文件与该提交一致。作者发布表中 Train 85k 的 PDMS 为 93.8，属于作者的 NAVTEST 结果。[官方代码和结果表](https://github.com/AFARI-Research/ChainFlow-VLA/tree/0f3565f66546139a0183bc5807d5f7234ae2d4b0) · [官方 Stage 2 权重目录](https://huggingface.co/AFARI-Research/ChainFlow-VLA/tree/main/weights/stage_2)

根据官方 `navtrain` scene filter 与训练脚本中的 `train_logs` 交集，动作专家训练侧覆盖 85,109 个 token 和 978 个 log。公开脚本重建的训练名单与项目 TRAIN 有 72,075 个 token 重合，与项目 TUNE 有 13,034 个重合。官方配置的 `val_logs` 剩余 18,179 个 token，其中本项目 TUNE 占 4,441 个。发布的流程支持按此名单重建划分，权重发布材料没有逐 token 的训练流水账。这些标签描述动作专家训练名单。两侧使用的发布 VLM 都沿用其预训练来源。[训练入口](https://github.com/AFARI-Research/ChainFlow-VLA/blob/0f3565f66546139a0183bc5807d5f7234ae2d4b0/navsim/planning/script/run_training_full.py) · [官方训练说明](https://github.com/AFARI-Research/ChainFlow-VLA/blob/0f3565f66546139a0183bc5807d5f7234ae2d4b0/docs/train_eval.md)

权重中的 Lightning 2.4.0 状态记录 `epoch=35`、`global_step=63828`。36 轮各 1,773 步，与作者配置 8 卡、每卡 6 条、训练加载器 `drop_last=True` 以及重建的 85,109 条一致。[官方训练加载器](https://github.com/AFARI-Research/ChainFlow-VLA/blob/0f3565f66546139a0183bc5807d5f7234ae2d4b0/navsim/planning/training/collate.py#L144)

| 本项目面板 | token | 作者训练重叠 | 双方动作训练名单外 | 共同留出录制数 |
|---|---:|---:|---:|---:|
| TUNE 全集 | 17,475 | 13,034 | 4,441 | 16 |
| 开发 | 1,577 | 416 | 1,161 | 5 |
| 确认 | 15,859 | 12,618 | 3,241 | 11 |

本项目 TRAIN 的 130 个源录制与 TUNE 的 32 个源录制无交集。全部 4,441 个场景的源录制也与作者动作训练名单无交集。其余 39 个 TUNE 留出场景落在项目开发与确认面板之外。逐 token 记录含 `token`、`session`、`log_name`、原始日志、当前帧索引、本地 `split`、`author_split` 和 `author_train_recording`。复核使用 `cache/chainflow-85k/roster/PROVENANCE.json` 的输入和输出 SHA。报告主配对使用共同留出录制，开发面板聚类数为 5。

## 输入与推理

每个场景从当前帧向前取四帧 ego 历史、当前路由指令和真实相机。官方 InternVL 特征缓存构建器用当前前视图生成末层完整 hidden state，用 BF16 VLM 推理并按官方缓存契约转为 FP32。官方 DINOv2 LoRA 分支读取当前 F0、B0、L0、R0。与本项目池化特征头比较时列出这两项额外输入和相应推理资源。ChainFlow 使用作者原始 64 proposals、12 步 DDIM、全局 seed 0、按 token 确定的噪声 seed 27、batch 1 和 Stage 2 FP32。输出为当前自车坐标的 8 点轨迹，时间间隔 0.5 秒。[作者评测入口](https://github.com/AFARI-Research/ChainFlow-VLA/blob/0f3565f66546139a0183bc5807d5f7234ae2d4b0/navsim/planning/script/run_pdm_score_multi_gpu.py) · [作者 Stage 2 YAML](https://github.com/AFARI-Research/ChainFlow-VLA/blob/0f3565f66546139a0183bc5807d5f7234ae2d4b0/navsim/planning/script/config/common/agent/chainflow_vla_stage2.yaml)

项目内 `official-recg-vlm` 绑定发布 VLM `16873acca08e3c04ab229b3d973f39aeba9db68d`。既有 `model.safetensors` 的 4,178,048,344 字节和 SHA-256 与官方一致。其余输入文件按发布 Git blob 校验，团队副本的错误日志补丁用官方 4,036 字节配置替回。既有 DINOv2 权重 88,245,200 字节，SHA-256 `dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d`，与 timm 发布一致。运行使用作者固定版本 transformers 4.47.1、timm 1.0.15、diffusers 0.36.0 和 PPU 基础环境中的 Torch 2.8.0。完整版本随 rank 回执写出。[ReCogDrive VLM 2B 发布](https://huggingface.co/owl10/ReCogDrive-VLM-2B/tree/16873acca08e3c04ab229b3d973f39aeba9db68d) · [timm DINOv2 发布](https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m)

本地 DSW 真 TRAIN 两场景校验通过。作者权重严格载入 843 项，InternVL FlashAttention 已启用，可见完整序列形状为 `[2800,1536]`。把同场景 hidden 经过原 `Dataset` 的 gzip 路径并调用作者 `predict_step`，与只传历史观察的线路逐元素相等。固定同 token 重跑最大差值 0，v1.1 和 v2.2 原生评分各接收两条。原生回执绑定首次 DSW 输出，其 `PREDICTIONS.npz` SHA 与最终官方代码验收输出一致。[DSW 官方流程回执](../runs/chainflow-85k-dsw-official/ACCEPTANCE.json) · [原生 v1.1 回执](../evidence/native/chainflow-85k/dsw/v1.1/summary.json) · [原生 v2.2 回执](../evidence/native/chainflow-85k/dsw/v2.2/summary.json)

## 复核入口

```bash
python3 -B src/chainflow_85k.py freeze
CUDA_VISIBLE_DEVICES=0 bash src/chainflow_85k.sh dsw 1 "$PWD/runs/chainflow-85k-dsw-official"
bash src/chainflow_85k_native.sh dsw 1 "$PWD/runs/chainflow-85k-dsw"
```

`src/chainflow_85k.sh PANEL GPU_COUNT OUTPUT_DIR` 接受 `train`、`dev`、`confirmation`、`dsw`、`gate`。按 log 和帧排序后将记录分到指定 GPU，每个 rank 独立落盘。覆盖验收要求预测、roster、世界大小和每 rank SHA 一致，每个 token 恰有一个有限轨迹。`PREDICTIONS.npz` 按项目面板排序，`POLICIES.json` 与 `PANEL.json` 可直连原生 scorer。CPU 脚本生成两个协议下逐 token CSV，保留原生 v2.2 邻帧 EC。16 卡 gate 固定 48 个 TRAIN 源录制样本，依赖该 gate 的 CPU scorer 独立验收。

`src/chainflow_85k_report.py` 从两阶段验收过的逐 token CSV 读取标识。传 `--panel dev|confirmation`、`--version v1.1|v2.2` 和项目 evidence 内的新 `--output`。可重复传 `--control NATIVE_RUN_DIR POLICY`，用于相同 token、相同原生协议的固定流配对。其配对置信区间按源录制抽样，并在组内保留原场景数对应的权重。

队列只绑定 `dlcapsaa397jh5ti-master-0`。16 卡 gate 为 `c3-1202-chainflow-85k-16gate-v1`，两版原生 gate 为 `c3-1202-chainflow-85k-16gate-native-v1`。[GPU 提交回执](../evidence/c3-1202-chainflow-85k-16gate-v1-submission.json) · [CPU 提交回执](../evidence/c3-1202-chainflow-85k-16gate-native-v1-submission.json)

首次 DLC gate 在导入 Yapf 时缺 `platformdirs`，未进入模型初始化。任务目录添加 DSW 同版 `platformdirs 4.14.8`，wheel SHA-256 为 `1e34af590de4d978631b751eb2202f2fee4497537a17c1720b12fcf57b331392`。重试保留原 `gate` 运行目录和输入，依赖同节点 4 CPU 官方模块及 FlashAttention 导入门，重试 GPU/CPU 作业分别为 `c3-1202-chainflow-85k-16gate-r1` 和 `c3-1202-chainflow-85k-16gate-native-r1`。[导入门提交回执](../evidence/c3-1202-chainflow-85k-runtime-probe-v1-submission.json) · [GPU 重试回执](../evidence/c3-1202-chainflow-85k-16gate-r1-submission.json) · [CPU 重试回执](../evidence/c3-1202-chainflow-85k-16gate-native-r1-submission.json)

重试 GPU gate 接收全部 48 个 TRAIN 场景。16 个 PPU rank 各覆盖 3 个场景并重做 1 个，逐 rank 最大重做误差为 0。模型初始化中位数 11.99 秒，4 次推理中位数 12.49 秒，显存峰值 5,576,497,664 字节。两版原生 scorer 各接收全部 48 条并通过 `verify-gate`。[DLC 导入门结果](../evidence/chainflow-85k/DLC-RUNTIME.json) · [16 卡验收回执](../runs/chainflow-85k-16gate-v1/ACCEPTANCE.json) · [v1.1 回执](../evidence/native/chainflow-85k/gate/v1.1/summary.json) · [v2.2 回执](../evidence/native/chainflow-85k/gate/v2.2/summary.json)

完整 TUNE 入口 `src/chainflow_85k_campaign.py` 先校验两个 gate 的 checkpoint、16 个 rank 的样本数、重复精度以及两版评分凭证。`infer --wave 1..4` 在同一 16 卡布局按固定表依次推理 4,368、4,369、4,369、4,369 个场景。`combine` 验证四个波次的输入、预测 SHA 和互斥覆盖，再按原 TUNE 顺序合并 17,475 条。`score --workers 28` 用冻结的两个 native scorer，每版只读一次每场景 metric cache。`--panel tune --select-panel dev|confirmation` 复核投影保留完整 log，再读全 TUNE CSV 的已有邻帧 EC。两层投影和全部 4,441 共同留出都有各自汇总。全体结果沿用相同权重、种子和解码步数。[TUNE 波次计划](../cache/chainflow-85k/tune-waves.json) · [第一波排队回执](../evidence/c3-1202-chainflow-85k-tune-wave-01-v1-submission.json) · [全量原生评分回执](../evidence/c3-1202-chainflow-85k-tune-native-v1-submission.json)

## 本地原生结果

四波和两版官方评分都已验收。四波最慢 rank 的推理时间分别为 451.2、428.7、425.6、430.7 秒。以下分数来自 17,475 条本地预测，按固定名单取逐场景原生分。[完整预测验收](../runs/chainflow-85k-tune-v1/ACCEPTANCE.json)

| TUNE 层 | 观察数 | 源录制 | PDMS | ePDMS |
|---|---:|---:|---:|---:|
| 动作训练共同留出 | 4,441 | 16 | 93.417 | 87.067 |
| 共同留出 · 开发 | 1,161 | 5 | 96.185 | 88.551 |
| 共同留出 · 确认 | 3,241 | 11 | 92.404 | 86.510 |
| 属于作者动作训练名单 | 13,034 | 16 | 97.754 | 93.442 |
| 全部 TUNE | 17,475 | 32 | 96.652 | 91.822 |

原生结果保留完整两版逐场景记录。主对照可按共同确认面板的 11 个源录制聚类，开发面板单独展示。[逐场景 v1.1](../evidence/native/chainflow-85k/tune/v1.1/chainflow-vla-85k.csv) · [逐场景 v2.2](../evidence/native/chainflow-85k/tune/v2.2/chainflow-vla-85k.csv) · [确认 v1.1](../evidence/chainflow-85k/confirmation-v1.1.json) · [确认 v2.2](../evidence/chainflow-85k/confirmation-v2.2.json)

## NAVTEST 和 NavHard 对照

冻结的作者 85,109 个动作训练 token 与 NAVTEST 12,146 和 NavHard 5,912 的 token、log 与源录制交集均为零。NavHard 合成分支以其原始映射的录制身份纳入检查。沿用同一已验收权重、单流 seed 27 的逐 token DDIM 噪声、12 步和 8×0.5 秒输出。单卡在 4 个 NAVTEST、2 个 NavHard 原始和 2 个 NavHard 合成真实请求上通过四路原始照片及推理检查。[NAVTEST 单卡真实输入回执](../cache/chainflow-85k/targets/TEST/smoke-prediction/ACCEPTANCE.json) · [NavHard 单卡真实输入回执](../cache/chainflow-85k/targets/NAVHARD/smoke-prediction/ACCEPTANCE.json)

正式入口 `src/chainflow_85k_targets.py` 从每个请求自身的 OpenScene 元数据核对当前 F0/L0/R0/B0 图像和标定。NavHard 请求另核对四个真实历史 token。若有完整性缺口，相关面板等待四路可用的完整数据。独立全量预检、NAVTEST 三波和 NavHard 两波已登记在明确绑定节点的优先级 12。每波依赖上一波有效覆盖回执。NAVTEST 使用 v1.1 与 v2.2，NavHard 使用官方 v2.2 两阶段与 225 组聚合。逐政策预测、原生分和验收分开持久化。此公开模型的实验用途为外部对照，训练权重沿用作者发布。[NAVTEST 预检回执](../evidence/c3-1202-chainflow-85k-test-preflight-v1-submission.json) · [NavHard 预检回执](../evidence/c3-1202-chainflow-85k-navhard-preflight-v1-submission.json)
