# 冻结 ReCogDrive 条件与轨迹数据

本轮新动作头复用公开 ReCogDrive 2B 的当前前视相机、四帧自车历史及导航命令。冻结 InternVL 和公开 IL 动作头输入投影。TRAIN 与 TUNE 的相机、状态及官方记录后续位姿按样本 token 联接。新头和匹配学习对照共享同一份 64-token 条件缓存与样本清单。公开 IL 原生对照使用同一版本的冻结 VLM 提取完整的 2,800-token 投影序列、发布权重和五步 DDIM。[模型身份](/mnt/workspace/ReCogDrive/1115-cold_start_posttraining_comparison_batch22/manifests/ORIGINAL_MODELS_V1.json) · [VLM 编码](../src/features_online.py) · [原生 IL 入口](../src/features_native_il.py)

## 数据与复核

| 切分 | 场景 | 会话 | 日志 | 本轮用途 |
| --- | ---: | ---: | ---: | --- |
| TRAIN | 85,813 | 130 | 1,008 | 拟合与监督 |
| TUNE | 17,475 | 32 | 184 | 选模与消融验证 |
| 独立 NAVTEST | 12,146 | 44 | 136 | 方法与权重冻结后的泛化终评 |
| NavHard | 5,912 | 按两阶段组保留 | 按两阶段组保留 | 225 个完整组的终评 |

TRAIN、TUNE、独立 NAVTEST 的 token 和会话两两无交集。NavHard 有 450 个原始观测和 5,462 个合成观测，与 TRAIN/TUNE 的 token 交集为 0，与 NAVTEST 有 367 个相同 token。已按逐组顺序对比 NavHard 原图观测与评分清单，5,912 张当前前视图路径均可见。两套终评分别按各自协议报告。[切分索引](/mnt/workspace/ReCogDrive/1115-cold_start_posttraining_comparison_batch22/manifests/DATA_V2.json) · [NavHard 数据契约](../records/features_navhard_contract.json)

每条样本的 `aux` 为 24 维 float32，前 12 维为 4 个过去及当前的后轴姿态，随后为 4 维导航 one-hot、2 维速度和 2 维加速度，最后重复一次导航 one-hot，沿用原生动作专家的输入布局。训练和验证的 `gt` 为从当前后轴坐标系出发的 `[8,3]` 未来位姿，0.5 秒一帧，单位米和弧度。NAVTEST 和 NavHard 的缓存不带未来动作。训练标签 5 个真实样本与旧 B22 原始数据提取参考的 `GT` 和 `aux` 逐元素全等。[具体实现](../src/features_online.py) · [B22 工程检查来源](/mnt/workspace/ReCogDrive/1115-cold_start_posttraining_comparison_batch22/engineering/training_inputs_v1/COMPLETE.json)

B22 的历史 TRAIN `aux.npy`、`GT.npy` 和全局索引 `mapping.npy` 可以只读复用。32 个 rank 的索引已双向核对，TRAIN 有完整监督，TUNE 的 GT 为零占位，独立 NAVTEST 无记录。直接读取用 `HistoricalTrainTargets().batch(indices)`，传入冻结 TRAIN 的 global index。B22、B13 和 B21 的历史全量 ReCogDrive 隐状态文件经历 11/24 清理。B21 保留的 `scene.npy` 属于 DrivoR 的独立视觉编码器。B1 独立 NAVTEST 仍有逐 token 的原始 `[2800,1536]` FP32 VLM 缓存，无配套 TRAIN 全量覆盖。Alpamayo 的 NAVSIM 后训练缓存是六槽图像，Qwen-Drive 的隐藏向量实验覆盖特定中间层及少量配对文本样本。[B22 标签验收](../records/features_targets_contract.json) · [清理记录](/mnt/workspace/ReCogDrive/1124-storage-cleanup-reproducibility/CLOSEOUT.json) · [DrivoR 原始提取入口](/mnt/workspace/ReCogDrive/1113-minimal_repair_workflow_cost_batch21/code/b21_raw_prefix_v3.py) · [Alpamayo 缓存说明](/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/cache_opt/README.md) · [Qwen-Drive 表征实验](/mnt/workspace/Qwen-Drive/1128-batch3-rl-representation-analysis/PLAN.md)

## VLM 表示与实际吞吐

公开 VLM 使用 2,800 个左填充位置，语言主干结束后为 1,536 维，发布 IL 的线性投影给出 384 维条件。64 槽方案将每个 448 像素视觉 tile 的 16×16 图像 token 网格做 2×2 分区均值，保留原 tile 顺序及预处理附加的缩略图。视觉槽留 52 位，对应最多 13 块。模板中所有非图像且非 padding 的文本位置按原序分为 11 段求均值，最后有效 token 单独保留。文本段内可同时含固定提示模板和状态信息。无助手生成答案，图像和历史输入也不含未来轨迹。池化及落盘 BF16 带来信息压缩，完整原生对照保留 padding 位置及全部原始投影值。32 槽选项改为每视觉 tile 一均值，其余文本槽和末 token 同理。缓存项附原 tile 数量，未使用的视觉槽由 `mask` 排除。[输入与池化源码](../src/features_online.py)

DSW 单卡在四个切分各完成两个真实场景。初始冒烟的稳态样本为 0.37–0.45 s，峰值 reserved 5.55 GiB。相机置零后历史状态、导航和 mask 保持相同，64×384 条件改变的 RMS 为 1.233。当前版本保留权重原始 BF16 dtype 与其他缓冲区的原始精度。与旧 B22 环境比较，两个同 token 的 mask、aux 和 GT 全等，投影后的有效 token RMS 差为 0.369 和 0.318，历史条件本身的 RMS 为 2.488 和 2.417。历史逐值等价范围只用于诊断，正式配对使用同一次环境提取。[DSW 数值回执](../records/features_dsw_parity.json)

| 真实 DLC 并发 | 场景 | 各进程去掉首样本后的中位秒/场景 | 按并发数换算的中位场景/秒/卡 | 短窗含冷启动场景/秒/卡 |
| --- | ---: | ---: | ---: | ---: |
| 16 卡，每卡 1 进程 | 128 | 0.3924 | 2.55 | 0.605 |
| 16 卡，每卡 2 进程 | 128 | 0.5612 | 3.56 | 1.414 |

两组输出的 token、索引、mask、状态、标签和条件逐元素全等。DLC 的 16 张卡均为 PPU-ZW810E，Torch 2.11、Transformers 5.12.1。每进程峰值 reserved 为 5.55 GiB。2 进程的中位换算速率提高约 39.8%。它是短样本稳态吞吐估计，正式实际吞吐按完整读取和提交时间计。[真实 16 卡验收](../records/features_dlc_16_audit.json) · [冻结源码 SHA256](../manifests/features_source.sha256)

## 使用入口

```bash
src/features_launch.sh prepare --root runtime/features_v1 --split TRAIN TUNE TEST NAVHARD
src/features_launch.sh launch --root runtime/features_v1 --split TRAIN TUNE --gpus 16 --processes-per-device 2
src/features_launch.sh status --root runtime/features_v1 --split TRAIN TUNE
```

场景块分别写入内存映射可读的数组，提交回执与数组同目录原子公布。重跑按相同规划跳过已完成块。默认每四个 TRAIN 块接一个 TUNE 块，同一 rank 跨块复用加载后的模型。打开 `PackedVLA(root, "TRAIN", allow_partial=True)` 可以冻结当时已提交的场景快照，工程调试可以先开始。正式配对使用同一套冻结场景 ID，默认等整份切分覆盖后读取。单进程读缓存峰值只保持一个块的 mmap，不预读全量 VLM 张量。[数据接口](../src/features_data.py) · [提取与分片](../src/features_pack.py)

```python
from torch.utils.data import DataLoader
from features_data import PackedVLA, collate_vla

dataset = PackedVLA("runtime/features_v1", "TRAIN")
loader = DataLoader(dataset, batch_size=32, collate_fn=collate_vla)
batch = next(iter(loader))
# batch["z"], batch["mask"], batch["aux"], batch["gt"], batch["index"], batch["token"]
```

NavHard 原图在线输入可调用 `NavHardCases().selected_cases()`，再交给相同的 `FrozenReCogDrive.one(case, tokens=64)`。小规模端到端评分选用 `smallest_group()` 的 12 个场景。推理 JSON 每个键为 token，每值为 8×3 位姿，可直接使用任务的评分入口。HUGSIM 在线适配复用既有闭环脚本的 0.5 秒因果历史、导航和坐标约定，保留每集独立历史及当前 `CAM_FRONT`。已验证坐标与历史构造契约，当前未完成新头的渲染闭环跑验。[NavHard 原图桥接](../src/features_navhard.py) · [HUGSIM 原图桥接](../src/features_hugsim.py) · [HUGSIM 坐标契约](../records/features_hugsim_coordinates.json) · [评分说明](scoring.md)

## 公开 IL 原生对照

`features_native_il.py` 复用本地已验收的公开 ReCogDrive-2B-IL 加载路径，严格载入发布权重。新提取器已执行发布模型的线性投影，原生控制只将该层设为恒等映射，其余原生动作输入、全 2,800 位置以及五步 DDIM 流程保留。每 token 的初始随机种子为 `SHA256(token|20261008|noise)` 前 8 位。入口输出规则与任务的正式评分一致，另记录 VLM 与头各自时间。本轮在 Python 3.12、Torch 2.11 与 Transformers 5.12.1 环境完成原生活动头小样本，Transformers 5 分支显式补回发布配置的四组默认值，仍严格载入全部权重。[预测入口](../src/features_native_il.py) · [近期公开模型入口](/mnt/workspace/ICML-Drive-Composition/1202-factorial-policy/src/public_recog/infer.py)

```bash
python -B src/features_native_il.py --split TUNE --limit 2 \
  --output records/features_original_il_smoke.json

python -B src/features_native_il.py --split NAVHARD --small-hard-group \
  --output records/features_original_il_navhard_smoke.json
```

历史公开 IL 同模型证据包括原图 DSW 轨迹复现和真实 16 卡、16 场景、五噪声对照，所对比轨迹最大绝对误差均为 0。第 21 批纯官方原图路径 128 条稳态观测的 P50 为 517.76 ms，P95 为 526.27 ms，标量运算估计为 16.67 TFLOPs 每请求，其中约 72.38 GFLOPs 来自五步动作头及其接口。历史纯官方 VLM 还计算了词表 logits，时延和 FLOPs 按历史配置引用。后续比较使用同一当前图像与状态、同一前端、同一设备、独立计时和本轮全量评分。[旧原图 DSW 复核](/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/il_baseline/resources/DSW_GPU_GATE.json) · [旧真 16 卡复核](/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/il_baseline/resources/REAL_GPU_GATE.json) · [旧官方成本](/mnt/workspace/ReCogDrive/1113-minimal_repair_workflow_cost_batch21/stage3_official_base_optimization_v1/acceptance/OFFICIAL_BASELINE_V1.json)

本轮 DSW 原图和原生头已完成 TUNE 2 条、NAVTEST 2 条和完整 NavHard 组 12 条。旧参考文件逐条核对 SHA，来自同一 token 与噪声索引 S0。两环境最大逐 waypoint 平面差分别为 0.0942、0.1450、0.1492 m，最大航向差分别为 0.00124、0.00544、0.01806 rad。去掉每次启动首条后的原图与原生头合计中位时延为 0.537、0.505、0.491 秒，NavHard 前端与原生头分项中位为 0.375、0.117 秒。峰值 reserved 为 5.623 GiB。旧参考用于工程误差核查，当前正式评分需使用最新预测。[同种子逐场景核对](../records/features_native_il_history_audit.json)

完整原生对照的 16 卡入口沿用每卡独立进程和相同 ReCogDrive 原图推理。生成端按冻结 token 切分，阶段结束后逐 rank 校验覆盖、权重指纹、种子和轨迹形状。分片可复用，合并输出 `features_predictions.json`。建议确认新代表后按同一输入切分、评分版本和本机实测记录分别运行两份终评。当前 16 卡提取入口已有实测；原生头的并行合并入口仍待对应正式运行回执。[原生并行启动](../src/features_native_launch.py) · [原生源码指纹](../manifests/features_native_source.sha256)

```bash
python -B src/features_native_launch.py \
  --split TEST --output runtime/features_native_test \
  --processes-per-device 2 --seed 20261008 --noise 0

python -B src/features_native_launch.py \
  --split NAVHARD --output runtime/features_native_navhard \
  --processes-per-device 2 --seed 20261008 --noise 0
```
