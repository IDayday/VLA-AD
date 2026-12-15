# Qwen-Drive 第二骨干的同观测静态库复现

建议优先用一台 16 卡节点提取 TRAIN 和 TUNE。这能检验同一静态库损失的前端依赖，基础训练、三种损失和原主头冻结状态均保持独立。DSW 实测单卡热步含日志读取为 2.15 场/秒。按 16 卡理想扩展，TRAIN+TUNE 约 50 分钟，全部四分割约 59 分钟。假定真实 16 卡达到理想吞吐的 70%–90%，分别约 56–72、65–84 分钟，另计冷启动。两个正式并发门给出实测后再更新成本。

## 公开权重及前视条件

本地模型是 Qwen/Qwen-Drive-1.0-4B 的公开 revision `28484089a7cc8c335cf5089fb0745cf7c49b6eaa`，上游源码 commit `28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0`。按发布 LFS 指纹重新读取了 9,078,630,512 字节主体，SHA256 为 `b9de4bf448f57485fdaa45c60b1eea8e41a4b6ae82ec0cee8855a1e0301caccc`。严格载入的 723 项均属于 `vlm.model.*`。未实例化规划专家，也不读取 SFT/RL 规划权重。上游曾运行的入口和依赖由项目 README 说明，用来确认资产和训练输入约定。[项目 README](/mnt/workspace/Qwen-Drive/README.md) · [发布权重清单](/mnt/workspace/Qwen-Drive/weights/Qwen-Drive-1.0-4B/manifest.json)

上游原生规划 `DrivingScene` 强制前方、前左、前右三视角，每个视角按现有入口读四帧。没有缺视角规划 mask 的替代协议。这里复用发布 VLM 的官方 `QwenDriveProcessor.encode_vqa` 单图 patchify 和裸 Qwen3.5 的 multimodal RoPE，输入与当前实验相同的一张当前前视 RGB、四个已观测自车位姿和导航文本。其他视角与历史图像都不补齐。提示用固定右填充，留空助手响应。一次 BF16 SDPA 前向读取最后一层隐藏状态，全程无生成、无原动作专家、无未来标签和无外部评测成绩。此设计称前视同观测的第二骨干复现，任何指标需保留这一输入定义。[官方 VLM 输入](/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/vendor/Qwen-Drive-1.0/src/qwen_drive/scene.py) · [项目适配器](../src/qwen_backbone.py)

合并的图像 token 网格按空间位置池化为固定 4×13 的 52 个图像槽。12 个非图像槽用按序池化加最后一个合法位置，显式状态仍为 24 维。宽度从主体配置检验，真实输出为 64×2560 BF16。所有 52 个有效图像槽送给现有单轨动作头，法向、轨迹接口和损失结构同第一骨干。原来的 52 槽保留布局和 Qwen 网格不同，这种前端差异属于复制条件。

## 静态库的精确配方

原始输入来自当前任务的 `runtime/raw_vlm_causal_v1` 四个既有场景清单。提取不读任何 GT。对每个输出块检查输入清单、数目、完整 token、索引和数组 SHA。TRAIN、TUNE、TEST、NAVHARD 源分别是 85,813、17,475、12,146、5,912 条，NavHard 中有 450 个 16 字符和 5,462 个 17 字符键。输出用自适应 Unicode 宽度，合并前后逐键校验。整张 TRAIN/TUNE 的 token 与既有静态采样索引集已对上。仅在头训练阶段，现有 BC 项继续使用本项目 TRAIN 标签，TUNE/TEST/NavHard 合并包不包含未来 GT。[抽取入口](../src/qwen_backbone_pack.py) · [同索引组包](../src/qwen_backbone_corpus.py)

主复制是 `rank_levels` 的等秩收益层。三个独立种子首先各自复用原静态反转监督的 14,000 步初始化配方，训练本 Qwen 观察对应的宽 192、深 2 的共同连续头。每个 Qwen 暖头之后固定训练 `rank_levels`、收益跳幅层 `levels`、`single_level`、`hard_regression` 四个连续头，采用各自的原 `level-confirm` trial，7,200 步、每步 40 对。主 `rank_levels` 的 margin 为 0.25，偏好权重为 0.111915。共同初始参数字段为空，各试验绑定自有 Qwen 暖头，启动核验暖头种子、方法、特征签名和具体权重 SHA。

独立从头组为宽 192、深 2、26,000 步、每步 48 对，采用 270781 和 270782。五个静态目标为 `rank_levels`、`levels`、`single_level`、`hard_regression`、普通 `distill`。四个原有目标照用 `capacity-screen` 的相应 192 宽试验，`rank_levels` 的偏好权重与 margin 取原冻结目标。两组分别按每个种子核对首批完整标签与全程场景、动作 ID 的曝光 SHA。

动作库只参与已有训练目标，推理输出一条连续轨迹。开发集只保存预测文件。Qwen 复制和原 ReCogDrive 主模型使用各自冻结身份与报告列。[训练入口](../src/qwen_backbone_train.py) · [网格验收](../src/qwen_backbone_grid.py) · [主暖头复制](../config/qwen-backbone-grid.json) · [独立从头配方](../config/qwen-backbone-scratch.json)

## 真实 DSW 门与资源

PPU-ZW810E、PyTorch 2.11、CUDA SDK 13、Transformers 5.12.1 单卡通过 TRAIN 7、TUNE 3、TEST 2、NavHard 2 条观测。两个 NavHard 样本覆盖两种键长度，17 字符真样本在块内和合并后完整保留。实际前向使用模型自带的 torch 实现作为缺少可选线性注意力扩展时的路径，峰值保留显存 8.99 GiB。13 个热样本从原日志读取到已生成数组约 2.15 场/秒。四小块的落盘、哈希和回执合计约 0.21 秒，属于小块观察，正式 I/O 由 CPFS 和双并发门实测。单从缓存 BF16 数组计，TRAIN/TUNE 占 31.52 GiB，四切分共 37.03 GiB，组包会再生成一份相同大小的有序数组。两进程每卡的保留显存上界约 18 GiB；16 卡节点可先按 P1 至少 16 核、P2 至少 32 核申报，实际峰值见吞吐门。DSW 用同一批真实缓存图像验证共同暖头、四项暖启动与五项从头训练。每试验执行 2 步并输出 TUNE 单轨。[键和部署门](../records/qwen_backbone_identity_gate.json) · [暖启动小训练配对](../runtime/qwen_backbone_dsw_compare_v2/matched-exposure.json) · [从头小训练配对](../runtime/qwen_backbone_dsw_scratch_v2/matched-exposure.json)

## DLC 公共吞吐门和自动选择

两组共用已冻结的同一 TRAIN manifest，没有读其他切分。固定 256 条真实场景、32 个源日志、64 个四样本块，含全部 7 个 DSW TRAIN token。P1 每个工作进程真实接收 16 条，P2 每进程 8 条。逐 rank 日志、分块回执、输入与设备分配共同验证 16 张卡均真实处理场景。分别保存整体耗时、逐进程去掉首样本的热速率、显存保留峰值和每卡进程保留量总和。三个数值对照必须逐位相同，即 P2 对 P1 以及两臂各自对 DSW 的共同场景。误差会记录最大绝对值和 RMS。任一不一致暂停自动选择。按含权重 SHA 检查的端到端耗时选最快，P2 优势在 3% 内时保留 P1。[冻结清单](../runtime/qwen_backbone_perf/manifest.json) · [计时与核验入口](../src/qwen_backbone_throughput.py)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# Each run uses a genuine allocated 16-card node.
python -B src/qwen_backbone_throughput.py run --root runtime/qwen_backbone_perf --arm p1
python -B src/qwen_backbone_throughput.py run --root runtime/qwen_backbone_perf --arm p2
# CPU comparator after both arm receipts.
python -B src/qwen_backbone_throughput.py compare --root runtime/qwen_backbone_perf
```

## 完整提取、训练和观察接口

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# CPU preparation only.
python -B src/qwen_backbone_pack.py prepare --root runtime/qwen_backbone_full \
  --split TRAIN TUNE TEST NAVHARD
# Get the validated concurrency before running the selected formal job.
PROCESSES=$(python -B -c 'import json; r=json.load(open("runtime/qwen_backbone_perf/comparison.json")); assert r["status"]=="pass"; print(r["best"]["processes_per_device"])')
python -B src/qwen_backbone_pack.py launch --root runtime/qwen_backbone_full \
  --split TRAIN TUNE --gpus 16 --processes "$PROCESSES"
python -B src/qwen_backbone_corpus.py --features runtime/qwen_backbone_full \
  --out runtime/qwen_backbone_corpus --split TRAIN TUNE

python -B src/qwen_backbone_grid.py --grid config/qwen-backbone-warm.json \
  --out runtime/qwen_backbone_warm --devices 3
python -B src/qwen_backbone_grid.py --grid config/qwen-backbone-grid.json \
  --out runtime/qwen_backbone_grid --devices 12
python -B src/qwen_backbone_grid.py --grid config/qwen-backbone-scratch.json \
  --out runtime/qwen_backbone_scratch --devices 10
```

若此阶段已获授权提取冻结终评的观测，另以同一根启动 `--split TEST NAVHARD`，其动作预测与评测保留在后续的冻结流程。可用 `from qwen_backbone import QwenBackbone` 处理 `{token, images:[当前 RGB], raw_states:[四帧已观测状态]}`，再调用 `from qwen_backbone_policy import DrivingPolicy` 的 `from_features(z, mask, aux)`。普通 TUNE 导出已有标准 `{token:[8,3]}`，无候选或原生规划结果。正式吞吐、提取与静态库训练各以其对应公共回执为准。[源码签名](../records/qwen_backbone_source.sha256)
