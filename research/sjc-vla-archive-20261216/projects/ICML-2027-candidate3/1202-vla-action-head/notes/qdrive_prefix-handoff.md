# Qwen-Drive-1.0-4B 动作前缀小试

可用发布 VLM 单独提取。根目录的 9.079 GB safetensors 只含 723 个 vlm 张量。权重 HF revision 为 28484089a7cc8c335cf5089fb0745cf7c49b6eaa，供应方实现 commit 为 28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0。文件大小、配置及 tokenizer 哈希已回核到之前完整哈希验证的权重记录。实例化后，立即释放上游构造的空 planner，提取直接停在原生 direct-planning prefill。发布的 SFT/RL 规划权重和预测均未参与。 [发布与输入绑定](../cache/qdrive_prefix-manifests/INPUTS.json)

原生 direct planning 对图像、历史位姿和路线指令构造 ChatML，在空 assistant 轮次的结束换行处给动作专家提供 mRoPE anchor。没有单独的 action-start token。提取在该处结束，保留末层归一化隐状态，不生成驾驶理由或轨迹。Qwen 项目完整基线归档的主种子向量来自已生成的 assistant 理由末端，配对表征研究覆盖有限样本和层位。当前检查未找到与直接 prefill 边界及全量覆盖同时匹配的缓存。[作者实现](/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/vendor/Qwen-Drive-1.0/src/qwen_drive/modeling_qwen_drive.py) · [历史缓存口径](/mnt/workspace/Qwen-Drive/1128-batch4-rl-representation-intervention/PLAN.md)

## 输入与覆盖

| 划分 | 对齐 token |
| --- | ---: |
| TRAIN | 85,813 |
| TUNE | 17,475 |
| TEST | 12,146 |
| NAVHARD | 5,912 |

物理观测去重后为 120,979 条。NAVHARD 保留官方 225 组、450 条原始与 5,462 条合成观测。本轮重新核对了全部 70,944 条 NAVHARD 相机路径及长度。两个时间槽异常按原适配器复用在当前时点已到达的图像。TRAIN、TUNE、TEST 同样按原 Qwen-DLC 输入清单对齐已有 corpus token、log 与原始帧定位。 [NAVHARD 核查](../evidence/qdrive_prefix/navhard-inputs.json)

| 属性 | Qwen-Drive 原生 direct prefill | ReCogDrive 已有前缀 |
| --- | --- | --- |
| 图像 | CAM_F0、CAM_L0、CAM_R0 各四帧，保留最近 1.5 s | 当前前视；三视实验使用当帧三路 |
| 自车观测 | 原生 16 个名义 10 Hz 位姿和速度、加速度，文本呈现四个 2 Hz 历史采样及导航 | 四个位姿与原 24 维 aux |
| VLM | Qwen3.5，BF16/SDPA，mRoPE，保持原非固定长度和 native 图像分辨率预算 | InternVL，BF16，原模板填充至 2,800 tokens |
| 特征 | 67×2560 FP16，左/前/右最新帧空间 8×8，另有全部视觉 token 均值、文本均值、末 token | 67×1536 FP16 |

新分块同时存原 corpus 的 24 维 aux 与原生位姿和动态数组。原监督目标只在 TRAIN 和 TUNE 独立储存，模型前向结束后才读标签。因相机时序和输入历史不同，直接比较两条编码管线的结果同时涉及传感器与骨干差异。

## DSW 与算力预算

真实 TRAIN、TUNE 各六条。两类各取一个原生对照，最终归一化隐状态、8 层 full-attention K/V 与 mRoPE anchor 均逐元素一致。只保留观察字段并追加无关未来帧后，整个模型输入逐元素不变。实际未填充序列 4,346–4,350 tokens，其中视觉 token 均为 4,017。峰值显存 10.47 GB，单实例加载 50.4 s，11 条热样本平均 1.561 s，中位 1.460 s，约 0.641 条／s／卡。 [实测回执](../evidence/qdrive_prefix/dsw-native.json)

| 提取分片 | 行数 | 最忙卡行数 | 16 卡暖态估算 | 前缀体积 |
| --- | ---: | ---: | ---: | ---: |
| TRAIN-4k | 4,000 | 250 | 6.50 分钟 | 1.37 GB |
| TRAIN-20k | 20,000 | 1,250 | 32.52 分钟 | 6.86 GB |
| TUNE-dev | 1,577 | 124 | 3.23 分钟 | 0.54 GB |
| TUNE-confirmation | 15,859 | 995 | 25.89 分钟 | 5.44 GB |
| TEST | 12,146 | 764 | 19.88 分钟 | 4.17 GB |
| NAVHARD | 5,912 | 370 | 9.63 分钟 | 2.03 GB |

每卡 1 个常驻进程，每块 64 条，同一原始日志尽量同卡。首批 20k＋dev 暖态约 35.75 分钟，含确认的三阶段约 61.64 分钟，加 TEST／NAVHARD 观察约 91.15 分钟。全 NAVTRAIN 103,288 条理想均摊约 2.80 小时，四个全量划分 121,346 条约 3.29 小时。各阶段另计加载、CPFS 争用与写盘。初测分块两条含启动耗时 81 s，16 路实测吞吐待实际分配后验收。 [完整 16 路布局](../cache/qdrive_prefix-panels/LAYOUT-16.json)

## 配对清单与合装

TRAIN-20k 与原 clean 面板逐 token 同序，TRAIN-4k 是它的前缀。TUNE-dev 的 1,577 个 token 来自 6 个录制源，确认集 15,859 个 token 来自另 26 个源。39 条原已排除的同源记录维持排除。TEST 与 NAVHARD 仅进入观测分片。ReCogDrive 与 Qwen 三个开发及确认面板采用相同顺序，共享同一份 token、log、aux 与监督文件，前缀分别保留 1,536 维与 2,560 维。真实两条 clean TRAIN 样本的写入、读取和双骨干合装已验收。 [面板身份](../cache/qdrive_prefix-panels/PANELS.json) · [分块合装验收](../evidence/qdrive_prefix/paired-cache-fixture.json)

## 接口

以下命令在任务包根目录执行。提取留给实际分配 16 卡后启动。

```bash
python -B src/qdrive_prefix_inputs.py
python -B src/qdrive_prefix_panels.py
qpython=/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/bin/python
CUDA_VISIBLE_DEVICES=0 "$qpython" -B src/qdrive_prefix_smoke.py \
  --output "$PWD/evidence/qdrive_prefix/dsw-native.json"

bash src/qdrive_prefix_extract_16.sh cache/qdrive_prefix-features TRAIN-20k TUNE-dev
bash src/qdrive_prefix_extract_16.sh cache/qdrive_prefix-features TUNE-confirmation
bash src/qdrive_prefix_extract_16.sh cache/qdrive_prefix-features TEST NAVHARD

for panel in TRAIN-20k TUNE-dev TUNE-confirmation; do
  python -B src/qdrive_prefix_corpus.py --panel "$panel" --backbone recog
  python -B src/qdrive_prefix_corpus.py --panel "$panel" --backbone qwen
done
```

16 卡使用实际 CUDA_VISIBLE_DEVICES。单例用 QDrivePrefix 载入一次，native_observation 读取已绑定的 case，再调用 encode(scene)。离线 loader 为 QDriveFeatureStore，可按 token 读 prefix 和 aux，details 返回原生动态及 grid，label 单独读取原监督。合装产物位于 cache/qdrive_prefix-corpus/{recog,qwen}/面板名，Qwen 训练侧输入需按 2,560 维配置投影层。
