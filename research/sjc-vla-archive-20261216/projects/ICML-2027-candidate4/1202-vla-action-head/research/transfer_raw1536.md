# HUGSIM 严格 raw1536 零样本迁移

比较公开 ReCogDrive-2B-IL 和从 NAVSIM 冻结的连续直接动作头。两臂读取各自闭环中同一观测口径的当前 `CAM_FRONT` 和可见自车状态。射线渲染、交通演化、地图、初始状态、模拟时钟和计分由同一份冻结 HUGSIM 控制。正式双臂完整覆盖 436 个发布配置和 81 个重建，严格上游控制器与 S0 是主协议，航向修正版单独作为敏感性分析。[早期 384 维协议](transfer.md) · [本次原始 VLM 协议](raw_vlm.md)

| 臂 | VLM 接口 | 动作 |
| --- | --- | --- |
| 公开原生 IL | 同一公开 VLM，发布的左 padding 与全 2,800×384 原生投影位置 | 发布的 FP32 动作专家、5 步 DDIM |
| strict raw1536 | 同一公开 VLM，2,800 长度右 padding、最终归一化隐状态、64×1536 BF16 槽及 64 位 mask | `continuous_policy.DrivingPolicy` 用视觉和同一 24 维状态生成一条连续轨迹 |

两臂的有效 prompt token、RoPE 位置、图像预处理后的 BF16 像素、起始 RGB 和自车状态须逐项匹配。两套 padding 保留各自训练或发布入口的数值口径。strict raw1536 只有公开 VLM 与本轮连续头，公开 IL 投影和专家由对照进程独立持有。真实后继图像和状态由各自动作闭环产生。每次将八个 `[前向米, 左向米, 航向弧度]` 的位姿转换成控制器的 `[−左向米, 前向米]`。航向保留在 trace，两个固定控制器都从二维路径求控制航向。

仿真种子由场景名决定，两臂、两控制器和所有 S 索引共享同场景种子。模型 RNG 按场景、步和公开 S 索引确定。每个场景的所有变体在同一张卡完成，逐步核对模型种子和轨迹轴。直接头是确定型，三次公共随机流描述对照采样波动，不能作为直接头的三个独立训练种子。

## 冻结和运行

输出根目录保存 `protocol.json`。它绑定公开 VLM 和原生 IL 权重、最终直接头 checkpoint 的 SHA256、完整场景 YAML、Python 和包版本、gsplat 与 simple_knn 二进制、发布模型与本项目入口源码。新入口文件没有被加入旧 384 协议的文件 glob。正式运行须使用由 NAVSIM 冻结的连续头；五更新接线权重仅可用于不超过 8 步的工程门。

```bash
# DSW, same task directory
src/transferraw_hugsim.sh prepare --root runtime/transfer_raw1536_gate \
  --checkpoint runtime/continuous-raw-gpu-reference/weights.pt \
  --policy-module continuous_policy --feature-width 1536 --smoke --max-steps 3 \
  --noises 0 --controllers strict_upstream corrected_heading_v1
src/transferraw_hugsim.sh launch --root runtime/transfer_raw1536_gate --gpus 1
```

将 `FROZEN_HEAD` 指向正式连续头权重。从 DSW 冻结清单，在公共节点分别执行 launch，保持任务包为工作目录。正式入口验证 16 张 PPU-ZW810E、SDK 13、与工程门一致的 Python 3.12 环境；一张卡一个模拟器和当前臂的一个 VLM 进程。同一清单重试跳过已有合格回执。

```bash
src/transferraw_hugsim.sh prepare --root runtime/transfer_raw1536_strict_s0 \
  --checkpoint "$FROZEN_HEAD" --policy-module continuous_policy --feature-width 1536 \
  --controllers strict_upstream --noises 0
src/transferraw_hugsim.sh launch --root runtime/transfer_raw1536_strict_s0 --gpus 16

src/transferraw_hugsim.sh prepare --root runtime/transfer_raw1536_corrected_s0 \
  --checkpoint "$FROZEN_HEAD" --policy-module continuous_policy --feature-width 1536 \
  --controllers corrected_heading_v1 --noises 0
src/transferraw_hugsim.sh launch --root runtime/transfer_raw1536_corrected_s0 --gpus 16

# When the three-noise budget is available before submission, this root includes the S0 primary.
src/transferraw_hugsim.sh prepare --root runtime/transfer_raw1536_s012 \
  --checkpoint "$FROZEN_HEAD" --policy-module continuous_policy --feature-width 1536 \
  --controllers strict_upstream corrected_heading_v1 --noises 0 1 2
src/transferraw_hugsim.sh launch --root runtime/transfer_raw1536_s012 --gpus 16
```

全部 S0 包含 1,744 回合，两个控制器各 872 回合。S0/S1/S2 包含 5,232 回合。按已记录的历史公开 IL 单回合耗时、均匀分摊到 16 张卡的估算，S0 全部约 0.68 节点小时，三噪声约 2.03 节点小时。这项外推尚未用新头完整回合验证，节点启动、渲染冷启动及新头回合时长会改变账单。[历史耗时来源](../records/transfer_cost_reference.json)

## DSW 工程门

一张 PPU-ZW810E 已完成 KITTI-360 无地图和 nuScenes 带地图共两场景，覆盖两臂、两控制器，S0 每回合 3 步，共 8 回合和 24 次决策。4 个首帧配对的原 RGB、图像预处理张量、可见自车状态、有效 token 与 RoPE 位置、仿真和策略种子逐项全等。raw1536 的 3 个图像 tile 对应 12 个有效视觉槽，加 12 个文本槽。每条输出轨迹有限且满足控制坐标变换。工程入口阻断官方评分，输出无官方分数字段内容或文件。运行耗时 351.3 秒，包含工作区地图缓存复制和冷启动。工程权重只用于本门。[健康回执](../records/transfer_raw1536_gate.json) · [首帧配对](../runtime/transfer_raw1536_gate/paired-observations.json) · [冻结协议](../runtime/transfer_raw1536_gate/protocol.json) · [入口 SHA256](../records/transfer_raw1536_source.sha256)
