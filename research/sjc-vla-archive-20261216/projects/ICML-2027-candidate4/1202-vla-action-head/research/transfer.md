# HUGSIM 零训练迁移

以 NAVSIM TUNE 冻结的新动作头和公开 ReCogDrive-2B-IL 为两臂。双方在每次重规划直接读取各自闭环仿真生成的当前 `CAM_FRONT` 和已观测自车历史。HUGSIM 只用于权重冻结后的评价。采用原 ReCogDrive 的仿真与评分循环、单前视输入和两套已记录控制器，分别聚合其结果。[原闭环协议](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/resources/PROTOCOL.json) · [本轮入口](../src/transfer_hugsim.sh)

| 数据来源 | 发布配置 | 重建场景 |
| --- | ---: | ---: |
| KITTI-360 | 113 | 26 |
| nuScenes | 88 | 18 |
| PandaSet | 127 | 15 |
| Waymo | 108 | 22 |
| 合计 | 436 | 81 |

三份冻结场景清单逐项一致。使用小写 `/mnt/data/hugsim` 的 compatible YAML，已实读逐 SHA 核对 436 个 YAML、81 个重建目录的 `cfg.yaml`、`scene.pth`、`ground_param.pkl` 和 `meta_data.json`。16 个 nuScenes 配置依赖独立 HD 地图缓存。运行时将已有缓存复制到任务包，再让地图读取器从副本工作。nuScenes `scene-0010` 无发布配置。动态车路径、Waymo 一个速度字符修正和其它兼容变更以迁移记录为准。[数据说明](/mnt/data/hugsim/README.txt) · [静态验收](../runtime/transfer_cpu_final/cpu-gates.json)

## 观测、动作与评分

物理按 0.25 秒步进，规划输出八个位姿、时间间隔 0.5 秒，预测时域 4 秒。HUGSIM `CAM_FRONT` 450×800，两个固定冒烟配置经相同 InternVL 图像预处理均得到 2 个图像 tile 加 1 个缩略图。自车历史取到当前时刻为止的 `−1.5、−1.0、−0.5、0` 秒位姿。初始化缺少历史时由起始速度做匀速回推，后续对已观测状态插值。状态包含速度、加速度、转角及已提供的导航命令，坐标以 HUGSIM 发布的 `ego_box` 参考点接入旧桥接。[观测构造](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/frozen_code/r006/hg_observations.py) · [新模型桥接](../src/transfer_actor.py)

新头用与 NAVSIM 训练相同的 64×384 图文槽和有效 mask。投影池化张量先往返 BF16，再以 GPU float32 单场张量调用 `DrivingPolicy(checkpoint, device).from_features(z, mask, aux)`，mask 为 bool，aux 为 24 维 float32。公开 IL 走相同的原图 VLM，保留全部 2,800×384 投影位置、原生 FP32 动作专家和 5 步 DDIM。每个重规划都执行冻结 VLM，仿真可见的之后图像与状态随各策略的动作自然分化。[模型加载与转接](../src/transfer_actor.py) · [公开 IL 入口](../src/features_native_il.py)

模型输出为 `[x 前, y 左, yaw]`，长度单位米，航向为弧度。控制器的二维轨迹按 `[−y, x]` 提交，表示右、前。严格版与修正版均由路径点差分导出控制器航向，修正版把表达式改为 `atan2(Δright, Δforward)`。原生预测 yaw 保留在决策 trace。CPU 复验实际 iLQR，直行严格版结果为 +0.4 rad/s，修正版为 0，左右样例的修正版为 −0.092 与 +0.092 rad/s。世界坐标变换用 90° 的固定姿态做了数值核对。[控制器修正](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/frozen_code/r006/hg_controller_diagnosis.py) · [CPU 证据](../runtime/transfer_cpu_final/cpu-gates.json)

仿真种子取 `SHA256("HUGSIM_simulator|" + scenario_id)` 前 8 个十六进制字符，模型种子取 `SHA256(token + "|20261008|" + noise)` 前 8 字符，逐步 token 由场景和决策序号派生。仿真与策略位于不同进程。两臂每个配对场景分到同一实际卡，检查首帧 RGB、观测状态、仿真种子和动作种子完全一致。由同一发布的物理循环处理自然终止。沿用 r006 的上限判断，若此前均未终止，程序实际记录至第 401 个控制动作。记录原生七项及 trace，HD-score 等于官方该场景驾驶分乘路线完成度。先对同场景的噪声重复平均，然后按域、全体和四域宏平均汇总。两臂差值按重建场景做配对 bootstrap。[冻结仿真循环](/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/frozen_code/r006/hg_loop.py) · [汇总实现](../src/transfer_summary.py)

## 已完成的门与运行入口

Python 3.12.3、Torch 2.11、CUDA SDK 13 当前镜像成功载入 Open3D+libGL、`simple_knn._C` 与预构建 `gsplat.csrc`。SDK 13 使用 Alpamayo 的既有 HUGSIM 渲染轮子。代码中的 SDK 12 映射指向 Qwen-Drive 的对应 ABI 目录。CPU 已检查单前视配置、历史、坐标、控制器与聚合。GPU gate 仍需要实际场景渲染、转接到真模型、时步和官方评分；16 卡使用目标镜像重新核对真实 CUDA 算子及地图读取。[当前 CPU 证明](../runtime/transfer_cpu_final/cpu-gates.json) · [已有渲染环境](/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/manifest.json)

已准备原生 IL 的八步工程冒烟和完整两场景冒烟。工程场景固定为地图 free 的 `kitti360/scene-10320_10520-easy-00` 与使用地图的 `nuscenes/scene-0013-hard-00`。这两组覆盖相机和地图依赖。标准完整 HUGSIM 评价等新头 checkpoint 和 `src/policy.py` 冻结后生成清单。每个场景、种子和控制器有独立收据，重试可复用同配置已完成 episode。

```bash
src/transfer_hugsim.sh launch --root runtime/transfer_native_smoke --gpus 1
src/transfer_hugsim.sh launch --root runtime/transfer_native_full_smoke --gpus 1

src/transfer_hugsim.sh prepare --root runtime/transfer_paired_smoke \
  --checkpoint /absolute/path/to/frozen_head.pt --smoke --max-steps 8
src/transfer_hugsim.sh launch --root runtime/transfer_paired_smoke --gpus 1

src/transfer_hugsim.sh prepare --root runtime/transfer_formal \
  --checkpoint /absolute/path/to/frozen_head.pt --noises 0
src/transfer_hugsim.sh launch --root runtime/transfer_formal --gpus 16
```

双臂、双控制器、S0 共 1,744 个 episode，按历史同一公开 IL 的时长估计 10.83 进程小时。五个噪声索引共 8,720 个 episode。按该历史耗时和理想 16 路并行，约为 0.68 或 3.39 节点小时。节点分配、启动、长尾与新头轨迹导致的回合时长变化需另用真实短批核对。[成本来源及算式](../records/transfer_cost_reference.json)

## AlpaSim 875 的可复用范围

已有公开 IL 的 AlpaSim 驱动实现。驱动从 `camera_front_wide_120fov` 读取当前图像，沿最近四个 0.5 秒间隔的位姿、同帧 rig dynamics 与导航产生 2 Hz 八个位姿。迁移新头时，可复用现有 gRPC 输入与输出，改由共同的冻结 VLM 提取 64 槽输入并调用新头。随后需要实景验收相机与姿态时间戳、模型原点和驾驶响应。使用固定 NuRec 26.01 eval875、AlpaSim 0.197.0、Evaluator 1.36.0、V5 录制导航、199 步和 2.2 秒预热。已有公开 IL 913×3 任务为 417.53 回合/16 卡节点小时。按该速率，875 双臂单种子约 4.19 节点小时，三个种子约 12.57 节点小时，均为历史速率外推。[AlpaSim 数据与环境](/mnt/workspace/Alpamayo/README.md) · [现有 IL 驱动](/mnt/workspace/Alpamayo/1121-first-baselines/recogdrive/recog_model.py) · [历史费用](/mnt/workspace/Alpamayo/1121-first-baselines/work/aggregation/final-913/compute-activity.json)
