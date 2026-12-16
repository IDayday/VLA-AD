# 复核说明

## 只读复算

在归档目录执行 `python -B verify.py` 和 `python -B tools/test_rules.py`。此次使用 Python 3.10 和 NumPy 1.21.5。保持断言开启。无需网络、原始驾驶数据、显卡和权重。

- [verify.py](verify.py) 按匿名样本序号配对，检查各组覆盖、分组一致性、数值范围、NAVTEST 双帧有效数、HUGSIM 逐回合 HD 乘积。它重算成绩、NAVTEST 31 个分差及其置信区间，并与归档摘要比较。只对已归档字段进行计算，无法据此重新运行仿真器或检查全部预测是否符合因果约束。
- [tools/test_rules.py](tools/test_rules.py) 直接调用三个归档数值模块，测试单路线退化等价性、走廊置换不变性、停车和重复位置的终点保持。合成输入只用于单元测试。
- [tools/extract.py](tools/extract.py) 从原始实验目录重新提取精简数据。只有具备原目录和全部已完成输出时才需要运行。它会写入 results 目录。仅当有意重建摘要时使用 `python -B verify.py --write`。

## 逐场景文件

每份 gzip 压缩 CSV 以 arm、case、group 开头。case 和 group 是各评测内部的连续索引，不能跨基准关联。不包含场景名称、地图、相机画面、坐标、车辆 ID 或原始 token。

| 文件 | 每组覆盖 | 配对单位 | 数值 |
|---|---:|---|---|
| [NAVTEST](results/navtest.csv.gz) | 12,146 × 18 组 | 136 条日志 | score 与分项为 0 至 1，主表乘 100。EC 有 10,040 个有效对，缺失保持空值 |
| [HUGSIM](results/hugsim.csv.gz) | 436 × 5 组 | 81 个重建场景 | HD 为逐回合 RC 乘 PDMS，再取均值。model_s 是回合记录的模型累计用时 |
| [NavSafe](results/navsafe.csv.gz) | 280 × 2 组 | 105 条来源日志 | Driving Score 按官方分值取均值，success 按 280 计分母 |

每次以组为单位有放回抽样与原组数相同的组，取被抽中组全部样本的加权均值，保留策略间配对。NumPy default_rng 的种子为 42，共 10,000 次，报告 2.5% 和 97.5% 分位数。HUGSIM 本表统一采用整数索引抽样，原实验部分脚本使用多项分布生成组权重，有限次抽样的区间端点可略有差异。区间反映日志或物理场景不确定性，未覆盖训练种子差异。

## 实现与实验环境

[implementation](implementation/) 是研究脚本选集，保留原实验相对目录和编号。结果目录下的 v35 到 v38 配对 JSON 保留原统计输出。training 下的 JSON 从训练回执抽取配置、样本抽取次数及训练计时，移除了运行进程号和绝对路径。计时不含所有离线标注、缓存和评测，不能当作端到端算力成本。

| 模块 | 对应源文件 | 所需中间产物 |
|---|---|---|
| 表征和动作库 | scripts/navtrain_encode.py、intent_model.py、research_v3/labels.py | SGDrive 冻结表示、NAVTRAIN 原生仿真分项及 25 候选 |
| 奖励生成、跨动作库打分 | scripts/refiner_fit.py、union_fit.py、deploy_refiner.py | 原有 64 候选与 25 候选，V2、V7 的冻结头 |
| Edge 前视 | research_v21/pack.py、scripts/front_encoder.py、edge_fusion.py | 四帧多模态前缀，前视分支用 28 个池化 token |
| 动作条件预测与兼容性 | scripts/forecast_fit.py、partition_fit.py、compat_fit.py | World4Scorer 模块、V26 的相邻训练对及自车状态 |
| 路线与时序 | scripts/rate_fit.py、corridor_fit.py、research_v28/corridor.py、memory.py | V2 冻结场景、V3 标签、V33 训练轨迹与参考动作的自车仿真 |
| 闭环 | hugsim 下的 student.py 和 navsafe 下的服务适配器 | 模型运行环境、控制器、场景资产和相机渲染服务 |

V37 使用 8 卡 DDP，每卡 32，单种子 42，峰值学习率 0.0003，AdamW，OneCycle，梯度范数裁剪 1。全量 NAVTRAIN 合并原训练与验证部分，每轮 404 批，共 9,696 步。每组 2,482,176 次抽取，包含分片补齐的 3,264 次额外抽取。四个分支共享输入顺序和初始化，各自独立更新。训练读入 103,288 个唯一场景。测试标签仅用于计算与解释结果，外部公开权重的训练曝光未独立审查。

### 外部资产

- [SGDrive](https://github.com/LogosIntelligenceLab/SGDrive/tree/d25cdce3f12e2dc8828d5db6a6add2f5dcad87f8) 的发布源码及 stage1、stage3_rl.ckpt，记录的模型版本为 `c6379bea8aaf635883b33fcc99499b59d42aad1e`。
- [World4Scorer](https://github.com/World4Scorer/World4Scorer/tree/1014600b0c007fc05908f3d6799d6a0642d6fd7c) 的代码和 w4s_navsim_ep23.ckpt、DINOv2，NAVSIM v2.2 代码为 `359c7f72304bfa8273e754224a213d3751bd2340`，非反应式交通，开启 human penalty filter。
- Alpamayo 2 Edge 的模型、处理器与前缀提取适配器。NavSafe-∞ 官方 v0.2.0 记录为 `64f2a772c9b73bb3be3c7220b5bfadb3f8f3af9b`，另需 HUGSIM、NuPlan、NAVSIM v1 的相应评测资产。

完整训练和重新渲染另需原工程的 tools.qwen_drive_64、pose_transfer_review、外部评分后端、候选缓存、标签、环境和模型文件。仓库不分发这些资产，也不含集群作业控制器。归档中 SGROOT 指向实验根目录，保留了 qwen_drive_64_wta_20261128 的相对缓存布局。主机身份检查、后端及路径在归档副本里改用环境变量，如 EVAL_HOST、EVAL_CGROUP_ID、EVAL_NAMESPACE_FILE、EVAL_NAMESPACE、V1_BACKEND、V1_DEVKIT、V1_PYTHON、NAVTEST_CAMERAS、DINOV2_WEIGHTS、RECOVERY_ROOT 和 ROLLOUT_PID。没有在干净环境重训或复跑闭环。可独立运行的范围是上述分数复算和规则测试。
