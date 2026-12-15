# Edge 同架构后训练对照

A 使用 Alpamayo 2 Edge 发布权重。B 使用第四批第 2 组第 4 轮联合 SFT 检查点 `checkpoint-5268`。训练配置从 A 初始化，两份权重都以同一套官方 future-start 锚定的导航推理接口运行。两个策略共享同一份分词、图像和位姿张量。每场景用 `20261121` 初始化两个设备端生成器，前向采样器使用相同动作维度和步数。原生 10 Hz 结果保留至 5 秒，官方 PDMS 评分仍固定为 4 秒，额外 1 秒用于检验路径支持。

从 NAVTEST 12,146 个 token 按 `SHA-256(salt:token)` 预先选择 2,048 个，覆盖 44 个采集 session 和 136 个分段日志。已逐个对齐官方 v1.1 评分缓存的 token 和分段日志。既有实验用完整 TUNE 选中该检查点，并曾在整个 NAVTEST 报告 B 的成绩。本项目重新生成 A/B 和反事实轨迹，单独调用原评分器。该对照可复核另一种后训练设置下的现象，主分析使用独立的 Qwen IL/RL 权重。

- [冻结场景清单](../results/edge/test-2048-design.json) · [最小冒烟场景](../results/edge/tune-smoke-design.json)
- [模型发布修订及权重摘要](../../../Alpamayo/public/manifests/Alpamayo2-Edge.json) · [四组训练方案](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/PLAN.md) · [TUNE 选模回执](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/selection/records/global-best.json)
- [配对推理入口](../src/edge/predict_pair.py) · [官方评分入口](../src/edge/score_pair.py)

发布模型卡的仓库元数据标注 `openmdw-1.1`，条款段落仍标待确认。本任务使用工作区已有的研究权重。后训练权重、相机缓存及官方场景资产保留在各自的原始位置。

## 执行回执

DSW 单卡用 3 个 TUNE 场景复核，通过两个模型的输入张量对照，且 4 秒输出与同环境原始推理入口逐元素相同。原评分器在 3 个场景上通过 39 条轨迹的冒烟。历史训练环境的符号链接指向不同镜像的包版本，改用共享驾驶器环境和任务内的 `regex` 依赖入口。实测推理环境为 Python 3.12、Torch 2.8.0、CUDA ABI 12.9 和 Transformers 5.17.0。 [单卡推理](../results/edge/tune-smoke-r2/ACCEPTED.json) · [单卡评分](../results/edge/tune-score-smoke/acceptance.json)

北京时间 02:10:55，通过 16 PPU 的 2,048 场景配对推理验收。32 个推理进程共生成 4,096 条轨迹，用时 204.34 秒。32 个分片的轨迹哈希均通过复算核对。双向时钟交换都有 5 秒几何支持的场景为 1,398/2,048。 [正式推理](../results/edge/test-2048-paired/ACCEPTED.json)

## 官方重评分结果

2,048 个场景的 26,624 个 NAVSIM v1.1 单轨迹评分全部验收。A、B 的 PDMS 分别为 58.84、86.98。以 44 个采集 session 聚类，B−A 为 +28.14 分，95% 区间 [25.50, 30.79]。以 5 秒几何支持及末端切线方案计算，路径贡献为 +20.65 [17.52, 23.50]，时钟贡献为 +7.49 [5.68, 9.34]。三因素分解为路径 +20.50、总行程 +4.96、节奏 +2.68。将超出几何支持的单元分别按得分 0 至 1 取界，路径贡献为 [13.12, 28.99]，时钟贡献为 [−0.85, 15.02]。基准含同一导航直出提示，以上结果适用于本次 Edge 基础权重到联合 SFT 的对照。 [评分验收](../results/edge/test-2048-score/acceptance.json) · [分解与区间](../results/edge/test-2048-analysis/summary.json)

两向交换均有几何支持时，路径贡献比时钟贡献高 25.91 分，43 个 session 聚类 95% 区间 [22.02, 29.44]。将剩余场景的未观测反事实放入 [0,1] 极值，全量贡献之差的点估计识别区间为 [−1.89, 29.85]。 [支持区间与分层复核](../results/edge/test-2048-analysis/support-session.json)
