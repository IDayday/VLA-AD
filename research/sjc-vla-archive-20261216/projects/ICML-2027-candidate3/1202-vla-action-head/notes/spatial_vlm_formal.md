# 空间动作头的冻结和正式评测

同一冻结 ReCogDrive-VLM-2B 提供当前前视图的 16×32×1024 视觉网格、67×1536 语言末层特征。模型同时输入 24 维可见自车状态以及当前相机标定。四个动作头共享训练词表、容量、动作损失和条件。视觉读取依次使用跟踪执行投影、原命令投影、全局注意力和镜像错配。跟踪执行采用此前原生控制器表的插值位姿，共八个半秒时刻，每时刻三个点。所有模型提交公共词表中的一条未修改的 0.1 秒原命令，共 40 个位姿。

由已验收的全量 TRAIN 训练收据固定四个头、三个种子和同一个开发 epoch。自动写入 12 份单种子规格、4 份三种子集成规格、检查点校验值、权重/词表身份、观察清单、动作接口、评分版本和固定 batch。集成在三个成员的平均粗优先级上选择同一组 K64，成员为这一组动作提供效用和先验，平均后只提交一个动作。公平比较分别在相同单种子和相同三成员集成的预算下进行。冻结仅依赖固定 1,577 开发场景的训练和评分验收，不用确认或目标成绩修改规格。

| 评测 | 覆盖 | 原生协议 | 当前读出范围 |
| :--- | :---: | :--- | :--- |
| TUNE 确认 | 15,859 条，26 个来源 | v1.1 PDMS、v2.2 单阶段 ePDMS，含跨帧项 | 常规对照此前已查看这一面板。本次按冻结空间权重评分 |
| NAVTEST | 12,146 条 | v1.1 PDMS、v2.2 单阶段 ePDMS，含跨帧项 | 目标分封存，读取状态和覆盖 |
| NAVHARD | 5,912 条，225 组 | v2.2 官方两阶段和反应式 IDM | 目标分独立封存，读取状态和覆盖 |

三套 GPU 推理只读已封存的观察网格、相机标定、语言前缀和可见状态。先校验 token 和 rank 覆盖，然后为每个政策组输出原命令。冻结规范要求空间 TUNE 确认结束后才启动两个目标评分器。两版 NAVTEST 写至独立的 `spatial_vlm-test-sealed-v1`，NAVHARD 写至 `spatial_vlm-navhard-sealed-v1`。当前只检查 `COVERAGE.json` 的输入数、政策数、版本、协议以及评测进程状态。

DSW 使用 TRAIN-20k 的已存快照和开发预测做复现。三个已有视觉控制各三个种子，各在同一 12 个样本上逐位核对选轨编号和 40 步轨迹。三个集成分别在 4 个样本核对共享 64 个不同候选和落选边界。原命令与执行模式的相机几何另以同权重、同前缀和同样本验收。[冻结入口](../src/spatial_vlm_formal.py) · [DSW 复现门](../evidence/spatial_vlm/spatial_vlm-formal-inference-dsw.json) · [标定几何证据](../evidence/spatial_vlm/spatial_vlm-command-vs-executed.json) · [原生评分入口](../src/spatial_vlm_formal_score.py)

## 执行依赖

全部任务绑定 `dlcapsaa397jh5ti-master-0`，优先级 11。冻结等待全量头和原生开发评分验收。每个正式推理任务依赖同一份冻结规格和其观测收据。目标评分还依赖 TUNE 确认的覆盖验收。

- [冻结任务](../evidence/spatial_vlm-freeze-formal-v1-submission.json) · [观察封存任务](../evidence/spatial_vlm-target-observations-v1-submission.json)
- [TUNE 确认推理](../evidence/spatial_vlm-infer-confirmation-v1-submission.json) · [原生评分](../evidence/spatial_vlm-score-confirmation-v1-submission.json)
- [NAVTEST 推理](../evidence/spatial_vlm-infer-test-v1-submission.json) · [封存评分](../evidence/spatial_vlm-score-test-v1-submission.json)
- [NAVHARD 推理](../evidence/spatial_vlm-infer-navhard-v1-submission.json) · [封存评分](../evidence/spatial_vlm-score-navhard-v1-submission.json)

13:53 UTC 全部观察封存通过。TUNE 17,475 个、NAVTEST 12,146 个、NAVHARD 5,912 个，新增数据 35.61 GB。三个回执均显示没有监督字段。16 卡总墙钟 567.45 秒。[全 TUNE 观察](../cache/spatial_vlm-full-v1/TUNE/PASS.json) · [NAVTEST 观察](../cache/spatial_vlm-full-v1/TEST/PASS.json) · [NAVHARD 观察](../cache/spatial_vlm-full-v1/NAVHARD/PASS.json)

13:57 UTC，正式规格冻结完成。16 个策略的规格与 DSW 独立生成的文件逐位一致，SHA-256 为 `b134ec896ef4e2a1eb67786533e0e82f4cc344ec86f7b35f22dfea6627937c8b`。四臂均使用第 16 轮的三个检查点。评分访问协议随同规格冻结。[正式规格](../configs/spatial_vlm-formal-v1/policy-specs.json) · [冻结验收](../configs/spatial_vlm-formal-v1/PASS.json)

## TUNE 确认结果

15,859 个场景和 26 个录制来源完成 16 个冻结策略的 v1.1/v2.2 原生评分。两版耗时 464.56 秒。此前常规对照已查看这个面板。表中单种子均值等权综合三次训练，集成共享一组 K64。

| 对照 | 单种子均值 PDMS | 单种子均值 ePDMS | 集成 PDMS | 集成 ePDMS |
| :--- | :---: | :---: | :---: | :---: |
| 跟踪执行投影 | 92.185 | 91.617 | 92.728 | 92.153 |
| 原命令投影 | 92.386 | 91.699 | 92.924 | 92.133 |
| 全局注意力 | 92.135 | 91.385 | 92.756 | 91.867 |
| 镜像错配 | 92.045 | 91.492 | 92.567 | 92.062 |

执行投影相对原命令的 PDMS 差为 −0.201 分（单种子均值）与 −0.195 分（集成），按录制来源配对的 95% 区间分别为 [−0.351, −0.021] 与 [−0.380, −0.009]。对应 ePDMS 差为 −0.082 与 +0.021 分，区间都跨 0。执行投影相对全局注意力的 ePDMS 仍提升 +0.232 与 +0.287 分，区间 [+0.010, +0.443] 与 [+0.111, +0.480]。使用执行几何的收益随比较对象和评测面板改变。[覆盖验收](../evidence/native/spatial_vlm-confirmation-v1/COVERAGE.json) · [逐种子及配对统计](../evidence/spatial_vlm/spatial_vlm-confirmation-paired-v1.json)

## 目标覆盖验收

NAVTEST v1.1 和 v2.2 各覆盖 12,146 个场景、16 个策略，原生墙钟 379.14 秒。NAVHARD v2.2 覆盖 5,912 个场景、225 个官方组、16 个策略，原生墙钟 992.10 秒。两套评分分别完成封存，本阶段只核对覆盖和状态。[NAVTEST 覆盖](../evidence/native/spatial_vlm-test-sealed-v1/COVERAGE.json) · [NAVHARD 覆盖](../evidence/native/spatial_vlm-navhard-sealed-v1/COVERAGE.json)
