# 初噪能控制多少驾驶行为？

2026 年 12 月 19 日 · ReCogDrive · NAVSIM V1 日志回放 · [下载交互报告](https://raw.githubusercontent.com/IDayday/VLA-AD/research/recogdrive-experiments/research/recogdrive-pareto/code/noisemap19/index.html) · [研究索引](../../EXPERIMENTS.md)

**C2 的确定性反演找回 4,087 个初采未命中的目标。恢复常规随机推理后，只有 3 个目标在 16 次中至少命中一次，普通初噪对照为 2 个。** 当前采样器下，直接将确定性反演点作为初噪监督的依据不足。改变采样器还会改变反向均值，不能将全部差异归因于噪声扰动。

## 两个问题，两组样本

随机组 2,048 帧，配对组 2,048 帧，两组重叠 904 帧。配对组在自建 NAVSIM 多可行解 strict 层与 DriveSTA targets32 各取两条目标，库内规划 ADE 至少相差 1 米。8,192 个目标中 7,446 个通过统一 V1 五项检查，6,956 个有唯一终点车道。两库的生成先验有交集。场景筛选、轨迹和行为命中定义、重采样区间与限制见 [报告](index.html)，下载到本地即可交互查看。

| 指标 | 公开 IL | C2 |
|---|---:|---:|
| 随机组常规 PDMS | 92.29 | 95.06 |
| 确定性采样的行为类别命中 @64 | 26.08% | 31.04% |
| 确定性采样的轨迹命中 @64 | 9.74% | 4.98% |
| 优化初噪后的轨迹命中 | 51.48% | 59.86% |
| 先前漏检、经反演找回的目标 | 3,156 | 4,087 |
| 上述目标在常规加噪下至少命中一次 | 1 | 3 |

成功反演点的扰动半径为 0.25 时，C2 随机方向保留率约 92%，终点梯度方向约 66%。常规推理中只换第 4 步噪声的回放 ADE 为 0.162 米，只换初噪为 0.019 米。此前研究中 C2 使用公开 IL 初始化，做过 15,000 步强化学习。

## 给定指令的适配器对照

冻结 C2，训练 1,536 帧，每组 3 个种子，各 3 轮、72 次更新。另在 39 个留出日志组的 485 帧上评估。每个目标指令包含 2 秒行程、4 秒行程和终点横向位置。主干、训练数据和评价口径相同，实际干预幅度不同。第 4 步和五步偏移是事后补充对照。

| 控制方式 | ADE（米） | 轨迹命中 | 五项通过 | PDMS |
|---|---:|---:|---:|---:|
| 无控制 | 3.087 | 1.04% | 98.84% | 94.92 |
| 初噪 | 3.000 | 1.07% | 98.80% | 94.93 |
| 第 4 步 | 2.769 | 1.55% | 98.65% | 95.04 |
| 五步 | 2.445 | 2.20% | 97.95% | 94.53 |
| 每步显式输入 | 1.043 | 10.16% | 78.22% | 78.26 |

第 4 步相对无控制的 PDMS 差值 +0.12 分，日志重采样 95% 区间 [−0.23, +0.45]。显式组更贴近目标，TTC 未满分比例升至 14.75%。模型可用的目标指令来自未来轨迹，本次结果仅限执行给定指令和离线回放。尚未做自主意图选择、新 GRPO、完整 SFT 或 NavTest 评测。

## 独立复核

在该目录用 Python 3.10 或以上运行 `python -B validate_public.py`。标准库可用匿名日志分组的合计值重算主要比率，校验对照表、文件清单与 2,048,784 条回放的汇总计数。只根据分组汇总无法逐条再做仿真。执行 `python build_report.py` 需要 Jinja2。

- [E1 采样](e1.json)、[E2 与 E3](inversion.json)、[门槛敏感性](threshold.json)、[原路径复算](checks.json) 保存完整汇总及不确定性。探索阶段因计算图录制和批量误差检查中止的两次启动未计入结果。正式反演对每个目标记录批量差异，0.5 米几何分类无变化。
- [E4 指令](ctrl1.json) 的 A 为初噪，B 为显式输入。[补充实验](ctrl2.json) 的 A 为第 4 步，B 为五步共享。[失败项](components.json) 依次是 NC、DAC、TTC、舒适性、DDC，允许重叠。E1–E3 中 A 和 B 分别对应公开 IL 和 C2。
- `*_sums.csv` 按源日志匿名分组。各列为和，分母为 n，行为指标为 known，扰动为 inv。native_control 和 native_baseline 是新增找回目标的命中次数总和，后缀 any 代表至少命中一次的目标数。每个数据表的组号仅用于表内配对。无原始场景标识、轨迹、运行日志或模型权重。

## 计算复现

完整计算需自备有权限使用的数据与权重。沿用[父研究环境](../../docs/reproduction.md)的代码、TRAIN_FEATURES、METRIC_ROOT、IL_CKPT 与 C2_CKPT。另需 DRIVE_STA_ROOT、OPENSCENE_DATA_ROOT、NUPLAN_MAPS_ROOT。原任务在每节点 16 张 PPU 上用 FP32，每卡两场景、两路预取及四个 CPU 评分进程。分支内保留本次新增的实验和分析实现。公开版将共享盘、预约容器与依赖安装改为环境输入，重复的启动脚本合并为 launch.sh。此版已做静态及统计核验，未在外部平台重新训练。

1. 在独立副本准备 code/meta 的 train103.json 与 test_s0.json、code/gridstart18/manifest.json、code/full19 的事件与 strict 片段、code/intentfull17/shards 的回放筛选分片。cohort.py 中列出字段及原始候选下标的读取方法。使用相同分片生成的清单可与 cohort.json 中的 SHA-256 核对。原始分片为研究环境依赖。
2. 在当前目录运行 `python cohort.py`。在各自空闲节点分别以 A、B 为第一个参数执行 `bash launch.sh A base1` 等命令。第二个参数按 base1、inv2、native1、ctrl1、ctrl2 依次传入。native1 读取同组 inv2。仅在单独的实验副本启动，保留原始发布目录。
3. 在每节点加载相同依赖，设置 `PYTHONPATH` 包含 code、code/b14、code/src。等计算完成，运行 `python verify_extra.py A base1 inv2 native1 ctrl1 ctrl2`，B 节点更换组名。verify_extra.py 支持所有阶段并回读 DriveSTA 的原始数组。
4. 两组均完成后，依次执行 analysis19.py、eval_ctrl.py ctrl2、audit19.py、threshold.py、grouped.py 和 build_report.py。结果分析通过脚本内的固定种子进行。公开统计仅使用匿名汇总，私有重跑生成的逐场景明细不能直接提交。files.sha256 对应本次发布快照。
