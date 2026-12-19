# 复核、运行记录与适用范围

## 已发布内容

在此目录运行 `python3 -IB verify.py`。标准库脚本核对清单、三个阶段登记摘要、分母与门槛、信用分解、方差、逐轮均值积分和优化器四格。图由 `python3 -IB src/figure.py` 生成。可控任务独立运行 `python3 -IB src/controlled.py`，需 NumPy。其他实验依赖受控环境，公开汇总无法重新生成轨迹、独立重抽私有日志或复原模型。

父提交为 `3104d365febd7815d0796f054791cfda4bf83023`。先运行[任务书](../noisemap19-exploration/SERVER_CODEX.md) E0.1 的两个旧核验、8 个单测及 audit。上轮 59 项摘要、896 个本地批、495 个更新汇总、独立交互核验均通过。audit 与既有 derived.json 最大绝对差 7.11×10⁻¹⁵。旧 checked 只读，IL/C2 两种标签对回通过。原规划器、训练实现与官方评价器均未改动。

登记分 E0.1 后、开发先导后和 E1 前三次保存，均为受控端本地记录，随结果一次发布，并无独立时间戳认证。[清单](manifest.json)给出三个版本的字节长度和摘要。第二版把剩余主请求数误写成 45,312，第三版按 (256+296+128+256)×48 修正为 44,928。复核第二版时还原此处数字。没有改动折或预算。独立扰动更严格重筛、前车限额、可控系统参数、符号检验和学习曲线到达 +0.002 均属补充分析。

## 受控端运行顺序

依赖[上一轮环境、相对目录及权重](../noisemap19-grpo-results/REPRODUCE.md)，包括 BANK_ROOT、PILOT82、LAST、NOISE_INPUT、ARCHIVE_ROOT、TRAIN_FEATURES、METRIC_ROOT、C2_CKPT、IL_CKPT、NUPLAN_MAPS_ROOT、OPENSCENE_DATA_ROOT 和原生 PYTHONPATH。GRPO19_ROOT 指向上轮运行根，需 checked 与 survey。RUN_ROOT 与 EXPLORATION_OUT 指同一全新私有绝对目录，在版本库外。BANK_ROOT 另需 meta/train103.json、历史同前车分片及同一轮的 C2 完整恢复包。第 20,982 步恢复包是滚动文件，应先校验摘要，不能用另一步的矩代替。均用本地受信任输入。

两个现有 16 卡节点。C2 诊断用原 FP32、关闭 TF32/编译、每卡两场景、16 槽、32 槽本地归约，沿用五步采样和损失。每个本地微批需逐项保留梯度并严格重放，采用同步测量。评分独立回放用 48 个进程。没有启动生产训练或测量生产吞吐，未改变生产 wait15 与 road4 的部署配置。若要跑主试，需另行登记，保留 16 卡 × 两场景 × 两次累积及生产评分调度。

```bash
set -euo pipefail
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
: "${RUN_ROOT:?}" "${GRPO19_ROOT:?}"
export EXPLORATION_OUT="$RUN_ROOT"
test -f "$GRPO19_ROOT/checked/C2000.npz"
mkdir "$RUN_ROOT"
for tool in relabel opportunity; do
  python -B "../noisemap19-exploration/$tool.py" "$GRPO19_ROOT/checked" > "$RUN_ROOT/$tool.csv"
done
python -B ../noisemap19-exploration/relabel.py "$GRPO19_ROOT/checked" --spread > "$RUN_ROOT/spread.csv"
bash src/launch.sh cache_audit
bash src/launch.sh protocol
bash src/launch.sh pools dev
bash src/launch.sh replayex dev
bash src/launch.sh compare dev
# 先导后按登记固定全部后续样本。两组可在两个节点各自串行。
bash src/launch.sh pools hold train
bash src/launch.sh replayex hold train
bash src/launch.sh pools rich hold_2
bash src/launch.sh replayex rich hold_2
bash src/launch.sh compare hold train rich hold_2
bash src/launch.sh budget
bash src/launch.sh threshold
bash src/launch.sh robust
bash src/launch.sh distill
bash src/launch.sh learning
bash src/launch.sh credit
bash src/launch.sh readcredit
bash src/launch.sh focus
bash src/launch.sh variance
bash src/launch.sh coins
bash src/launch.sh diagnose
bash src/launch.sh traffic
python -IB src/controlled.py > "$RUN_ROOT/release/controlled.csv"
```

最终代码一次 distill 已含标签复核。实跑第一遍仅给出评分、路径和进展，补充同一达标时机保留率后，第二节点由同样种子重做，前九列误差在 10⁻⁶ 内，两个运行均计成本。可在第一次后复制私有 heads_eval.npz 为 base_eval.npz，再运行 distill、learning 复核。训练损失为八点残差按 1.5 米、0.25 米、0.025 弧度缩放后的 MSE。输入取车况 8 维、历史 12 维、冻结特征分块均值 24 维和首条部署计划 24 维。仅用训练可比样本定标准化。64、64 两层 SiLU，零输出层，AdamW 学习率 0.003。每轮九次更新，每臂每流 144 次，无早停。小集每轮一次。置换仅按部署末航向角分箱近似道路形状，并未匹配精确地图拓扑。没有供单轨使用的 oracle 安全回退。

## 成本与统计口径

[运行清单](runtime.csv)含 12 次成功任务，两个节点的任务时长相加 555.374 秒。它包含启动、数据载入和重验，任务有并发，不能视作单节点端到端时长或纯卡时。两个节点结束后均复核恢复原运行状态。恢复指令在读回时遇共享文件句柄过期，随后以两轮新鲜状态复核，未重复启动。

| 阶段 | 计数或成本边界 |
|---|---|
| E0.1 | 旧缓存复算，无新增轨迹 |
| E0.2 | 96+256+296+128+256 帧次，49,536 条主生成，另 74,496 条对照前向，五步共 620,160 次单轨去噪步 |
| 评分 | 128,128 条候选回放，74,496 次 ±0.15 米重验，88,464 次集合核对，另 26,624 次增强扰动检查 |
| E1 | 3 流 × 4 臂 × 7 个记录点及正控 2 点，每点 648 帧，两遍合计 111,456 条评估。教师共用 E0，不重复生成 |
| E2 | 固定候选 1,216 个本地前向，逐项反传。恢复状态诊断 16 个进程共 64 个批次反传，八个起点分两份验证，含无更新共 18,432 条验证 |
| V | 32 个独立来源各 4 份 BC，128 次本地完整损失。额外 96 份为复算全批以检查不变量 |
| 受控模拟 | 6 组 × 256 配置 × 48 请求，独立于真实模型成本 |

各折 `*_cost.csv` 的 NFE 以每条轨迹每步一次计。C 原始与重定时共用前向，但都计回放。主折额外 96 条为 D 16、其余三个采样设置 48、部署等价性复核 16、独立部署键 16。复抽只有 48 次前向，另存 C 原始 16 条用于成本敏感性。all_forward_s 是显式计时段相加，不含等价性复核、上下文构造和加载，未覆盖部分计入运行清单。replay_worker_s 等是各进程工时之和。最长原生与紧凑部署解码偏差 8.59×10⁻⁶ 以内。

`*_metrics.csv` 中 log 为每来源内先平均再等权，frames 用该来源在完整 NavTrain 中的帧数加权。sum 为原始未加权和，n 为实际可比较帧。部分条件估计先丢弃无解帧再做日志均值，不能用 sum/n 代替。新键与原键来自同一帧。原始时机在 `*_metrics.csv`，同时达标在 `threshold.csv`。F 与 NC 面积分别按二值通过率及原始 NC 分数计算。gated 只用于单轨任务成功性汇总，未通过同路门的单轨贡献为零，不用于非空池效用差。配对学习曲线用任务书比较器，区间不校正多重比较。方差规划以种子和日志交叉残差估计，负分量截零，重抽检出率为居中平移近似，不能外推完整训练。

发布物只含汇总、代码、登记、图和复核信息。未发布逐帧记录、场景或交通参与者标识、轨迹、梯度、模型、日志、运行路径、连接信息或数据。
