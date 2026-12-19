# 复核、环境与资源

## 公开复核

在此目录运行 `python3 -IB verify.py`。仅用标准库检查哈希、回放误差、真实训练统计、判定门槛和分支计数。无法从匿名汇总恢复轨迹或重新训练。仓库根目录的先决步骤见[任务书](../noisemap19-grpo/SERVER_CODEX.md)。车道汇总、上轮 53 个文件哈希、188 个配对区间和 7 个单测已通过。复算 derived.json 最大绝对误差 3.33×10⁻¹⁶，合成例一致。追加的交互包汇总及 4 个时序单测通过。

## 受控端复现

本轮用两个既有 16 卡节点。训练驱动使用 Python 3.12.3、PyTorch 2.11.0、NumPy 1.26.4，FP32，关闭 TF32、AMP 和编译。V2.2 使用 [behavior19 环境](../behavior19/REPRODUCE.md) 及 [interact19 分片](../interact19/REPRODUCE.md)。需具备原始 NAVSIM、DriveSTA、V1 指标缓存、地图、冻结表征、IL 与 C2 演员、原生规划器和 AI 偏好打分器。[运行时函数、模块和权重摘要](manifest.json)可用来确认版本。目录中只提供增量代码。环境变量均为路径，使用新的绝对运行目录，勿覆盖先前分片。

| 变量 | 输入 |
|---|---|
| RUN_ROOT | 新建私有输出，汇总在其 exports 子目录 |
| BANK_ROOT | 受控工程根，含 outputs/ai01 奖励、behavior19 和 interact19 原始分片 |
| PILOT82、LAST | 前两轮 ICML 与 intent 的私有输出。分别提供 samples.json 和 acohort、roads、solved、a_base、fresh16、context 等 |
| ARCHIVE_ROOT、NOISE_INPUT | 早期归档和冻结推理输入，参见[上一轮复现](../noisemap19-intent-results/REPRODUCE.md) |
| TRAIN_FEATURES、METRIC_ROOT、IL_CKPT、C2_CKPT | NavTrain 表征、V1 缓存父目录、IL 参考与第 15,000 步演员 |
| NUPLAN_MAPS_ROOT、OPENSCENE_DATA_ROOT、PYTHONPATH | 地图、数据、原生 NAVSIM 与既有依赖。启动器追加相邻研究代码 |

下列命令在本目录按依赖顺序运行。训练驱动采用独立本地微批，沿用历史组宽和评分语义。为记录逐步张量在本地同步评分，未用异步评分来跨越微批，也未启动完整训练的等待与预取调度。测到的成本仅适用于该诊断。

```bash
set -euo pipefail
bash src/launch.sh check19
bash src/launch.sh recheck
bash src/launch.sh complete19
bash src/launch.sh finite
bash src/launch.sh survey
bash src/launch.sh event_check
bash src/launch.sh measure
bash src/launch.sh coupling19
bash src/launch.sh robust19
bash src/launch.sh sanity19
bash src/launch.sh traces19
bash src/launch.sh readevents
bash src/launch.sh single
bash src/launch.sh steps19
bash src/launch.sh ranges19
bash src/launch.sh readrange
bash src/launch.sh release19
```

check19 首次采样只记录原 PyTorch 随机数，回放显式注入。初次审计未指定起始种子，已将失败链在受控端单独保存于 try 目录。发布版给新运行固定了首次审计种子 190744，缺少原始输入时仅检查新链。大批量与一步结果依据[显式键](fingerprint.json)复现。运行中如锁定的变换改变，single 会停止，以避免对新数据套用这一轮的选择。runtime.csv 来自本轮调度回执，其他环境需另记实际耗时。

车道和交互重验在 V2.2 环境执行，设置相同的 RUN_ROOT、BANK_ROOT、PILOT82、LAST、NOISE_INPUT。保留上游包的相对位置。CPU 侧使用单线程数值库。

```bash
export K="$(cd ../noisemap19-followup && pwd)"
export PYTHONPATH="$PWD/src:$PWD/../noisemap19-intent-results/src:$PWD/../noisemap19-results/src:${PYTHONPATH:-}"
bash "$BANK_ROOT/behavior19/run.sh" "$PWD/src/lanereplay.py"
bash "$BANK_ROOT/behavior19/run.sh" "$PWD/src/lanes19.py"
bash "$BANK_ROOT/interact19/run.sh" "$PWD/src/traffic_probe.py"
```

## 资源账与失败尝试

[逐阶段耗时](runtime.csv) · [S2 成本](costs.csv) · [边际量](marginals.csv)。19 次远程调用含 8 次非零退出，累计 744.061 秒，任务有并行。按卡进程与各次调用时长折算约 2.24 卡时，含启动与失败尝试，按进程估计无法反映硬件利用率。两台机器的原负载已恢复。车道共享重放约 501 秒、交互时序约 35 秒，另计 CPU。无原始分片、路段标识、模型、梯度向量、日志或凭据上传。

| 测量 | 有效预算与重复 |
|---|---|
| S0 | 确定与随机各五次本地前向含换槽。分解批每次 9 个梯度调用，其余各 1。初次随机分解额外 4 批，保留两次复查分解，另有 6 次全参数反传。差分 32×8 个无梯度本地损失 |
| S1 | IL、C2 各 24,576 条。1,024 个训练本地批含独立新组，16,384 条部署采样。49,152 条另做独立 V1 重评 |
| S2 | 32×4×7=896 个本地损失与 896 次反向。每批 32 条演员、两条 IL 参考、两条 BC，另评两条 GT。每批评分 36 条、去噪器按轨迹步计 670 次，其中演员 160、参考与 BC 共 20、密度与 KL 共 490。共评分 32,256 条、600,320 次轨迹步。每进程分配显存峰值约 72.94 GB |
| S3 | 八个独立起始批，11 臂含零更新，每臂 64 帧×16 抽，共 90,112 条执行、450,560 次轨迹步。倾斜臂每次平均两份独立梯度，在两个评估半区重复构造，共 160 次额外本地反向。不同起点和臂共用评估随机数 |
| A0 与 A1 | 80 帧×3 种子×10 臂×4 曲线×9 点共 86,400 条。反馈和重抽合计 92,160 条，含两类任务共用的搜索池及重复计算的直接控制和原生回退 |

失败尝试包括遗漏 IL 参考抽样、分步梯度残差、共享注意力上下文的批维、投影符号轴、浮点参数类型和局部变量遮蔽。修复后重新执行并核查全部预期分片。未完成尝试仅计调用时间。分步残差的处理见[训练分析](TRAINING.md)。没有 S4 训练产物。
