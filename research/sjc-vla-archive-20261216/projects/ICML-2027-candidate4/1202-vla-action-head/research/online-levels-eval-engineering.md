# Online levels 四臂开发评测与条件终评

共用原生 TUNE 观测清单已核对为 17,475 个 token、32 个源录制、137 块。每种子四个最终训练包分别走原 bind_run，并分别核对 rank 与 single 两对。同一初始头、初始适配器 A/零 B、公开 VLM、85,813 张 TRAIN 原图、一轮 2,682 步和最后 21 张已签。评测前从原训练菜单、专家轨迹、教师槽和 token 次序重算曝光 SHA。只允许注册的适配学习率与目标变化。 [合同](online-levels-scaling.md) · [观测清单](../runtime/lora_vlm_online_eval/inputs/TUNE/complete.json)

原图共享 GPU 入口每卡一个进程，顺次加载四个冻结模型。每 rank 用自己的首个真实场景校验四套独立前处理的张量 SHA，随后每场只取一次原始观测并运行一次原前处理。四个冻结模型分别执行完整 VLM 和动作头前向。每个实际输入照原 Online 记录像素、右填充 prompt、attention mask、RoPE 位置和因果状态的 SHA。原 per-arm 轨迹和结束文件接受标准 LoRA collector；四臂全量实际哈希相同后同步签比较回执。若单卡模型同驻不适用，逐臂加 --arm 使用原启动器；四个走完后用 match 合并。

## 最短 DLC DAG

下列命令都在任务目录执行。GPU 与 CPU 作业沿用项目节点准入前缀 python -B src/node.py run，BLAS/OMP 线程数均为 1。

~~~bash
python -B src/online_levels_eval.py launch --split TUNE --seed 1
python -B src/online_levels_scores.py score --split TUNE --seed 1 --protocol v2 --workers 32
python -B src/online_levels_scores.py gate --stage 1
~~~

每种子的 v1 可和 v2 独立计分，在出门时用 --include-v1 纳入同一报告。正式门限始终使用原生、含相邻帧 EC 的 v2 score。种子 1 的条件文件为 runtime/lora_vlm_online_eval/gate-s1/complete.json。若 go 为真，用这份文件按登记启动 s2、s3 的八个训练臂。对应训练均完成后，每个种子重复 launch 和 score，再单独执行 gate --stage 3。第二门按同一场景先配对再平均三个种子。两个门均要求联合 rank 比 head-rank 至少高 0.20 点、录制区间下沿严格大于零，且比 joint-single 严格好。四臂得分、两种 LoRA 效应、监督对照、交互以及原起点和第一冻结头的配对差均写 report.json。按 32 个录制重采样 5,000 次，每次重算逐场加权均值。

正式 NAVTEST 与 NavHard 只由第二个门授权。两份冻结保留相同四臂的原第 1 种子。

~~~bash
python -B src/online_levels_eval.py launch --split TEST --seed 1
python -B src/online_levels_eval.py launch --split NAVHARD --seed 1
python -B src/online_levels_scores.py score --split TEST --seed 1 --protocol v1 --workers 32
python -B src/online_levels_scores.py score --split TEST --seed 1 --protocol v2 --workers 32
python -B src/online_levels_scores.py score --split NAVHARD --seed 1 --protocol navhard --workers 32
~~~

缺门或门为否时，正式入口在读取 TEST/NavHard 观测、预测或分数前终止。正式 NavHard 走本项目已有的底层官方评分与无损 token 写入适配器。核完整 5,912 场、225 个两阶段组，其中 5,462 个 17 字符键必须保留。原每政策逐场文件、阶段权重和模拟状态以校验和绑定。

## 成本和预检

按先前完整 TUNE 两臂约 6,470 和 6,559 GPU 进程秒估算，四臂每种子在真正 16 卡上约 28–40 分钟。建议 32–48 CPU 和约 320 GiB 主存；旧单模型峰值保留显存 5.52 GiB，四模型同驻的实际峰值仍需在 DLC 核实。CPU 记分建议 32 核/48–64 GiB，v1 约 2–4 分钟，v2 约 5–9 分钟。统计门建议 4 CPU/8 GiB。正式两个 split 的 GPU 合计约 30–45 节点分钟，实际以冷加载和长尾为准。

历史对照只复用已完整发布的暖启动 reversal-s1/s2/s3 和第一冻结 primary-s2 的逐场官方 TUNE 结果。原入库预测由相同前视、冻结 1536 维特征完成。它们按相同官方 roster、原提交轨迹 SHA 和评分版本配对；实时图像 SHA 的相等性只对本实验四个实时前向臂成立。CPU 预检通过了真实旧 16 卡已发布头和适配包、旧暖启动和原冻结代表的 CPU 权重装载、实际历史评分文件的少量时钟字段、四臂新工程训练包的真实权重字段和曝光重算、合成 17,475 行评分与两门、无损 U17 和未授权分支拦截。新训练四臂与新共享 GPU 执行尚待其注册 DLC 作业。 [CPU 回执](../records/online-levels-eval-engineering.json) · [模型入口](../src/online_levels_eval.py) · [评分和门](../src/online_levels_scores.py)
