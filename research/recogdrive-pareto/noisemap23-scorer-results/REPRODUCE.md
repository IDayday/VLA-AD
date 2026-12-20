# 评分器复现实验

基准版本 [325dc02](https://github.com/IDayday/VLA-AD/commit/325dc028e195d368580fddecda8e3184b7382cee)。输入与环境见[任务单](../noisemap23-scorer/SERVER_CODEX.md)和[原归档](../noisemap21-direct-results/REPRODUCE.md)。G、P1、NEW、Z、NAV8、HIGH、FEATURE_LOCAL、QROOT、BANK_ROOT、METRIC_ROOT、IL_CKPT 均沿用原版。OUT 是独立私有输出根，V 指向本次结果目录。旧模型与旧数据只读，复原池只用于事后评分。下列命令按依赖排序，可并行运行独立组。

## 数据与旧结果

```bash
set -euo pipefail
umask 077
cd "$G/research/recogdrive-pareto/noisemap23-scorer"
mkdir -p "$OUT/observe"
cp "$V/code/observe.py" "$OUT/observe/sitecustomize.py"
cp "$V/code/evaluate.sh" "$OUT/eval.sh"
bash run.sh check
bash run.sh expand plan --limit 26222 > "$OUT/plan.json"
bash run.sh bank --count 16 --epochs 10 --seed 19
for mode in slow fail; do
  python -B quality.py "$P1" "$NAV8" "$HIGH" "$OUT/$mode" --stratum "$mode" --seed 19
done
(
  cd ../noisemap22-scene-value
  export OUT="$OUT/recovery"
  bash run.sh check
  bash run.sh previous
  # Parallelize the following loop over the 16 local devices
  for rank in {0..15}; do
    CUDA_VISIBLE_DEVICES="$rank" bash run.sh recover --rank "$rank" --world 16
  done
  bash run.sh rescore --workers 24
  bash run.sh report
)
```

旧结果核验已在 fec429e 运行，复用其 previous.json，325dc02 未更改此文件对应的代码。旧池复原要分别检查每个请求的获胜索引、类别、坐标和九项输出。旧轮次共享数的计数错误在 [previous.json](recovery/previous.json) 中更正，原评分与配对统计不变。分片原始内容始终留在私有环境。

## 冒烟与资源

单卡冒烟跑 2 步，四卡冒烟先用 narrow 预训练两步，再用 D0 训练两步，按原任务单对内验证、保存和多进程退出进行验证。均通过。新四卡任务与原有八卡训练一起运行时，多个进程在梯度同步附近长时间没有前进。停止四组未完成首次验证的任务，原 SFT 恢复推进。单独的四卡 repeat 试跑仅完成预训练 1,024 步，停止后保留断点，不计入表格。未将该断点接入正式训练。

首轮正式臂从头统一使用每组单卡、全局批量 64、验证批量 16、两个取数进程、种子 19。四组主对照运行在同一节点。每组独立选点，内验证每 512 步一次。K=1 按八类硬选择 S 选 one.pt，K=16 按主读出硬选择 S 选 pool.pt，同分取早。外部日志不参与选点。初始学习率参数 0.0002，预热 10%，余弦退火，权重衰减 0.01，裁剪 1，宽度 256，四层。主训练 2,048 步，每类抽两把键，共 16 条，V 学全部三键均值。预训练不更新 V 专用部分，切换阶段重置优化器和学习率日程。

```bash
bash "$V/code/train.sh" FullParts 0 --memory full --recipe parts
bash "$V/code/train.sh" FullChain 2 --memory full --recipe chain
bash "$V/code/train.sh" FullScalar 4 --memory full --recipe scalar
bash "$V/code/train.sh" MeanParts 6 --memory mean --recipe parts
bash "$V/code/train.sh" Pre_narrow 8 --source narrow --pre-steps 1024 --recipe parts
bash "$V/code/train.sh" Pre_wide 10 --source wide --pre-steps 1024 --recipe parts
bash "$V/code/train.sh" Repeat 12 --source repeat --pre-steps 1024 --recipe parts
```

Repeat 与任务单的 Pre_repeat 同义。首次 DDP 试跑已单独隔离。observe.py 只在训练进程退出时记录软件版本、设备、分配峰值和墙钟时长。混合负载下各臂耗时仅供排程参考。

## 扩量

先按 [EXPAND.md](../noisemap23-scorer/EXPAND.md) 对 8 帧执行 plan、generate、score、verify。核验通过后，按同一前缀增至 26,222 帧。使用 12 个生成分片，逐进程显式分配卡。两台机器分别以 28 个 CPU 进程回放互斥分片。stream.py 在原 score 的输入迭代器中等待每块 raw 文件原子落盘，按可用顺序传给原评分逻辑。也可直接使用下面的先生成后评分命令。只在全部块核验成功后训练 Dense。

```bash
for rank in {0..11}; do
  CUDA_VISIBLE_DEVICES="$((rank+4))" bash run.sh expand generate --limit 26222 --world 12 --rank "$rank"
done
for rank in 0 1; do
  bash run.sh expand score --limit 26222 --world 2 --rank "$rank" --workers 28
done
bash run.sh expand verify --limit 26222 > "$OUT/extra-verify-26222.json"
bash "$V/code/train.sh" Dense 14 --extra 26222 --extra-dir "$OUT/extra" --recipe parts
```

## 评测

按[任务单](../noisemap23-scorer/SERVER_CODEX.md)的 cache、pool、generate、score、compare 顺序与对照关系执行。现场每臂每档分 16 片。所有新臂均从原观测开始，用独立生成调用交付最终轨迹。K=1 读 V，K=16 用 Q 的主读出，α 为 0。每臂每档只对最终 512 条轨迹执行模拟器回放。计时含评分器和逐槽解码，未含视觉编码、读取缓存和事后模拟器回放。对照间共享噪声，无真值筛选。预先固定 FullParts 为扩量基准，FullChain 为条件监督主对照。

```bash
# Example after fitting. The helpers can launch generation and scoring independently.
bash "$OUT/eval.sh" cache FullChain FullParts FullScalar
bash "$OUT/eval.sh" pool FullChain FullParts FullScalar MeanParts
for tag in FullParts FullChain; do
  bash "$OUT/eval.sh" generate "$tag"
  bash "$OUT/eval.sh" score "$tag"
done
bash "$OUT/eval.sh" compare FullParts
bash "$OUT/eval.sh" compare FullChain FullParts
```

queue.sh 与 tables.sh 是并行排程辅助脚本，依赖外层作业为每个任务写同名 .status 退出码文件。直接用上述独立命令无需状态文件。原始特征、逐帧结果、标识、模型及任务日志均留服务器。

## 确认性补充与核验范围

主对照除任务单指定的 FullParts、FullChain，另将 MeanParts 和 FullScalar 也按同一协议独立生成、回放，从而能在两个预算检验信息和目标的差异。三组预训练仍未比 FullParts 稳定提升，不启动 Mixed。分布内扩量后第 1,536 到 2,048 步内验证单次 S 从 89.60 增至 89.81，多选一由 90.38 到 90.37。单轨仍在上升，因此两臂均追加从头 4,096 步实验。首个种子下单次生成差 +0.77，进一步以 37、71 各做一次 FullParts 与 Dense 的配对重复。只改评分器种子，规划器不变。

```bash
# From the same scorer directory, use a single device per fit.
export NPROC=1
export PYTHONPATH="$OUT/observe:${PYTHONPATH:-}"
for seed in 37 71; do
  bash run.sh fit "FullParts$seed" --recipe parts --seed "$seed" --workers 4
  bash run.sh fit "Dense$seed" --recipe parts --seed "$seed" --workers 4 --extra 26222 --extra-dir "$OUT/extra"
done
bash run.sh fit FullParts4096 --recipe parts --workers 6 --steps 4096
bash run.sh fit Dense4096 --recipe parts --workers 6 --steps 4096 --extra 26222 --extra-dir "$OUT/extra"
```

同一对照内使用相同的读取进程数。预取进程数按节点共享内存配置，数据批序由种子、轮次和样本显式确定。每组仍独立执行两档真实调用。候选复原报告中 Dense37 与 Dense71 的 pool.json 分别包含同种子 FullParts，便于对等比较。复原池只生成一次。表中的种子均值先将每帧同一键的两臂差值按三个固定种子平均，然后按日志配对重抽，未将种子或两把键计作额外日志。

```bash
python "$V/code/export.py" "$OUT" "$V" MeanParts FullParts FullScalar FullChain Repeat Pre_narrow Pre_wide Dense FullParts37 Dense37 FullParts71 Dense71 FullParts4096 Dense4096
python "$V/code/seeds.py" "$OUT" "$P1" "$V/seeds.json" "$G" "$Z"
python "$V/code/tables.py"
python -IB "$V/verify.py"
```

公开复算只检查统计关系、保护门槛、选点和剂量，不重建私有环境。每个 run.json 的 sha 是冻结生成器标识，输出权重的实际文件 SHA-256 另见 [runs.json](runs.json)。代码使用原表和部署检查点各自的完整性断言，不混用两者摘要。CPU 检查在 Python 3.10 下运行，设备任务的实际软件版本和峰值统计逐组归档。
