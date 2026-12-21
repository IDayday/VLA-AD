# 复现与数据边界

使用 [ee33304](https://github.com/IDayday/VLA-AD/commit/ee333046be76969b71c515e65ab50a95c36616c8) 的[任务代码](../noisemap25-decision-audit/SERVER_CODEX.md)，数据版本为 [11967f0](../noisemap24-intent-results/README.md)。P1、NAV8、OLD、NEW、Z、FEATURE_LOCAL 使用[上轮环境](../noisemap24-intent-results/REPRODUCE.md)。R24 指向包含 fresh 和九个 D 模型的私有输出根，OUT 是新建的独立目录。V 指向本报告目录。只需核对公开数字时，在 V 执行 `python -IB verify.py`。该命令不读取私有文件。

## 诊断和先导

下列示例可在完整缓存上运行。原始权重、候选及逐条回放均只读。生产环境使用 16 卡 PPU 节点和一台单卡 DSW，各进程只绑定一张设备，不使用 DDP。两种环境和每项训练的具体时长、峰值、权重哈希见 [runs.json](runs.json)。

```bash
set -euo pipefail
umask 077
export G P1 OLD NEW Z R24 OUT NAV8 FEATURE_LOCAL QROOT HIGH IL_CKPT BANK_ROOT METRIC_ROOT
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export P="$G/research/recogdrive-pareto"
export J="$P/noisemap25-decision-audit" V="$P/noisemap25-decision-results"
cd "$J"
mkdir -p "$OUT/observe"
cp "$V/code/observe.py" "$OUT/observe/sitecustomize.py"
bash run.sh check
bash run.sh union
CUDA_VISIBLE_DEVICES=0 bash run.sh components --batch 8
CUDA_VISIBLE_DEVICES=0 python -B "$V/code/ep_split.py"
bash "$V/code/series.sh" 19 direct:0 utility:2 both:6 blind:10
CUDA_VISIBLE_DEVICES=3 bash run.sh inner
```

- 现场仅对已部署的旧结果做校验。union 核对十个赢家档案、原始槽位和标签，components 复算冻结分数及所有分量掩码。ep_split 要求预测、分量、候选和标签的哈希与 components 严格相等后才按两个赢家的 NC、DAC、TTC 分组。诊断不参与调参。
- 实跑中先用 DSW 做旧池诊断和种子 19 的 direct，其余拟合与所有内验证在 DLC。两个节点均为 PPU-ZW810E，DSW 为 Python 3.10.13 与 PyTorch 2.4.0，DLC 为 Python 3.12.3 与 PyTorch 2.11.0，NumPy 均为 1.26.4。训练框架差异可能影响同种子的优化轨迹。每个锁定检查点的内验证结果都在同一 DLC 环境重新计算，容差为 0.0001 分。对照旧 flat 使用原权重和训练记录。
- 有完整缓存时可直接使用上述命令。若要重建 DSW 的分片缓存，先在完整节点执行 `python -B "$V/code/pack.py"` 和 `python -B "$V/code/stage.py"`。在 DSW 上将 FEATURE_LOCAL 设为新的空目录，运行 `python -B "$V/code/unpack.py"`，仅供 components 和 ep_split 使用。另设 `FEATURE_LOCAL="$OUT/fit-cache"` 运行 `bash "$V/code/series.sh" 19 direct:0`。DLC 仍指向完整缓存，只跑 19 的其余三臂。两个分片保留原始行偏移和 bfloat16 字节，未装入的行为空洞，不可供其他任务使用。`python -B "$V/code/check_cache.py"` 校验训练子集。输入来源另用 `TRAIN_FEATURES` 指向原始缓存，执行 `python -B "$V/code/evidence_inputs.py"`，只输出合约及脚本摘要、样本数与标签结构。
- 每个训练进程独立，四个读取进程。借用 24 的采样器、批量 64、宽度 128、2,048 步、AdamW 和原始学习率。保留原模型使用的八个代表与辅助监督。每 512 步按内验证 free S 选优，平手取早。增量选轨损失温度 0.05，权重 0.5。blind 屏蔽父预测作为输入，代表监督仍依赖父模型。

## 扩展与筛查

```bash
if [[ "$(python -IB "$V/code/screen.py" "$OUT/inner-pilot.json")" == continue ]]; then
  bash "$V/code/series.sh" 37 direct:0 utility:4 both:8 blind:12 &
  first=$!
  bash "$V/code/series.sh" 71 direct:2 utility:6 both:10 blind:14 &
  second=$!
  wait "$first"
  wait "$second"
  CUDA_VISIBLE_DEVICES=3 bash run.sh inner --full
fi
```

先导任一新模型 S 高于父模型，或任一新模型与父模型的两者取优上限比旧 flat 的相同上限高至少 0.5 分，就复验全部四臂。该条件只决定是否再训练。主比较固定为 both 减 Dense4096。进入后续开发评测需在三种子平均后相对父模型 ΔS 大于零，且 ΔF、ΔW、ΔWS 分别至少为 −1、−1、−0.5。不得按开发集结果修改上述条件。若通过，只对锁定权重按任务书运行后续流程。

## 归档

```bash
dest="$OUT/public"
mkdir -p "$dest"
cp -r "$V/code" "$V/verify.py" "$dest/"
python -B "$dest/code/export.py" "$OUT" "$dest" "$P/noisemap24-intent-results"
python -IB "$dest/code/tables.py"
python -IB "$dest/verify.py"
```

额外的输入合约和临时缓存审计输出分别保存在 inputs.json 与 cache-audit.json。权重、原始样本、逐帧轨迹、逐条标识和集群信息留在私有环境。公开核验检查算术、分组、筛查和存档一致性。复验每条样本及权重文件内容需要相应私有数据。
