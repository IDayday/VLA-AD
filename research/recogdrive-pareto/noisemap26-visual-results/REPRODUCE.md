# 数据、复算与例外

按 [906333a 执行单](../noisemap26-visual-scorer/SERVER_CODEX.md) 配置 G、P1、NEW、Z、OLD、NAV8、FEATURE_LOCAL、LOGS、IMAGES、VISION、OUT。另将 J 指向 noisemap26-visual-scorer，V 指向本目录，均为绝对路径。使用空的独立 OUT。训练节点使用 103,288 行原始完整末层缓存，不做截断和填充猜测。开发池单独使用 [25 的 pack 和 unpack](../noisemap25-decision-results/REPRODUCE.md) 从完整副本校验传输 256 行，仅供原始 panel。DSW 使用 Python 3.10、PyTorch 2.4，训练与内验证使用 Python 3.12、PyTorch 2.11。公开验算在本目录执行 `python -IB verify.py`。仅复算汇总间的一致性，私有原始数据另存。

## 旧权重复算

执行单中的 check、panel 以及两次 audit。check 通过 12 项测试。下列命令在完整缓存上等价。训练清单另先用 manifest 生成，audit 再校验一致性。没有重新生成 D0 候选。

```bash
cd "$J"
bash run.sh check
bash run.sh panel
for tier in pilot dense; do
    bash run.sh audit --tier "$tier"
done
```

## 历史输入和异常记录

原始 scan 在一个约 1 秒的帧间隔处按 0.75 秒阈值终止。逐日志核对发现先导清单 26/8,192 行和完整清单 81/34,414 行出现一次断帧。为保持既有划分，保留同日志此前三张真实图像及当前帧，断点样本最早约为 −2 秒。只接收三段均约 0.5 秒或其中一段约 1 秒且对应原始帧链接断开的窗口（容差 0.05 秒）。不补图，不取未来图像。复用原始几何函数时临时的等间隔序号只供该函数检查次序，落盘时一律写回实测相对时间。全部组共用相同时刻与位姿输入。这一做法偏离严格 2 Hz 窗口，结论适用于包含少量缺帧的实际日志。

保留四帧前视及当前左右前视，先导共 45,862 张独立图片，完整清单 152,488 张。原实验依赖与本机 kernels 包的类型校验冲突，提取进程清除额外 PYTHONPATH，使用镜像自带依赖。使用原 ReCogDrive-VLM-2B 的 InternVL 视觉塔，从本地 safetensors 按 vision_model 前缀严格加载所有视觉参数，无需加载语言模型。仅在可信、已检查的本地实现上运行。原图 RGB 双三次缩放到 252×420，ImageNet 归一化，BF16 前向。按行还原 18×30 个 patch，去掉 CLS 后池化为 6×10×1024，保存为 FP16。见[先导检查](pilot/camera.json)。检查全部视角顺序，按行号等距抽取 24 帧验证图像字节独立、历史特征变化及数值范围。未做相机间投影。

```bash
set -euo pipefail
export J V OUT LOGS IMAGES VISION
pids=()
python -B "$V/code/scan.py" pilot dense
tier=pilot
for rank in {0..15}; do
    env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$rank python -B "$V/code/tower.py" \
        --out "$OUT/$tier/vision" --manifest "$OUT/$tier/manifest.npz" \
        --images "$IMAGES" --backend internvl --model "$VISION" --batch 8 --rank "$rank" --world 16 &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || exit 1; done
bash run.sh pack "$tier" --verify
python -B "$V/code/camera_audit.py" "$tier"
```

拟合沿用任务书六臂，先导种子 19，每臂单卡，3 个数据加载进程。将 code/observe.py 复制到独立的 sitecustomize.py 并将所在目录加入拟合进程的 PYTHONPATH，记录耗时和峰值显存。所有原图、逐场景索引、特征、权重和运行日志均保留在私有环境。

## 训练种子和设备

用户在先导期间指定优先提高性能，取消多训练种子验证。仅运行种子 19，保留原有的三个候选轮换、开发池双键和重抽日志流程。区间只衡量日志抽样差异。完整集计划用 32,768 训练帧、同一 1,646 内验证帧，先导用 6,546 训练帧。独立读出头的 S 与旧模型还受网络和监督差异影响，新增观察的效应只通过匹配输入组判断。

两节点各有全量原始末层缓存。每台运行 `python -B "$V/code/check_cache.py"`，核对 103,288 行完整标记、清单中全部 token 对齐、合并的 34,670 行非空，并对小状态与逐行特征摘要再次计算 SHA-256。两份均为 `4dbd82af21cee62da0ee769854077259a93a7f040a0344c4f867148c753fe0b6`。此处的行数包含单独复算父模型的 256 个开发样本，拟合仍只读取训练清单与内验证集。

```bash
cd "$J"
tier=pilot
# 完整集改用 dense 和 6 个加载进程，提取命令也要切换 tier
for arm in state vlm current history visual sides; do
    bash run.sh fit --tier "$tier" --arm "$arm" --seed 19 --workers 3
done
bash run.sh compare --tier "$tier" --seed 19 --with-sides
python -IB "$V/code/export_runs.py" "$tier"
python -IB "$V/code/tables.py" "$tier" > "$V/$tier.md"
cd "$V"
python -IB verify.py
```

每次单卡独立拟合，允许在不同卡上并行。先导每 512 步选点一次，到 2,048 步。完整集同一间隔，到 4,096 步。学习率 0.0002，批量 64，AdamW，宽度 256。先导视觉缓存由一台 16 卡节点提取，完整集由另一台提取。各模型检查点单独保留，按内验证 S 最高取最早轮次。配对复算先校验每个检查点哈希与最佳分数。上述 export_runs 需要已启用 observe 计时。

## 完整集验证与选轨误差

两台机器各用三张卡，一张卡一个独立进程。当前帧、历史、侧视三个输入对照放在同一节点。状态、原始末层、纯视觉三个对照放在另一节点。每个模型只用 19 号种子。评分器选择原训练流程保存的最佳单个权重，不做集成。

完整集的 compare 在统一节点上重算所有组。为了在预测锁定后分析失误，以下命令替代上面的完整集 compare。包装函数只记录原 validation 返回值，不参与学习、选点和候选排序。两端的缓存标识和最佳权重必须和选点记录匹配。只可在新的验证输出目录生成一次。

```bash
cd "$J"
export PYTHONPATH="$J:$J/../noisemap25-decision-audit:$J/../noisemap24-intent-scorer:$J/../noisemap23-scorer:${PYTHONPATH:-}"
python -B "$V/code/readouts.py" compare --tier dense --seed 19 --with-sides --workers 6
python -B "$V/code/decision.py"
cp "$OUT/dense/decision.json" "$V/dense/decision.json"
```

诊断用原模型同一轮换内同一组 16 条候选，按预测降序稳定排列。Top-2、Top-4 给出截取相应条数后用真实分选轨的乐观上限。分量替换将所有候选的指定预测分量替换为回放真值，以同一评分公式重排后计算相对原单选的 S 变化。每次都从原预测出发，各项变化不可相加。这些诊断使用了部署不可见的标签，仅用于定位误差。没有搜索融合权重、额外训练或查看 NavTest。

## 单种子开发复验

原流程要求多个种子才能取得替换资格。按用户最新指示，只做探索性复验。新增 [panel26.py](../noisemap26-visual-scorer/panel26.py) 的显式 `--explore-seed19` 选项，默认路径和多种子要求保持不变。只有 current、history 均较 Dense4096 提高 S、原严重错选组贡献为正且严重错选率下降，才运行该复验。先校验单种子内验证摘要、检查点、塔和模型摘要。输出文件与正式开发池结果分开。原池预测、分量和候选哈希仍须完全相等。不得直接作为替换依据。

```bash
cd "$J"
python -B "$V/code/scan.py" dev
pids=()
for rank in {0..15}; do
    env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$rank python -B "$V/code/tower.py" \
        --out "$OUT/dev-vision" --manifest "$OUT/dev.npz" \
        --images "$IMAGES" --backend internvl --model "$VISION" --batch 8 --rank "$rank" --world 16 &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || exit 1; done
bash run.sh pack dev --verify
python -B "$V/code/camera_audit.py" dev
for arm in current history; do
    bash run.sh panel --arm "$arm" --explore-seed19
done
```

开发视觉缓存包含 1,462 张独立图像、无断帧。图像提取使用与训练相同的 16 卡配置。开发池的选轨复验在 DSW 运行，与父模型哈希复算使用同一环境。
