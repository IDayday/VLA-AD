# 复现与代码导读

[总览](../README.md) · [方法定义](method.md) · [统计表](../results/README.md)

## 1　不下载数据即可核对的部分

从仓库根目录进入研究目录。统计复算需要 Python 3.10 和 NumPy。机制测试在能导入 PyTorch 时运行。

```bash
cd research/recogdrive-pareto
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/analyze.py
python tools/figures.py
python -m unittest discover -s tests -v
```

`analyze.py` 从匿名会话总和重建每组均值，并计算 154 个配对比较。运行前后可用 Git 检查变化。不同 BLAS 或 NumPy 版本可能导致末位舍入差异。图表均由本仓库脚本直接生成。没有单条轨迹、原始场景标识或模型参数。

## 2　数据和代码依赖

完整训练需检出本分支的仓库根目录及父提交 `870d7167b17889dbdc89d1517f428cd8d8ee083d`，并具备已有 ReCogDrive / NAVSIM 环境。可查阅根目录的 [environment.yml](../../../environment.yml) 和 [requirements.txt](../../../requirements.txt)。下列版本为归档时可见的运行环境记录，设备使用支持 CUDA 接口的 PPU 适配栈。

| 项目 | 值 |
|---|---|
| Python、NumPy、PyTorch | 3.10、1.26.4、2.4.0 |
| nuplan-devkit、Shapely、SciPy | 1.1.1、2.1.2、1.11.4 |
| timm、Transformers、PyTorch Lightning | 1.0.20、4.57.0、2.2.1 |

在研究目录运行 `python code/prepare_source.py`。脚本校验基座 DiT 身份，将版本库中的 NAVSIM 源码复制到被忽略的 `code/src`，在副本中去除本批 IL 权重没有的 CoT 子层。该实验从缓存特征出发，不能启用这些子层。原仓库源码原样保留。已核对生成的 DiT 与实际实验副本逐字节一致。

以下环境变量均接收绝对路径，使用自备的可信权重与缓存。代码会读取 PyTorch 和 pickle 格式的已有数据。

| 环境变量 | 输入 |
|---|---|
| `TRAIN_FEATURES` | `<token前两字符>/<token>.pt`，包含 token 和 features。视觉隐状态为 2800 × 1536，另含 12 维历史、8 维自车状态 |
| `TEST_FEATURES` | `<log>/<token>/internvl_feature.gz`，含 last_hidden_state、history_trajectory、status_feature |
| `METRIC_ROOT` | 目录下含 metric_cache_train 和 metric_cache，各自按 log / unknown / token / metric_cache.pkl 组织 |
| `IL_CKPT`、`C2_CKPT` | public 路线需要公开 IL 与 C2 第 15,000 步的单一 actor。后者包含 347 个模型键 |
| `E170_CKPT` | e170 路线使用自训 Stage 2 第 170 轮 IL，同时作为初始权重和冻结参考 |

预先准备同一顺序的 JSON 数组 `code/meta/train103.json` 与 `code/meta/test_s0.json`。训练清单每行有 token、log 和 gt，gt 为 8 × 3 的原始轨迹。测试清单每行有 token、log、seed、feature_id，后者是压缩特征文件的 SHA-256。S0 依赖逐场景种子与原清单顺序。未经授权的原始清单和训练数据没有纳入 Git。拿不到相同清单、特征缓存或指定初始化时，不能保证逐场景复现。仅复算归档统计不需要这些输入。

## 3　执行路径

```bash
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python code/train.py public --check-imports
python code/train.py e170 --check-imports
```

正式训练使用单节点 16 卡。每个作业独立选择一行。须先配置上节输入。代码不连接集群控制面，不修改现有远程任务。

```bash
torchrun --standalone --nproc-per-node=16 code/train.py public
torchrun --standalone --nproc-per-node=16 code/train.py e170
```

[统一入口](../code/train.py)用原始联合训练循环完成前 5 次更新，再恢复优化器与模型状态，使用微批 2、累积 2 次、全局批量 64 的并行循环。每卡按顺序处理四个场景，重用链概率计算、与 CPU 仿真重叠、保留逐场景优势归一化。测试阶段保持逐场景推理，CPU 进程处理配对评分。主干初始学习率 public 为 2e−5、e170 为 1e−4，局部头为 1e−3。E170 经过第 15,000 步后按 C2 的步数偏移重启数据顺序和缩放后的学习率计划，保留完整方法的参数及优化器历史。该切换应在曲线解释中明确。

- [初期联合循环](../code/whole15/train_joint.py)与[优化后循环](../code/wait15/train_wait15.py)共用[联合模型](../code/whole15/model.py)。
- [评分调度](../code/speed15/joint_overlap15.py)、[延迟合并](../code/wait15/pending15.py)、[计算复用](../code/perf15/reuse15.py)、[无梯度图重放](../code/graphs15/replay15.py)和[评测](../code/perf15/nav_pipeline15.py)对应加速实现。
- [C2 历史训练机制](../code/b14/policy103.py)和[AI 偏好变换](../code/b14/pdms_policy.py)供审阅。统一入口以既有 C2 权重为起点，未打包 AI 盲评原件。
- [先导实验入口](../code/pilot.py)支持单卡执行，例如 `python code/pilot.py A1B1`。A0B0、A0B1、A1B0、A1B1 使用独立重采样或条件反射，T1B0、T1B1 使用分段采样。末位 1 表示启用相对偏好。各组都用 64 步和相同 E170。
- 正式输出位于 `code/whole15/runs/<route>`。同一路线再次运行会检查配置并读取已有 `resume.pt`。不同试验请使用独立工作副本。训练会产生大文件，已在 Git 中排除。

归档版把先前分阶段的运行脚本整理为独立入口，将硬编码位置替换为环境变量，并去除了调度、账户和节点识别逻辑。原长训经历多次计算调度升级，归档入口从第 6 步起直接采用优化版本。当前核验覆盖导入、训练计划、机制测试和下述单头复现，尚未用归档版重新执行两条 16 卡全程训练。

## 4　冻结主干的独立单头试验

使用该主干的训练回放，按原顺序构建只包含拟合样本的 NPZ，避免把验证或测试场景写入训练文件。plan、st、his、latent 的形状分别为 [N,8,3]、[N,8]、[N,12]、[N,512]，均为 float32。score 为 float64 的 [N,16,7]，分量在 [0,1] 内，按 PDMS、NC、DAC、EP、TTC、C、DDC 排列。16 档动作见 [r2_policy.py](../code/r2_policy.py)。

```bash
python code/fit_head.py /data/fit32k.npz code/outputs/reserve-90314 --method reserve --seed 90314
```

固定批量 256、10 轮，支持 control、reserve、boundary、joint。32,768 场景按原 8,192 条与新增 24,576 条拼接。推理用 [predict](../code/fit_head.py) 选档，再按动作表产生修正轨迹。评测缓存仅在主干、场景、输入轨迹和离散动作一致时复用。未命中者重新模拟。归档过程中使用实际训练回放重新拟合 reserve 90314，全部参数、归一化统计、12,146 个测试动作均与原实验一致。该检查支持单头拟合可复现，未对所有场景重新执行仿真。

## 5　从原实验目录重新归档

`tools/collect.py` 和 `tools/motivation.py` 面向已有的原始研究目录，读取历史多阶段输出。前者核验正式评分文件中的场景顺序、评测种子和指标恒等式，后者统计局部头留出场景的动作后果。原始目录的历史命名与新训练入口的输出路径不同。两者都不是阅读已归档结果的前置步骤。重新采集新时间点时，应同步更新文稿、测试期望值和选点规则。
