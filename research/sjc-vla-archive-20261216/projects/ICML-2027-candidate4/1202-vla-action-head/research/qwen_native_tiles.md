# Qwen-Drive 原生三视四帧固定特征对照

原生三相机 × 四时刻的直接规划 VLM 已能导出 **64×2560 BF16** 固定特征。DSW 同一份真实清单用单进程与双进程导出 7 个 TRAIN、3 个 TUNE，全部阵列逐位相同。合并后的四个既定静态监督臂各完成两次小规模更新，场景和动作曝光哈希一致。训练流水仅验收了功能。 [运行回执](../records/qwen_native_tiles_dsw.json) · [原生发行接口验证](qwen_native.md)

## 特征定义

- 严格沿用 Qwen-Drive `direct_planning` 的观测与 processor。顺序是前、左、右，每个视角内由最早到当前。无视角选取，输入 12 张图、四个相对历史位姿和发布导航字段。VLM 以最后一层 post-norm hidden 为导出源。原生缓存只在当前前向暂存，不落盘。
- 逐幅验证打开和关闭视觉标记、同一种 image placeholder、实际 processor 的 `grid_thw` 和 patch 行数。普通 JPEG 的历史网格为 18×34，当前网格为 44×80，经空间合并分别为 9×17 和 22×40。每幅图按高度及宽度取整对切，顺序左上、右上、左下、右下，对四块分别做 FP32 均值并输出 BF16。奇数网格中每个 patch 仅参与自己的块。
- 0–47 是 12 幅图的空间槽，48–51 是全零且 mask 为 false 的空槽。52–63 有 12 个语言槽，来自最后一个视觉闭标记后的后缀，均匀顺序分 11 段均池，最后一个关闭控制 token 单独保留。发行直接模式的 assistant 为空。 `ContinuousActor` 的原定义只读取前 52 槽，四空槽不产生注意力，12 个文本槽被归档。DSW 用同一个真实 TUNE 表征扰动这些槽，轨迹逐位不变，置零首图四槽后轨迹变化。
- 24 维显式自车输入采用冻结单视研究管线的同一函数和四个发布状态，TRAIN/TUNE 合并时要求逐值相等。四 split 用原完整 token、原数值 index、原路径和历史键核对。TEST/NAVHARD 观测对照只做 CPU 工程验证，含 16 字实拍及 17 字合成 NavHard。
- 时间因果性采用 NAVSIM 发布的同步观测包。前一轮真图检查发现六张当前槽曝光相对 LiDAR 锚点晚 0.673–39.801 ms。本轮保留这个发行同步定义。 [原生相机时钟检查](qwen_native.md)

每个原子块包含 `z.npy`、`mask.npy`、`aux.npy`、精确 `index/token.npy`、逐图网格和 token 范围、文本起点、整段 token 数及 prompt IDs 哈希。完成回执绑定所有数组的 SHA-256、输入和清单 SHA。启动重跑会跳过已提交块，通过互斥锁重派剩余块，末尾重验全部计划块。全量 121,346 行的特征阵列约 39.8 GB，训练语料额外保留自己的合并副本时两套约 80 GB。 [导出实现](../src/qwen_native_pack.py) · [池化实现](../src/qwen_native_features.py)

## DSW 小门

| 同一卡配置 | 实际样本 | 含启动墙钟 | 跳过每进程首场后 | 每进程峰值 reserved |
| --- | ---: | ---: | ---: | ---: |
| 单进程 | 10 | 33.5 秒 | 0.619 场/秒 | 10.24 GiB |
| 双进程 | 10 | 27.9 秒 | 0.940 场/秒 | 10.24 GiB |

两个进程合计的 reserved 约 20.5 GiB，数值来自两个进程峰值相加。DSW 暖态双进程 1.52×，外推 16 卡若保持 70–90% 汇总效率，全量约 2.5–3.2 小时，另计正式节点启动、共享盘争用和重试。实际 16 卡因素由下方真实统一清单决定。 [DSW 回执](../records/qwen_native_tiles_dsw.json)

## 16 卡验收与正式命令

以本任务包作为当前目录。实际的 16 卡两次验收由任务所有者调度，当前只生成清单及入口。验收用 32 个真实 TRAIN 日志、64 块、256 场景，含全部七个 DSW TRAIN。单进程与双进程使用不同输出根，同一份冻结清单。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/usr/local/bin/python

"$PY" -B src/qwen_native_pack.py launch \
  --plan runtime/qwen_native_tiles_bench_plan --out runtime/qwen_native_tiles_bench_p1 \
  --split TRAIN --gpus 16 --processes 1 --verify-weights

"$PY" -B src/qwen_native_pack.py launch \
  --plan runtime/qwen_native_tiles_bench_plan --out runtime/qwen_native_tiles_bench_p2 \
  --split TRAIN --gpus 16 --processes 2 --verify-weights

"$PY" -B src/qwen_native_gate.py --plan runtime/qwen_native_tiles_bench_plan \
  --p1 runtime/qwen_native_tiles_bench_p1 --p2 runtime/qwen_native_tiles_bench_p2 \
  --dsw-plan runtime/qwen_native_tiles_dsw_plan --dsw runtime/qwen_native_tiles_dsw_p1 \
  --output runtime/qwen_native_tiles_parallel_receipt.json
```

验收逐键比较两次真实 16 卡结果及 DSW 公共键。要求 16 张物理卡和声明的 16 或 32 个进程均有真实处理记录，每进程至少 2 场，所有核对阵列位级相同。主选项按暖态实际吞吐。双进程增益至少 5% 时取 2，否则取 1。含启动时间与每进程显存一并留下。 [16 卡验收入口](../src/qwen_native_gate.py)

```bash
PROC="$("$PY" -B -c 'import json; r=json.load(open("runtime/qwen_native_tiles_parallel_receipt.json")); assert r["passed"]; print(r["chosen_processes"])')"

"$PY" -B src/qwen_native_pack.py launch \
  --plan runtime/qwen_native_tiles_full_plan --out runtime/qwen_native_tiles_features \
  --split TRAIN TUNE --gpus 16 --processes "$PROC" --verify-weights

"$PY" -B src/qwen_native_corpus.py --plan runtime/qwen_native_tiles_full_plan \
  --features runtime/qwen_native_tiles_features --out runtime/qwen_native_tiles_corpus \
  --reference runtime/corpus-raw --split TRAIN TUNE

"$PY" -B src/qwen_native_train.py --recipe config/qwen-native-tiles-scratch.json \
  --out runtime/qwen_native_tiles_scratch --devices 8

"$PY" -B src/qwen_native_pack.py launch \
  --plan runtime/qwen_native_tiles_full_plan --out runtime/qwen_native_tiles_features \
  --split TEST NAVHARD --gpus 16 --processes "$PROC" --verify-weights

"$PY" -B src/qwen_native_corpus.py --plan runtime/qwen_native_tiles_full_plan \
  --features runtime/qwen_native_tiles_features --out runtime/qwen_native_tiles_corpus \
  --split TEST NAVHARD
```

TRAIN/TUNE 优先出齐后即可使用独立的训练卡分配进入八臂训练。 `--devices` 应与实际可见卡列表一致，可在拥有 16 张可见卡的作业使用 16，八个独立试验各用一张卡。正式配置完全沿用对应单视静态库的 192 宽、2 层、26,000 更新、每步 48 对及两个固定训练种子 270781/270782。四个选定训练目标是 `rank_levels`、`levels`（return）、`single_level`、`distill`。标签/候选轴只在原静态库训练内用，部署直接给出一条轨迹。每臂包含同样的 13,000 步与末步 TUNE 推理产物。训练试验锁定原配置的同轴曝光，产物记录原生观察配方身份。 [冻结训练配置](../config/qwen-native-tiles-scratch.json) · [语料合并](../src/qwen_native_corpus.py) · [训练入口](../src/qwen_native_train.py)

现有可复核的 Qwen 完整 NAVSIM 运行入口将模式绑定为 `reasoning_planning`。接入代码明确支持 `direct_planning`，本轮未找到与当前原生 direct 输入模式完全匹配的全量公开专家成绩。未使用这些历史预测选模型。 [Qwen-Drive 完整运行模式](../../../Qwen-Drive/1126-batch1-baseline/code/nav_run.py) · [Qwen-Drive 正式推理参数](../../../Qwen-Drive/1125-qwen_drive_integration/code/navsim_infer.py)
