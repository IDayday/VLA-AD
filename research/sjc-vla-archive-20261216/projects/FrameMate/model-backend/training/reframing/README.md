# 已知取景变换与候选排序

这是 B06/B07 的 DSW 单卡复跑入口。按[后端环境](../../../doc/backend-environment.md)准备 UNIC、CLIP 和项目 Python，在仓库根目录执行。训练、开发、盲验的原作清单、照片使用权及参考框生成规则见[数据说明](DATA.md)和[盲验来源核对](blind-sources.md)。

## 先比较基线，再训练

以下命令的输入是有使用权的评测素材。每张 JPEG 从公开原作即时生成；输出 JSONL 记录来源、帧字节摘要、参考框、真实模型产生的候选框、分数与场景决定。相同记录可用于所有选框方案的逐帧配对。衍生图像不会写入服务日志或训练缓存。

```bash
py=model-backend/.venv/bin/python
experiment=model-backend/training/reframing
results=model-backend/artifacts/reframing
mkdir -p "$results"
"$py" -B "$experiment/extract.py" dev --output "$results/dev.jsonl"
"$py" -B "$experiment/compare.py" --dev "$results/dev.jsonl" --output "$results/b06.json"
"$py" -B "$experiment/extract.py" train --output "$results/train.jsonl"
OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 "$py" -B "$experiment/ranker.py" --train "$results/train.jsonl" --dev "$results/dev.jsonl" --output "$results/retrained.json"
"$py" -B "$experiment/extract.py" blind --output "$results/blind.jsonl"
"$py" -B "$experiment/compare.py" --train "$results/train.jsonl" --dev "$results/dev.jsonl" --blind "$results/blind.jsonl" --weights "$experiment/ranker.json" --output "$results/report.json" --pairs "$results/pairs.jsonl"
```

重训命令固定 OpenBLAS 为一个线程。在该 DSW 环境中，重新拟合与随仓权重逐字节相同。

B04 取 UNIC 分数最高的有效框，共识规则取与同帧各候选交并比之和最大的有效框。学习方案冻结 UNIC，在同帧候选差分上拟合 18 个系数。训练对优先选择方向正确的框；两个方向都正确时，参考框 IoU 相差超过 0.04 才用于排序。没有对应方向的训练帧跳过；评测时所有帧计入。每个方向和其中每帧分别均衡加权。候选分差未超过 0.25 时仍取首框。服务执行时，三个方案都只能使用当前帧产生的候选和 UNIC 分数。

报告的五向宏平均等权计算左、右、上、下和 hold 五类召回率，另列每帧方向命中、错误 hold、平均框 IoU 和每张原作的收益与退化。场景分支拒答时，服务收起整条建议。报告将几何分支的全部输入与最终可见建议分别计数。理想方向上限使用真值检查候选里是否存在正确方向，用于估计排序空间。

## 在实际服务上复测

保持两个 B05 校准开关为默认。对默认服务、简单规则或冻结的学习候选，分别把下面的 `mode` 设为 `baseline`、`simple` 或 `model-backend/training/reframing/ranker.json`。每次启动独立的服务进程。

```bash
mode=baseline
FRAMEMATE_COMPOSITION_RANKER="$mode" FRAMEMATE_ALIGNMENT_CALIBRATION=baseline FRAMEMATE_SCENE_CALIBRATION=baseline \
  model-backend/.venv/bin/python -B -m uvicorn framing.service:app --app-dir model-backend --host 127.0.0.1 --port 8000 --no-access-log
```

在另一终端先按[服务时延检查](../../../doc/backend-environment.md#1b-联合推理服务)测量就绪后的首帧和三个画幅。下列命令复验原冻结服务集及新盲集全部序列。服务全局限流时，不同客户端之间间隔一秒。重放客户端比较帧摘要、ID、JSON 契约、场景/拒答、方向和框坐标。

```bash
py=model-backend/.venv/bin/python
url=http://127.0.0.1:8000
sleep 1
"$py" -B tests/e2e/quality/evaluate.py --base-url "$url" --output /tmp/framemate-fixed.json
sleep 1
"$py" -B tests/e2e/reframing_replay.py --base-url "$url" --rows model-backend/artifacts/reframing/blind.jsonl --selector baseline --output /tmp/framemate-replay.json
```

复测共识规则时使用 `--selector simple`；复测学习候选时使用 `--selector learned --weights model-backend/training/reframing/ranker.json`。晋升门槛及版本决定见 [005 号计划](../../../agents-plan/005-PPU取景变换与候选排序.md)。

## B08 根据上一帧指令移动相机

B08 客户端读取有使用权的原作，根据服务上一帧的实际方向重新裁剪下一帧。每张原作有五个起点；`follow` 执行方向，`stay` 保持原地。参考窗和真实中心位置仅供客户端计分。重放 B08 时设置 `FRAMEMATE_SUBJECT=baseline`，按上面的命令启动 B04 并等待就绪，再从仓库根运行下列命令。两个控制臂可顺序共用同一回环端口。

```bash
py=model-backend/.venv/bin/python
results=model-backend/artifacts/b08
url=http://127.0.0.1:8000
"$py" -B tests/e2e/closed_loop_framing.py --arm follow --base-url "$url" --output "$results/follow.jsonl"
sleep 1
"$py" -B tests/e2e/closed_loop_framing.py --arm stay --base-url "$url" --output "$results/stay.jsonl"
"$py" -B model-backend/training/reframing/closed_loop_report.py "$results/follow.jsonl" "$results/stay.jsonl" --output "$results/report.json"
```

回包和每步实际像素窗写入 JSONL，只有整组完成后才发布输出。并行复跑可按原作指定 `--shard-index 0 --shard-count 2` 和 `--shard-index 1 --shard-count 2`，每个并行客户端使用独立的同配置回环服务端口和输出文件。计分时传入两臂全部分片。自由取景用原先冻结的 18 张标注图另跑 `tests/e2e/quality/evaluate.py`。[步幅与验收口径](../../../agents-plan/008-PPU停稳与纠偏评测.md)

B08 的候选对照使用相同服务入口和 JPEG 协议，只在服务启动时设置 `FRAMEMATE_COMPOSITION_RANKER=stop_vote`。其余分支保持默认。客户端相应加 `--model-label stop_vote`，将输出保存到独立文件，再将两种服务配置、两个控制臂的全部 JSONL 一起交给计分脚本。报告按原作和起点验证输入配对，`--sequences path.jsonl` 可另外导出逐条结果。
