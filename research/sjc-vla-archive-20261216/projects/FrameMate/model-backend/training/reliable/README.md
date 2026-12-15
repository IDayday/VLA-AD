# B10 横向纠偏与可靠报停

验证用户照着箭头挪动手机后，截断的头部、花或昆虫是否补全，补全后是否收到连续两次 `hold`。每一步只上传当前 JPEG，原图、标注框、上一帧、目标方向和成功条件只在模拟客户端使用。轻晃单独测四次不同取景。

## 素材和训练

[原作清单](photos.json)固定每张 Open Images test 照片的摄影者、来源、许可、内容摘要和主体框。本项目按作者重新划分。训练用 521 张新正例、222 张范围外图片及 B09 的 279 张训练正例。开发用 36 张正例、20 张范围外图片。两轮独立留出各用 48 张正例、18 张范围外图片，第二批另有[原作清单](second_holdout.json)。第一批揭晓后只用于后续回归。开发和留出的人头、花、昆虫各占一半、四分之一、四分之一。昆虫类沿用 B09 的标注集合，包含蜘蛛。排除既有作者和原作、组框、已截断或遮挡、非实物描绘，以及无法构造约定起点的图像。所有派生取景随原作分组。图像许可 CC BY 2.0，Google 的框标注许可 CC BY 4.0。[官方数据与许可](https://storage.googleapis.com/openimages/web/factsfigures_v7.html#license) · [照片许可](https://creativecommons.org/licenses/by/2.0/) · [标注许可](https://creativecommons.org/licenses/by/4.0/)

DSW 单卡冻结 DINOv2-S/14 register 编码器，336 像素输入产生 24×24 局部特征。用原作框监督四边距离、贴边分类和框内区域，用原作类别和范围外负例监督主体类别。完整、轻度和明显截断的视窗及跟随正确方向后的中间窗一起训练。随机种子 1011，AdamW 优化 28 轮，按开发集选取检查点。方向分数至少 0.50，且主要前景连通区域触及该边或预估边距为负，才考虑向该侧移动。最终版在每次给出方向前，还检验相反一侧是否留有一步空间，保护已完整的头部和下颌。主体类别置信度至少 0.90 时使用新方向，也可复核通过亮度与纹理门槛的语义拒答。其他画面走已有场景与构图分支。

按[环境说明](../../../doc/backend-environment.md#1b-联合推理服务)准备服务后，从仓库根目录运行。准备脚本按清单的摘要校验或恢复原作。服务本身只需模型权重。

```bash
py=model-backend/.venv/bin/python
pkg=model-backend/training/reliable
out=model-backend/artifacts/b10
bash model-backend/prepare_reliable.sh
"$py" -B model-backend/training/subject/prepare.py
"$py" -B "$pkg/prepare.py"
OPENBLAS_NUM_THREADS=1 "$py" -B "$pkg/train.py" --epochs 28 --views 23 --output "$out/retrained.pt"
```

## 真实服务复跑

分别在两个终端启动服务，将 `mode/port` 分别设为 `subject/8009`（B09）、`reliable/8010`（B10）。服务一直使用冻结的 v1.0.0。

```bash
mode=reliable
port=8010
FRAMEMATE_SUBJECT="$mode" model-backend/.venv/bin/python -B -m uvicorn framing.service:app \
  --app-dir model-backend --host 127.0.0.1 --port "$port" --no-access-log
```

从另一终端运行。完整和截断起点、步长、停止条件沿用 [B09 的几何协议](../subject/README.md)。每张原作再取四个完整窗口，每次中心沿一个轴平移约 1.2% 的画幅，第二到第四帧必须全为 `hold`。每组新负例另外包含 8 张压暗加噪的真实画面、8 张独立的平滑渐变，以及该组全部范围外原作。渐变和噪声以对应照片摘要为种子。客户端检查响应模式、帧 ID 及 2500 ms 的时限。并行回放时每个模拟客户端各用一个服务进程，以 `--part` 与 `--parts` 对原作分片。

```bash
py=model-backend/.venv/bin/python
pkg=model-backend/training/reliable
out=model-backend/artifacts/b10
for model in B09 B10; do
  port=8009
  if [ "$model" = B10 ]; then port=8010; fi
  base=http://127.0.0.1:$port
  "$py" -B tests/e2e/reliable_framing.py --base-url "$base" --model "$model" --split blind2 --output "$out/blind-$model.jsonl"
done
"$py" -B tests/e2e/reliable_framing.py --base-url http://127.0.0.1:8010 --model B10 --split b09 --cases full --output "$out/old-full.jsonl"
"$py" -B "$pkg/evaluate.py" "$out"/blind-B09.jsonl "$out"/blind-B10.jsonl "$out"/old-full.jsonl --output "$out/report.json" --per-original "$out/paired.tsv"
"$py" -B "$pkg/examples.py" --output "$out/examples" "$out"/blind-B09.jsonl "$out"/blind-B10.jsonl
"$py" -B tests/e2e/quality/evaluate.py --base-url http://127.0.0.1:8010 --output "$out/fixed.json"
```

时延使用两次独立的冷进程，在各自就绪后先发首帧，再按同样的节奏测三个画幅，各八次。用同一张有联合建议的人像，单卡串行，无其他评测负载。每次重启相应服务后执行计时命令。

```bash
"$py" -B tests/e2e/service_latency.py --base-url http://127.0.0.1:8009 --image tests/e2e/quality/frames/portrait-hopper.jpg > "$out/latency-B09.json"
"$py" -B tests/e2e/service_latency.py --base-url http://127.0.0.1:8010 --image tests/e2e/quality/frames/portrait-hopper.jpg > "$out/latency-B10.json"
"$py" -B "$pkg/decision.py" --report "$out/report.json" --fixed "$out/fixed.json" --latency "$out/latency-B10.json" --baseline-latency "$out/latency-B09.json"
```

重放首轮时，对应候选提交为 `294035c`，负例生成器修订为 `2e98823`。使用 `--split blind` 对应首批原作。最终候选为 `35ab02d`，第二批使用 `--split blind2`。逐原作 TSV 中，B09、B10 的字段并排，`NA` 表示该组未测的项目。所有验收轨迹及图片署名见[验收日志](../../../agents-log/12-02-16-PPU横向纠偏与可靠报停.md)。
