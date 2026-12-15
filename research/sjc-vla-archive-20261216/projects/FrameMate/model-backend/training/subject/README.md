# B09 自由取景主体补全

评测器在有人工标注框的完整原作上移动取景窗口。服务每步只收到本次窗口的 JPEG，客户端用原标注框计算主体可见面积。成绩衡量框的二维覆盖，细小轮廓和真实相机的视差需另行验证。这里的实验组名是 FrameMate 的重新划分。

## 素材、许可与分组

[照片清单](photos.json)记录原作页、摄影者和其 Flickr 账号、图片许可、Open Images ID、类别、标注框以及实际使用 JPEG 的 SHA-256。来自 Open Images 验证分区的单个头部、花朵或昆虫类近景（后者含蜘蛛）。筛选使用原始元数据中标为 CC BY 2.0 的图片；Google LLC 提供的框标注依 CC BY 4.0 使用。原始图像放在项目忽略目录，发布的案例注明摄影者、原作、许可和裁切操作。[官方标注与下载](https://storage.googleapis.com/openimages/web/download_v7.html) · [许可说明](https://storage.googleapis.com/openimages/web/factsfigures_v7.html#license) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

排除了所选同类多框、群体、遮挡、既已截断、绘画/物内标志、尺寸过小和不能在原作内走回的取景。按摄影者账号取一张原作，每张所有派生视窗随其分组。训练 279 张（190 头部、47 花、42 昆虫类），开发 24 张（12、6、6），新留出 36 张（18、9、9）。不同分组的作者账号、原作 ID 和输入摘要均互斥。包括历史素材在内筛查了 701 个输入，以原图及五个 76% 裁切位置的感知哈希作跨组比对，没有发现汉明距离不超过 6 的匹配。该检查用于排查常见近重复。

## 数据、训练与回放

从仓库根运行，先按后端环境准备好 UNIC 和 CLIP。重复运行准备脚本会校验本地图片，缺失时从清单的公开地址恢复。关键脚本如下。

```bash
py=model-backend/.venv/bin/python
package=model-backend/training/subject
results=model-backend/artifacts/b09
"$py" -B "$package/prepare.py"
OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 "$py" -B "$package/train.py" \
  --epochs 45 --views 33 --output "$results/retrained.pt"
```

训练冻结 CLIP ViT-B/16，用其视觉 patch 的最后层空间特征训练四边截断分类头。训练用已知主体框生成完整和不同程度截断的视窗；每条边的监督来自框落在该边外的比例。训练时输入图像裁切、插值、JPEG 编码与服务一致，头部使用四个边条的局部池化和全图上下文分别估计四边是否截断。开发集按截断方向正确率与完整报停率的平均选择轮次。线上沿用原场景分支的拒答；在人像和微距中按模型判断挑选对应方向的最高排名 UNIC 候选。缺该方向时提出等尺寸平移窗；边界证据不明确时沿用原首框。

每张开发/留出原作产生三个起点。完整窗口约能容纳主体并留出边距；其余两窗分别水平、垂直截去约 22% 的标注框面积，保留可见线索。选取可行画幅和方向，窗口始终在原图内。帧长边为 480 px。步幅为窗宽或高的 10%，主体框覆盖至少 98% 为补全。连续两次 `hold` 或业务拒答结束，否则最多 6 次观察、5 次动作。下列命令运行一个真实服务，另一个终端跑模拟手机。每版独立进程，对相同起点逐一调用，2500 ms 内校验 HTTP、UUID 和 v1.0.0 响应。

```bash
FRAMEMATE_SUBJECT=baseline model-backend/.venv/bin/python -B -m uvicorn framing.service:app \
  --app-dir model-backend --host 127.0.0.1 --port 8000 --no-access-log
```

```bash
py=model-backend/.venv/bin/python
results=model-backend/artifacts/b09
"$py" -B tests/e2e/subject_framing.py --base-url http://127.0.0.1:8000 --split dev \
  --arm follow --model B04 --output "$results/dev-b04-follow.jsonl"
sleep 1
"$py" -B tests/e2e/subject_framing.py --base-url http://127.0.0.1:8000 --split dev \
  --arm stay --model B04 --output "$results/dev-b04-stay.jsonl"
"$py" -B model-backend/training/subject/diagnose.py "$results/dev-b04-follow.jsonl"
```

B09 采用第二轮 320 像素模型。B10 晋升后，显式设置 `FRAMEMATE_SUBJECT=subject` 可重放该版，`baseline` 回退 B04。仅显式设置旧 B05/B07 对照开关时会沿用旧路径，避免影响以前的复现。可将服务变量切换为 `contrast`（简单前景色差对照）或训练权重路径（单帧主体边缘模型）。客户端的 `--model` 只给结果命名，须与服务配置对应。`--split blind` 使用独立作者集。将两版和两臂的 JSONL 一起传入 `report.py` 可验证比较输入的配对与完整性。`examples.py` 从两版记录重新渲染同一条轨迹的开始、中间及末帧。[010 号计划与准入标准](../../../agents-plan/010-PPU自由取景多步纠偏.md)

第二轮近补全训练使用下列命令。新增两个跟随正确箭头后的取景位置，并对较轻的截断和几乎贴边的完整主体做成对扰动。训练标签为主体距离某边不足约 1.8% 的自身尺寸也可继续向该侧补一点；开发与验收仍严格按框覆盖 98% 和两次明确 hold 计分。两轮都冻结视觉骨干和 UNIC。

```bash
OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 model-backend/.venv/bin/python -B \
  model-backend/training/subject/train.py --epochs 35 --views 36 --resolution 320 --finish \
  --output model-backend/artifacts/b09/retrained-finish.pt
```

交付版本的留出结果、逐原作配对表和带来源的画面对照见[验收记录](../../../agents-log/12-02-04-PPU主体补全.md)。
