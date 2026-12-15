# 模型后端环境

更新于 2026-12-01。此处记录 FrameMate 的 PPU 开发、推理验证和训练环境。

## 开发与推理

使用阿里云 PAI DSW 乌兰察布单卡实例，真武 PPU-ZW810E，显存 `97,920 MiB`（约 95.6 GiB）。在控制台选择官方镜像 `ppu-training:2.2.0-pytorch2.11.0-ppu-py312-cu130-ubuntu24.04`。

底座是 Ubuntu 24.04、Python 3.12、PPU SDK 2.2.0 和 CUDA 13.0。项目虚拟环境通过 `--system-site-packages` 继承镜像自带的 PPU PyTorch 2.11、TorchVision 0.26、NumPy 1.26.4 和其他依赖。项目额外安装 `opencv-python-headless==4.11.0.86`，用于从内存解码取景帧。

### 首次准备与换实例复用

新 DSW 使用相同镜像，并把同一份 CPFS 挂到 `/mnt/workspace`。从项目根目录执行以下命令。准备脚本创建缺失的虚拟环境和运行文件，并校验权重和样图。已有的虚拟环境、源码和权重会直接复用。

```bash
bash model-backend/prepare_ppu.sh
PYTHONNOUSERSITE=1 model-backend/.venv/bin/python -B model-backend/verify_unic.py
```

日常开发使用 `model-backend/.venv/bin/python`。如需换一张照片复验，在命令末尾加 `--image /path/to/frame.jpg`。切换到不同 PPU 镜像时，按目标镜像重新建立虚拟环境并跑一次单帧验证。

| CPFS 路径 | 用途 |
| --- | --- |
| `model-backend/.venv/` | FrameMate 专用 Python 环境 |
| `model-backend/artifacts/unic/checkpoint.pth` | UNIC 作者发布的权重，`925,663,011` 字节 |
| `model-backend/artifacts/unic/upstream/` | 固定提交 `d7ffa6147322d28d2e7acff18bea03bca5c9131b` 的 UNIC 源码，应用项目的 PyTorch 2 兼容补丁 |
| `model-backend/artifacts/unic/sample.jpg` | 单帧复验用的 PyTorch Hub JPEG 样图 |

这些文件保留在 CPFS。Git 里维护环境准备、兼容补丁和单帧验证三个入口。准备脚本固定 OpenCV wheel、权重和样图的 SHA-256，权重缺失时从作者公开文件恢复。 [准备脚本](../model-backend/prepare_ppu.sh) · [兼容补丁](../model-backend/unic-pytorch2.patch) · [单帧验证](../model-backend/verify_unic.py) · [UNIC 官方源码](https://github.com/liuxiaoyu1104/UNIC/tree/d7ffa6147322d28d2e7acff18bea03bca5c9131b) · [作者权重](https://drive.google.com/file/d/1owvtFQBCC4uxd5f6tRsh7Fgktuj8MzZy/view)

### 当前验收

- OpenCV 成功在内存中解码 `1546 × 1213` 的 JPEG。项目解释器加载的是官方镜像的 PPU 版 PyTorch 和 TorchVision。
- 官方权重以 `strict=True` 完整载入。样图按官方评测的短边 864 预处理后，在单张 PPU 上完成推理，产生 `[1, 90, 4]` 的原始预测和 5 个有效像素坐标框。
- 该提交的实际前向走 Transformer 的 `pretext_neck`。另用合成张量单独核对了源码保留的 QEM 模块所用的 `deform_conv2d`，FP32 的 PPU 与 CPU 最大绝对差约为 `1.55e-6`。

### DSW 开工验证与复现条件

2026-12-01，DSW 侧在提交 `284148b` 上反馈了以下实测结果。当前项目虚拟环境可直接启动 B01、B02、B03。DSW 优先复用下表的预装组合。需要复现 Windows 的工具环境时，可在单独的测试虚拟环境安装[锁定清单](../tests/integration/requirements.txt)。

| 契约工具依赖 | Windows 锁定版本 | DSW 实测版本 |
| --- | --- | --- |
| aiohttp | 3.13.5 | 3.9.0 |
| jsonschema | 4.26.0 | 4.21.1 |
| Pillow | 12.2.0 | 12.3.0 |

DSW 通过 18 个响应样例和 12 种 mock/probe 情形。独立 FastAPI/Uvicorn 测试服务通过原始 JPEG、帧 ID 和非法输入检查。真实模型服务的集成验收归 B04。[契约工具的验收边界](api/contract-v1.md#独立验收的边界)

| 工作包 | 实测证据与后续验收 |
| --- | --- |
| B02 坐标 | 在实测的 4:3 输入上，覆盖整张上传图的框在 UNIC 扩展画布中约为 `[0.14, 0.135, 0.86, 0.865]`。按该帧的缩放与补边还原后应为 `[0, 0, 1, 1]`。对 4:3、3:4、1:1 分别验证整图框及越界框，方向在还原后判定。这组小数只适用于该样例。 |
| B03 场景与质量 | 开工时标明哪些评测样本应给建议、哪些应拒答。B03 分别报告四类识别表现和拒答表现，并保留这两组样本供 B04 验联合结果。以应给建议的样本为分母，统计构图与场景同时正确且返回 `ok` 的比例，另报应拒答样本被放行的比例。 |
| B04 时延 | 4:3、3:4、1:1 各测 8 次，预热后 JPEG 解码、预处理、UNIC 前向及框后处理合计 50–67 ms。一次冷启动首帧为 3.06 秒。B04 从就绪后的首个请求开始，用模拟手机测量包含 HTTP、排队和场景分支的往返时延，分别记录首请求及后续请求分布。 |

## 1B 联合推理服务

从仓库根目录依次运行以下命令。依次准备 UNIC、CLIP ViT-B/16（约 599 MB）和 DINOv2-S/14 register（约 85 MB）。依赖版本见[服务运行环境清单](../model-backend/requirements-service.txt)，模型运行时均从本地加载。在 DSW 使用一个 Uvicorn worker 绑定回环地址。

```bash
bash model-backend/prepare_ppu.sh
bash model-backend/prepare_scene.sh
bash model-backend/prepare_reliable.sh
model-backend/.venv/bin/python -B -m uvicorn framing.service:app --app-dir model-backend --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

`GET /healthz` 在各分支完成横、竖、方形预热后返回 200。客户端按 v1 上传单帧 JPEG。服务逐段检查长度、尺寸和受限元数据，在内存解码为 RGB。亮度与纹理检查优先。CLIP 判断场景，B10 可以在光照和纹理合格时重新识别人像或微距。场景可用才调用 UNIC，按上传帧尺寸还原候选框，保留越界部分并返回一个主方向。

一个进程最多接收或处理一张帧。相邻获准推理的起始时刻至少相隔 500 ms，限流返回 429 和 `Retry-After: 1`。请求处理时限 2.2 秒，已提交的本地计算收尾后可接新帧。开发启动命令关闭访问日志。模型异常仅记录异常类型。完整的隐私和错误语义见[端云接口](api/contract-v1.md)。

在另一个终端运行以下检查。计时脚本应在新启动的服务上第一个发帧，覆盖禁止重定向的原始 HTTP 往返、三个画幅各 8 次连续请求、真实限流及恢复。延迟包括本机 HTTP 和模型推理，手机采集、移动网络及显示时延由 D02 验证。

```bash
model-backend/.venv/bin/python -B tests/e2e/service_latency.py --image tests/e2e/quality/frames/landscape-lake.jpg
model-backend/.venv/bin/python -B tests/integration/framing_contract.py check
sleep 1
model-backend/.venv/bin/python -B tests/integration/framing_contract.py probe --base-url http://127.0.0.1:8000
model-backend/.venv/bin/python -B -m pytest model-backend/tests
```

四类场景、构图和拒答的可复跑评测及样本权利说明见[质量评测](../tests/e2e/quality/README.md)。B10 已通过第二批独立作者验收，作为默认人像和微距纠偏分支。B05 两个校准头可单独用于对照，训练来源、参数及复测方式见[场景训练](../model-backend/training/scene/README.md)和[构图训练](../model-backend/training/composition/README.md)。

## 真机前取景对照

B06/B07 复用同一 PPU 环境和两个已校验的骨干。原作缓存位于 `model-backend/artifacts/composition-train`，结果默认放在 `model-backend/artifacts/reframing`。重放 B06–B08 基线时显式设置 `FRAMEMATE_SUBJECT=baseline`。需要重放简单规则或训练候选时，在启动 Uvicorn 的同一命令显式设置 `FRAMEMATE_COMPOSITION_RANKER`。[数据、训练与模拟手机复跑](../model-backend/training/reframing/README.md) · [质量和时延记录](../agents-log/12-02-02-PPU取景变换评测.md)

## B10 默认自由取景纠偏

服务加载随仓的 `framing/boundary.pt` 和本地 DINOv2 编码器。从单帧估计主体是否越过某边，并检查移动后对侧能否留住主体。已确定的风光和夜景沿用原建议。准备脚本校验编码器 SHA-256，缺失时从已有权重目录或固定公开版本恢复。手势、网络和真机手感由 D02 验证。[训练与复跑](../model-backend/training/reliable/README.md) · [B10 验收与失败案例](../agents-log/12-02-16-PPU横向纠偏与可靠报停.md)

## B09 历史对照

显式设置 `FRAMEMATE_SUBJECT=subject` 可单独加载随仓的 `framing/subject_edges.pt`，复用已有 CLIP 权重。只在人像、微距且场景分支给出建议时判断四边截断，优先选 UNIC 中对应方向的框，缺框时给出等尺寸小幅平移窗。风光、夜景和业务拒答沿用原路径。显式设置 `FRAMEMATE_SUBJECT=baseline` 可重放 B04；只设置旧实验开关也保留其历史行为。无需联网下载新的生产依赖。[训练与复跑](../model-backend/training/subject/README.md) · [验收与示例](../agents-log/12-02-04-PPU主体补全.md)

## 训练

轻量定向训练可在上述 DSW 单卡完成。如需扩展到 16 卡，取得用户授权后使用阿里云 PAI DLC 乌兰察布训练环境，每节点 16 张同型号卡，176 CPU核，1.717T内存，其他如镜像等环境信息和DSW相同。后续有需要的适合再补全完整环境信息。

