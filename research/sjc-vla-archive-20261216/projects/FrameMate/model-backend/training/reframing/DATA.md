# B06 已知取景变换数据

这套数据检验模型能否从一张偏离参考位置的取景帧给出指回参考画面的建议。每张公开原作生成横移、竖移、居中变焦和边缘截断四段短序列。模型只看当前 JPEG；原作、参考框、序列编号和标签留在评测端。几何正确率衡量恢复参考位置的能力，摄影审美和真实手持跟随效果仍须分别评价。

## 原作与划分

训练和开发复用 B05 已核验的 [CC0 照片清单](../composition/photos.json)及其[许可与作者分组说明](../composition/README.md)。沿用该包 `partition(author)` 的划分，仅取 `train`、`dev`。从新[独立盲集清单](blind.json)读取盲验照片。每张原作的全部派生帧归入同一组。分母如下。

| 组别 | 原作 | 作者 | 序列 | 派生帧 | 上/下/左/右各自帧数 | hold 帧 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练 | 82 | 61 | 328 | 1558 | 246 | 574 |
| 开发 | 30 | 18 | 120 | 570 | 90 | 210 |
| 新盲验 | 28 | 28 | 112 | 532 | 84 | 196 |

每帧的输出长边为 480 像素，采用横向 4:3、纵向 3:4 或方形 1:1，每张原作均覆盖三种画幅。原作 ID 的固定哈希决定三种画幅对应哪种序列以及平移起始方向。训练、开发、新盲验帧中最大 JPEG 分别为 143562、133552 和 101926 字节。重复停稳帧按连续序列的时间步计入；同一原作的派生视图不构成独立的自然照片。

## 已知变换与判据

先按 EXIF 转正原作。在原作中取居中的目标画幅窗口，约为可容纳的最大同画幅窗口边长的 64%，将其设为参考。所有视窗取整数像素边界，宽高保持画幅比例。以下位移单位为**参考窗**在移动轴上的宽或高。缩放以参考窗边长为一倍。

| 序列 | 每原作帧数 | 取景方式 |
| --- | ---: | --- |
| 水平、垂直移动 | 各 6 | 相机中心沿该轴经过 −0.16、−0.08、0、0、+0.08、+0.16，或逆向经过这些位置。中间两个相同时间步用于停稳对照，记为 `settle`；其余记为 `translation`。 |
| 居中变焦 | 3 | 相机视窗从 1.18、1.00 变为 0.78 倍；中心已对齐，三帧均标 `hold`。目标框 IoU 单独衡量尺度是否合适。 |
| 边缘截断 | 4 | 以 0.86 倍视窗按左、上、右、下依次偏移 0.24。参考画面的一部分自然落在取景范围外。 |

取景只从同一张原作内裁剪，不用黑边、人工遮挡色块或镜像填充。各标签共用 Lanczos 缩放及质量 85 的 JPEG 编码。返回的 RGB 与真实服务对同一 JPEG 的解码逐像素一致。停稳序列模拟无运动的理想状态；未加入光照变化、光流、运动模糊或真实三维遮挡。

`reference_px` 和 `view_px` 为转正原作的左、上、右、下像素边界。将参考框的每个角减去视窗左上角，再以视窗实际宽高分别归一化，得到上传坐标中的未裁剪 `box`。例如相机视窗向右偏移参考宽度的 0.16 且尺度不变，目标框左缘约为 −0.16，方向为 `left`。平移按两个中心在原图中的相对位置给出方向；每个移动帧只偏移一个轴。中心重合时返回 `hold`。

## 复跑

在仓库根目录运行，缺失的原作按清单下载至项目素材缓存并校验 SHA-256，所有派生 JPEG 在内存生成。

```bash
export PYTHONPATH=model-backend
model-backend/.venv/bin/python -B -m training.reframing.dataset train
model-backend/.venv/bin/python -B -m training.reframing.dataset dev
model-backend/.venv/bin/python -B -m training.reframing.dataset blind
model-backend/.venv/bin/python -B -m pytest -q model-backend/tests/unit/test_reframing_dataset.py model-backend/tests/integration/test_reframing_replay.py
```

`iter_frames(split, *, manifest=None, directory=None)` 顺序生成 `(meta, rgb, jpeg)`。训练和离线打分读取 HWC `uint8` 的 RGB，模拟手机发送同一个 `jpeg` 字节串。组内所有 JPEG 的 SHA-256 （32 字节）按生成顺序连接再求 SHA-256，作为该环境的复现校验值。训练为 `f0d6076371efd6220cec445b548447bc9cb8405c2eaa4a3c715824039a6552bb`，开发为 `2d14b4eb7d447317eebd5af9f6d8dbc3e96c373d94c73f56da9c2697b7ccba74`，新盲验为 `0b58ddc316b2eaedf6377359ff91b7429f4856be27e799fc1762e3ba5b1db78f`。
