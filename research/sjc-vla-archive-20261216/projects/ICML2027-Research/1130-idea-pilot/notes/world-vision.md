# 逐观测视觉基线

严格空场景与单 ConstantPlanner 配对的首次前视图已完成：196 对、274 个场景观测（78 个清路、196 个有车），271 个不同 RGB。来源 `inputs/world-pairs/worlds.json` 中 `sample_slots[0][0]` 的实际 HUGSIM `camera_zip` 和 `first_camera_entries['<FRONT VIEW>']`；选对清单是 `pairs.json` 的 `config_exact`、`empty_vs_single`、`ConstantPlanner`。不读取物理反馈或评分。

单图数据索引 `results/world-vision/world-pairs-observations.json`；每条含 world observation id、原始 PNG 文件 SHA256（原文件是 PNG，不是 JPEG）、RGB 内容哈希、ZIP 与条目、图像原尺寸及 embedding 路径。RGB 完全相同时共享编码文件；每次编码只输入当前单张图，编码内容不会访问或拼接对侧图像。`results/world-vision/images/<rgb_sha256>.npz` 中 `cls` 为 float32 `[768]`、`patch` 为 float32 `[16,28,768]`。274 条记录所指文件全存在、形状及数值有效。单张真实图重新加载模型重复推理，449×768 各值最大差异 0（本机、同环境）。

模型只读 `/mnt/LLM_weight/facebook/dinov2-base/`，`model.safetensors` SHA256 `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`，config SHA256 `f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70`；FP32、eval、Hugging Face Dinov2Model、CPU 两线程，不下载。原图 274 张均为 800×450，RGB 双三次缩放为 392×224（纵横比约 1.6% 调整），不裁去道路两侧；/255 后按 ImageNet mean `(0.485,0.456,0.406)`、std `(0.229,0.224,0.225)` 标准化。输出取模型最后的 LayerNorm 后 `last_hidden_state`，保存原数值，**没有进行逐 token L2 归一**；如方法要求单位向量应在读取时明确执行并固定。每个 patch 对应输入 14×14 像素。全量耗时 123.4 秒，含重复利用已编码图及差异标签制作，非 GPU 延迟。

离线两图差异只能用于训练或审计，不是单世界部署输入：`results/world-vision/world-pairs-offline-pairs.json` 是汇总，`offline-pair-labels/` 中每对存储各 patch 缩放后 >2/255 差异像素比例和是否存在变化。差异中位数为原图像素 1.30%；变化包围框在 392×224 输入上中位约 41.7×34.8 像素，10 分位约 23.0×17.4 像素。变化包围框仅是 RGB 差异的空间代理，并非精确车辆标注；小车甚至可能不可见。3 对前视 RGB 完全相同，分别为 `99383ba999fef95c`、`40f4537723634ed9`、`02c27a45b5ed6890`；对于只观察该前视首帧的确定性模型，这三对不可区分。不要把相同或近乎相同图像的单帧差异当成可识别信号。

复用/追加：`python -B src/world_image_features.py` 处理首次观测；`python -B src/world_image_features.py --source world-views` 读取已完成的 `inputs/world-views/rendered/<case_id>/RENDER.json` 和 frames.zip，在 receipt 指定的 `first_input_timing_us` 提取 clear/traffic 当前前视，未完成渲染自动跳过。新图单独编码并在内容哈希相同时去重，历史的首次观测文件不被覆盖。各 source 的汇总、观测、离线标签分开保存。

## 动态 twin 扩展

`python -B src/world_image_features.py --motion-root inputs/world-motion` 扫描完成的 `rendered/<case_id>/RENDER.json` 和 `frames.zip`，逐侧读取 `slow|fast/CAM_FRONT/<timestamp>.png` 的四张时序图，检查两侧各 4 个时刻一致；逐图使用同一 DINO 模型，按 RGB 哈希去重。`motion/single-world-history/<case>-<side>.json` 仅含这一世界自己的四个时间点、各自图像特征文件和光流路径；`motion/offline-audit/` 另存配对差异，当前帧 PNG 字节或 RGB 不同会列入状态错误。状态 `motion/status.json` 报告已完成目录和错误。仅当完整图片和 `RENDER.json` 已原子发布时处理。

每个世界独立从四帧计算三段 Farneback 光流，`motion/single-world-flow/` 的 `flow_px` 为 `[3,224,392,2]`，按 x/y 像素位移与图像时间配套；光流包含相机/自车运动，**未做相机运动补偿，也不是物体速度或车辆相对速度**。当 motion manifest 提供 `exposure_steps`、`ego_states_prefix` 时，在 `motion/single-world-ego/` 单独保存对应 4 个自车状态并验证 0.25 秒时钟，不将其混入光流或对侧观测。原 HUGSIM 单世界 4 张连续真实前视图验证光流 3×224×392×2 全有限；截至编写时 motion 渲染尚无可用回执，因此双世界时序完整链路仍待真实产物验证。

## 真实 motion 首对验收与持续处理（2026-12-01）

`m-36ad052f32ae-middle` 的 8 张真实前视图已完整读取；ZIP SHA256 与渲染回执一致，两侧当前图 PNG 字节和 RGB 一致、DINO 逐元素一致（同一个去重文件，CLS 和全部 patch 最大差 0）。三个历史时刻的 CLS 最大差依次约 0.693/0.543/0.632，patch 最大差约 7.306/4.154/4.439；原图 >2/255 差异像素占比约 1.124%/1.068%/1.090%，当前帧为 0。两侧独立 Farneback 均为 `[3,224,392,2]`、全有限；四帧 ego 文件分别可用。此检查证实历史视觉输入有差，并不证明运动速度估计或驾驶收益。

常驻命令 `python -B src/world_image_features.py --motion-root inputs/world-motion --follow` 加载一次 CPU 模型，两线程，合并 `manifest.json` 的 195 个主 case 与 `equal-endpoints.json` 的 73 个迁移 case；ego 来自对应清单。只扫描已有 `RENDER.json`、`frames.zip` 的完成目录，首次核验 ZIP 哈希；已验收并且所需单世界 DINO、ego、光流文件齐全的 case 直接跳过，不重复解压或计算。`results/world-vision/motion/status.json` 分组列出实际完成、冻结分母、未完成和错误；运行日志在 `results/world-vision-motion-follow.log`。跨世界差异仅离线审计，不进入单世界时序输入；PNG 压缩字节不等会记入审计，当前 RGB 不等则报错。

## motion 全量验收

主清单 **195/195**、equal-endpoints **73/73**，合计 **268/268**；所有回执均有两侧四时刻特征、单世界 ego 和单世界三段光流，输出含 1,728 个去重单图 embedding。逐文件核对 **536/536** 个光流形状 `[3,224,392,2]`、时间戳和有限值，文件缺失及错误均为 0。268/268 的当前前视图 RGB 和 PNG 字节相等、DINO 使用同一内容哈希文件；73/73 equal-endpoints 的第一帧也 RGB 一致。268/268 的前三帧至少一帧存在 >2/255 RGB 变化，表明数据中存在可见历史差异，并不代表模型能够识别速度或带来驾驶收益。结果见 `results/world-vision/motion/acceptance.json`。

完整运行中跟随进程曾无 Python 异常信息而意外退出；按逐场景回执重启后自动跳过已完成项，最终完整验收通过，根因未确定。状态表按完成一对原子更新；渲染就绪数按扫描轮次更新。模型只应输入当前世界的 embedding、光流及可用 ego，`case_id`、slow/fast、路径及配对差异为索引或离线标签，禁止作为模型特征。
