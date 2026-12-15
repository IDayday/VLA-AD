# Late-ramp 视觉表征与跟踪基线

CPU 构建从 [73 个冻结变体](../inputs/world-late-ramp/late-ramp.json) 逐例等待 `RENDER.json` 与 `frames.zip`。每个世界独立提取四张前视 DINOv2 表征、三个相邻 Farneback 流场、SSDLite 与阶段性 Faster R-CNN 检测跟踪，以及基于各检测跟踪区域的光流距离变化代理。自车历史另作输入。慢快两世界的像素差只写入离线审计。

逐例产物写入已有 `results/world-vision/motion/single-world-*`、`offline-audit`、`results/world-ssdlite`、`results/world-rgb-tracker` 和 `results/motion-flow-*`。新增 ID 以 `-late-ramp` 结尾。原 268 个案例的视觉状态及验收文件以原路径和 SHA-256 保留。[Late-ramp 状态](../results/world-vision/motion/late-ramp-status.json)

DINO、Farneback 和 SSDLite/flow 阶段验收覆盖 73/73 例，511 个唯一前视表征均通过形状及有限值检查。两世界当前 RGB 在全部 73 例中逐像素一致。SSDLite 分别在慢车及快车世界的 45 例中找到焦点车。原 268 例的两份视觉回执 SHA-256 已复核，保持原值。[阶段验收](../results/world-vision/motion/acceptance-late-ramp-ssdlite.json)

Faster R-CNN 与对应运动流场已验收 73/73 例，慢车和快车世界各 73 例均有检测框。完整回执包含三阶段逐例摘要和初始 268 例的视觉回执校验。[完整验收](../results/world-vision/motion/acceptance-late-ramp.json)

- 单进程，GPU 屏蔽。SSDLite 与通用流场在渲染收齐过程中单线程增量运行。Faster R-CNN 检查原 268 案例覆盖后才写共享检测缓存。另一单线程的 gap-shift SSDLite 完成后，使用两个核完成剩余的 Faster R-CNN 批次，已写逐例结果继续复用。
- 逐例核验前视曝光时刻、渲染归档摘要、两世界当前 RGB 一致、DINO 与 Farneback 的形状和有限值。跟踪基线按原检测器和光流公式计算，未检测或流场不可靠仍保留原算法输出及对应标记。
- `acceptance-late-ramp-ssdlite.json` 在通用表征及 SSDLite 两阶段验收后写入。`acceptance-late-ramp.json` 再纳入 Faster R-CNN 和对应 flow。两个回执记录原视觉板摘要、代码版本和逐例输入输出证据。

```bash
CUDA_VISIBLE_DEVICES='' python -B src/world_late_ramp_cpu.py plan
CUDA_VISIBLE_DEVICES='' python -B src/world_late_ramp_cpu.py run --follow
CUDA_VISIBLE_DEVICES='' python -B src/world_late_ramp_cpu.py run --follow --threads 2
```
