# Gap-shift 留出域的前视检测与速度代理

54 个冻结案例全部完成。每个慢车或快车世界用自己的四张前视 RGB、公开相机标定和当前自车速度独立计算。两世界当前 RGB 逐像素相同。SSDLite 在每个世界的 31 例中检测并关联了焦点车，未检出时保留原接口的 `found:false`。输出采用已有 `results/world-ssdlite/motion/<id>.json` 的结构，目标接触标签未参与读取或计算。[数据来源](../inputs/world-gap-shift/manifest.json) · [验收](../results/world-ssdlite/gap-shift-acceptance.json)

关联焦点车后，用视宽估计每帧相对距离，加上当前自车速度得到三个绝对速度代理。分别使用最近两帧差分、可用历史的一次拟合，以及二次拟合的当前斜率。验收逐例校验渲染归档摘要、实际四帧的时间及 RGB 摘要、逐图检测缓存和逐案结果。

```bash
CUDA_VISIBLE_DEVICES='' python -B src/world_gap_shift_ssd.py --follow
```
