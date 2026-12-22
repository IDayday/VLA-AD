# Alpamayo 2 Edge 在 HUGSIM 的闭环评测与航向修正

原始发布权重、单候选直接下发、航向修正控制器的 **HD-Score 为 46.073**。后续 GA 表中的 **0.4630** 取自同批实验的主种子 `20261122`，对应百分制 46.300。若复核未修改的上游控制器，请用严格原版的 19.366。

[评测报告 PDF](Alpamayo2_Edge_HUGSIM.pdf) · [Excel 明细](Alpamayo2_Edge_HUGSIM.xlsx) · [分组成绩 JSON](results.json) · [5,232 回合 CSV](episodes.csv) · [航向修正补丁](heading.patch)

## 结果

表中分数均乘 100。每行覆盖 436 个场景配置和 3 个驾驶种子，共 1,308 回合。先在每个配置内平均三次结果，再对配置等权平均。场景覆盖 81 个重建场景，其中 Waymo 108 个配置、nuScenes 88 个、PandaSet 127 个、KITTI-360 113 个。

| 候选 | 控制器 | HD-Score | PDMS | NC | DAC | TTC | 舒适度 | RC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 单候选 | 航向修正 | **46.073** | 66.45 | 73.34 | 94.68 | 69.47 | 94.32 | 55.71 |
| 单候选 | 严格原版 | 19.366 | 55.19 | 71.54 | 83.27 | 65.59 | 80.00 | 29.12 |
| 六选一 | 航向修正 | 46.408 | 68.21 | 73.69 | 95.27 | 70.25 | 97.40 | 54.46 |
| 六选一 | 严格原版 | 25.465 | 63.45 | 77.24 | 89.43 | 72.36 | 83.19 | 34.28 |

同一单候选模型换用修正控制器后提高 26.71 分。原报告按 81 个重建场景聚类，做 10,000 次配对自助抽样，95% 置信区间为 +23.19 至 +30.35 分。修正后六选一相对单候选提高 0.33 分，区间为 −1.63 至 +2.40 分。

| 单候选航向修正 | HD-Score | PDMS | 回合 |
|---|---:|---:|---:|
| 20261121 | 45.821 | 66.262 | 436 |
| 20261122 | 46.300 | 66.715 | 436 |
| 20261123 | 46.099 | 66.365 | 436 |

## 航向为什么需要修正

模型的局部坐标为前、左。传给 HUGSIM 的点先转成 `(right, forward) = (-left, forward)`，iLQR 的状态位置则按 `(forward, right)` 排列。航向以正前方为零。对相邻控制点增量，下面两行分别对应上游写法和修正写法。

```python
strict_heading = np.arctan2(delta_forward, delta_right)
corrected_heading = np.arctan2(delta_right, delta_forward)
```

直行时上游写法给出 π/2，修正后给出 0。保留原有角度折回规则、初始速度和转角、求解器、仿真动力学与评分器。原实验通过 [corrected_control](hg_controller_diagnosis.py) 切换实现，保留了严格原版作为对照。该文件逐字保留冻结版 r006 的函数体，去除了外围工作区依赖。

### 验证与接入

使用未改动的 HUGSIM 提交 `62c690d39fd90020e68a196bd8bcc1c4d4191f2e`，安装 NumPy 后在本目录执行。脚本从指定源码提取上游 `traj2control` 函数，调用其实际 iLQR 求解器，使用可信的本地源码即可。

```bash
HUGSIM_ROOT=/path/to/HUGSIM
OPENBLAS_NUM_THREADS=1 python check_controller.py "$HUGSIM_ROOT"
git -C "$HUGSIM_ROOT" apply --check "$PWD/heading.patch"
```

[诊断回执](controller-check.json) 中的初始速度为 1 m/s，初始转角为 0。前向坐标为 0.5 至 4 米，右向坐标为下表系数乘以前向坐标的平方。表中单位为 rad/s。

| 系数 | 原版转向角速度 | 修正后转向角速度 |
|---:|---:|---:|
| 0 | 0.400 | 0.000 |
| −0.02 | −0.400 | −0.092 |
| +0.02 | +0.400 | +0.092 |

保留双控制器时，把本目录加入 Python 搜索路径，在原仿真器中按协议选择函数。HUGSIM 根目录也需要在 Python 搜索路径中。

```python
from hg_controller_diagnosis import corrected_control
from sim.utils.sim_utils import traj2control

controller = {
    "strict_upstream": traj2control,
    "corrected_heading_v1": corrected_control,
}[protocol]
acceleration, steering_rate = controller(plan, info)
```

如果只需修正版，可以在独立的 HUGSIM 副本上执行 `git -C "$HUGSIM_ROOT" apply "$PWD/heading.patch"`。补丁直接修改上游函数，应用后该副本不再提供严格原版对照。要复现上表，应先在未修改的源码上运行诊断。

## 闭环协议

- 使用 `nvidia/Alpamayo2-Edge`，版本 `f8951d095de3589b3face1dec3f4394c8ecedb38`。单候选为 `edge-single`，六选一为 `edge`，选轨策略为 `CLOSEST_LATERAL`。
- 五路渲染图像加前视裁剪的 30° 长焦，使用自车历史和导航指令。每个场景固定交通种子，每步推理种子为驾驶种子加从零开始的步号。512 token 用尽仍缺动作标记时只给对应候选补标记。单候选航向修正版未触发该回退。
- 取未来 0.5 至 4 秒的 8 个轨迹点，每 0.25 秒重新观测规划，最多 400 步。碰撞、偏离参考路线超过 10 米或路线进度达到 1 时结束。
- 历史实验每卡一路，iLQR 最多 100 轮，收敛阈值 1e-6，墙钟时限 50 ms。CPU 调度可能影响截断位置。后续 fast4 取消时限，新旧协议应分开比较。

## 离线复算

在本目录运行 `python verify.py`，仅依赖 Python 3 标准库。脚本核对 [SHA-256](SHA256SUMS)、436 个配置的重复覆盖、388,327 帧分项、5,232 个回合和各组均值。

- [逐帧分项](frame_scores.csv.gz) 每行首列对应 [逐回合表](episodes.csv) 的 id，后续每帧用四位数字依次记录 NC、2 × DAC、TTC、舒适度 C。按字符串读取以保留前导零。
- 每帧 PDMS = NC × DAC × (5 × TTC + 2 × C) / 7。每回合 HD-Score = 该回合平均 PDMS × RC。RC 取记录的全程最大路线进度并封顶为 1。NC 衡量规划轨迹的碰撞检查结果，CSV 的 collision 列记录回合终止时实际碰撞标志。
- CSV 的 explicit 为显式记录候选数量的帧数。早期六选一回执缺少部分候选数量字段，核验时使用配置与选中索引。单候选逐帧确认仅一条轨迹且选中索引为 0。
- 本次复核沿用历史帧级分项与 RC，没有重新渲染场景或由点云计算碰撞。分数以 0 至 1 存储。发布包排除了权重、场景、原始轨迹和运行日志。

## 原实验材料

[评测代码](../sjc-vla-archive-20261216/projects/Alpamayo/1121-first-baselines/code/hugsim/) · [原始汇总（含 1.5 对照）](../sjc-vla-archive-20261216/projects/Alpamayo/1121-first-baselines/work/hugsim/summary.json) · [后续 GA 主种子成绩](../sjc-vla-archive-20261216/projects/Alpamayo/doc/work-output/1214-ga-full-navtrain/benchmark-20261122.csv)
