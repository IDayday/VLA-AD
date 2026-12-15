# 末段加速的真实渲染迁移检验

73 个原定重建通过 4 Hz 历史几何预检。两种世界在决策时刻共享自车、相机与同一辆原生 Gaussian 车的准确姿态。两种历史速度不同，决策后的两条交通轨迹与父实验分别一致。慢终速世界在完整 1.5 秒历史内多走 0.625–1.125 米，因此只比较首尾的位移会得到反向的终速排序。

| CPU 预检 | 结果 |
| --- | ---: |
| 冻结父案例数／保留 | 73／73 |
| 历史交通体接触排除 | 0 |
| 历史交通体离重建路径超过 5 米排除 | 0 |
| 最小自车与交通体盒分离距离 | 2.664 m |
| 最大交通体到重建路径距离 | 4.570 m |
| 最大加速度绝对值 | 3.600 m/s² |
| 每世界与两个父规律核对的未来时点 | 25 |

## 运动与评价

设决策时刻为 `t=0`、加速段长度 `T=1.25 s`、本世界终速为 `v_end`、对侧终速为 `v_other`。在 `[−T,0]` 内，交通体沿原方向相对焦点位移为 `v_end*t + (v_end-v_other)*t²/(2*T)`，之前以 `v_other` 从加速段起点向过去延拓，之后以 `v_end` 匀速。两个连接点的位移和速度都连续。每个案例的父清单以及原 268 案例验收回执锁定 SHA-256。程序沿用同一重建、难度、间隙、物体、冻结分组、原始 ego 前缀、原始相机和原始动作噪声种子。历史路径预检采用重建中心线 XY 距离及自车与交通体定向盒分离轴距离。额外的 40 Hz 自车线性插值检验获得相同的最小盒间距及最大路径距离。原生渲染还核对每一步 live route、接触、焦点相机和交通体 SE3。

为每个世界独立渲染 3 路、4 个曝光槽，共 24 个原生 PNG。3 对当前 RGB 必须逐像素相等，历史可见性作为辅助标签计数。所有通过原生物理与焦点检查的案例都走同一 Qwen greedy 入口，两世界各取末层缓存 2560 维向量，并在同一个实际噪声张量下由 RL 和 IL 各解一条 50×3 动作轨迹。验收核对 PNG、缓存向量、两头动作、实际噪声和缩采样到 HUGSIM 的 8×2 控制量。

重复当前帧分支只有在母本与本轮的六张当前 PNG 原始字节及解码像素、相机和自车历史、物体焦点姿态、Qwen 版本与源码哈希、共同噪声都匹配时才复用。回执记录原始分支时耗，增量时耗只累计实际运行的推理。证明不成立时按同一原生处理器现场运行完整 12 槽重复当前帧输入。

73 例全部通过独立验收。每例的三路当前图逐像素一致，最早曝光均不同，73 例均达到历史差异阈值，慢、快世界的 Qwen 处理输入均可区分。通过验收的 438 条动作含新推理的 292 条和跨板次逐字节核验后复用的 146 条，缓存向量共 219 条。复用回执无回退，原 268 例验收文件 SHA-256 保持冻结值。[独立验收回执](../inputs/world-late-ramp/acceptance.json)

## 清单、运行与复查

- [预登记协议](../inputs/world-late-ramp/protocol.json) · [73 例冻结清单](../inputs/world-late-ramp/late-ramp.json) · [逐例 CPU 预检](../inputs/world-late-ramp/cpu-preflight.json)
- [清单和几何生成器](../src/world_late_ramp_inputs.py) · [原生渲染、Qwen 与深度验收](../src/world_late_ramp.py) · [渲染入口](../src/world_late_ramp_render.sh)
- 单卡原生渲染耗时 374.94 秒，含模型装载的常驻 Qwen 耗时 446.44 秒，共 13 分 41 秒。渲染峰值预留显存 7.08 GiB，Qwen 为 13.75 GiB。每例原生场景加载、渲染校验、双方 Qwen 推理的中位耗时分别为 2.61、1.80、4.17 秒。 [渲染日志](../logs/world-late-ramp/render.log) · [Qwen 日志](../logs/world-late-ramp/qwen.log)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python -B src/world_late_ramp_inputs.py
CUDA_VISIBLE_DEVICES=0 bash src/world_late_ramp_render.sh
CUDA_VISIBLE_DEVICES=0 bash src/qwen_run.sh src/world_late_ramp.py infer
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python -B src/world_late_ramp.py accept
```
