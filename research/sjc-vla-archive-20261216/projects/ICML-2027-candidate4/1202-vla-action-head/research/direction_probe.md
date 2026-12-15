# 冻结直接策略的视觉方向试验

在训练侧留出的行程中检验一个机制问题。固定接收场景的自车历史、动力学和导航指令后，用另一个状态相近场景的视觉条件替换本场视觉条件。由此产生的动作方向，是否比同尺度的普通方向提供更多可恢复的原生仿真分？试验使用冻结的 `within-s1/weights.pt`，没有训练更新。每条轴的最佳候选由离线分数回看确定，只解释固定菜单上的可恢复增益。

## TRAIN 行程和控制对照

完整训练快照有 85,813 行和 130 个 session。训练 pilot 的 12,288 行来自 37 个 session。代码逐行检查两个快照中 pilot 行的 token、原始索引、session 和 log，并排除整个训练 session 与共享 log，余下 59,094 行和 93 个 session。固定种子 `270561` 将其中 24 个 session 留作条件均值、协方差拟合，69 个留作探针。拟合与探针的 session 和 log 分别互斥。没有用到专家未来轨迹、代理评分缓存、开发集候选或测试集反馈。[匹配预检](../records/direction_probe-cohort-preflight.json) · [样本配置](../config/direction-probe.json)

先按导航指令精确匹配，按过去状态距离选择另一行程记录，并将成对初速度差限制在 `0.8 m/s`。每对两端各当一次接收者，得到各自的事实轨迹 `p`，以及在该端实际 ego 下仅更换前 52 个因果视觉 token 和对应 mask 的轨迹 `v`。接收者的文字 token 与完整自车状态原样保留。独立方向的来源是另一对。四个接收者来自四个 session，两对的各对应端指令相同，速度差不超过 `1 m/s`，八步名义计划 XY RMS 距离不超过 `3 m`，平均名义曲率差不超过 `0.025 m⁻¹`。在这些约束内按名义加速度、曲率、路径长度、历史曲率和几何残差选近邻。匹配前只用过去状态和冻结策略的事实轨迹。[匹配实现](../src/direction_probe.py) · [名义匹配预检](../records/direction_probe-nominal-preflight.json)

正式配置的 CPU 名义预检选出 512 对、1,024 场，覆盖 69 个探针 session，尚未换图或评分。视觉对的初速度差均值 `0.088 m/s`、P90 `0.188 m/s`。跨对方向的对应端初速度差均值 `0.171 m/s`、P90 `0.380 m/s`，名义轨迹 XY RMS 均值 `0.713 m`、P90 `1.423 m`，历史曲率差均值 `0.00462 m⁻¹`、P90 `0.01205 m⁻¹`，名义平均曲率差均值 `0.00420 m⁻¹`、P90 `0.01015 m⁻¹`。共 2,304 次事实策略前向，控制回算逐项完全一致。[名义匹配预检](../records/direction_probe-nominal-preflight.json)

| 方向 | 构造 |
| --- | --- |
| 视觉 | 固定同一接收端 ego，从本场 `p` 的控制指向换图 `v` 的控制 |
| 时间打乱 | 对视觉方向的加速度通道和曲率通道分别打乱八个时刻，保留各通道值和范数 |
| 另一场景对的完整方向 | 转移速度、指令、名义曲率和名义轨迹相似的另一对方向，保留其时间结构，仅作全向量范数缩放 |
| 条件协方差 | 独立拟合组中取 48 个本地样本，用实际换图控制差估计 `16×16` 协方差，并作 `0.1` 球形收缩。取一次零均值高斯方向 |
| 趋向条件均值 | 用同一独立拟合邻域的事实控制均值减去接收者事实控制。正向表示收缩到条件均值 |

条件拟合依次使用同一指令、`2.5 m/s` 速度层和固定历史曲率层，再在层内按速度和名义控制取近邻。样本不够时先扩大到相邻速度与曲率层，再在相同指令中选择近邻。换图后方向为零的拟合样本也进入均值和协方差估计。产出记录每场拟合样本、特征残差、回退层、均值和协方差特征值。可增加匹配池、拟合池和最终对数，建议记为新的冻结配置。[条件拟合与落盘](../src/direction_probe.py)

## 如何保持步长可比

每个事实或换图计划通过 `DrivingPolicy.from_features` 单次前向。读取控制层实际输出，并用冻结 `DirectActor.integrate` 在相同设备复算结果。每次逐元素核验，误差超过 `1e-6` 终止。实际扰动使用物理归一化控制 `u=(a/6, (κ−κ历史先验)/0.26)` 的 16 维欧氏范数。保留 `p` 为原点。每条方向的归一化控制位移等于视觉方向，按 `−1, −0.5, +0.5, +1` 采样。如果越过 `tanh` 可达范围，同场五条轴及正负号一起收缩，步长仍相同。若有轴数值退化，保留场景，在该场将所有方向的可恢复增益记为零。

补充面板进一步约束实际轨迹的等幅性。按八步 `x/5`、`y/2` 和包角后的航向弦长 `3 sin(Δyaw/2)` 求位移 RMS。同一场景的每个带符号步长取五条轴实际位移的最小值，在各轴上缩步到这个公共范数。采取原控制曲线的有界积分，并保留两套面板的控制范数、位姿 RMS、路程、转角、速度/曲率、横向加速度及原 actor 的速度和转向裁剪。局部位姿等幅不约束每一项几何统计相同，结果同时检查这些残差。[控制和尺寸实现](../src/direction_probe_geometry.py)

每场 `1+5×4×2=41` 条候选，两套面板共用事实计划 `p`。每个协议都对候选独立评分和逐条官方 singleton 核验。v1 使用 PDMS `score`，v2 使用单阶段 `score_no_ec`，并保留全部分项。每场每轴记录 `max(S(p), S(−1), S(−0.5), S(+0.5), S(+1))−S(p)`、是否零增益、最佳候选 ID，以及每个正负步的相对分数。需要比较视觉轴与四条各自等预算对照，并检查位姿等幅时差值是否保留。汇总的探索性区间同步改变同一 session 的权重，保留同一匹配区组的四个场景，条件拟合样本固定。[同轨逐条评分及汇总](../src/direction_probe_score.py)

## CPU 验收与 DLC 命令

从 `1202-vla-action-head` 执行。正式准备可用单核或少核 CPU，使用 `--device cpu --threads 1` 可保持与名义预检相同的数值。使用 GPU 会遵循当前 `DrivingPolicy` 的 BF16 autocast 并重新绑定抽样后的名义跨对匹配，需用独立输出目录。正式评分建议两个协议各 16–32 个 CPU worker。以下命令没有依赖 TUNE 或 TEST 输入。

```bash
src/direction_probe_run.sh prepare --config config/direction-probe.json \
  --output runtime/direction_probe-full --device cpu --threads 1

src/direction_probe_run.sh score --input runtime/direction_probe-full \
  --output runtime/direction_probe-full-v1 --protocol v1 --workers 32
src/direction_probe_run.sh score --input runtime/direction_probe-full \
  --output runtime/direction_probe-full-v2 --protocol v2 --workers 32

src/direction_probe_run.sh summarize --input runtime/direction_probe-full \
  --v1 runtime/direction_probe-full-v1 --v2 runtime/direction_probe-full-v2 \
  --output records/direction_probe-full
```

硬件配置以 CPU 可见核数为限。两个评分命令可在独立任务或分配足够 CPU 的同一节点并发执行，输出目录不能重复使用。4 个真实 TRAIN 场景的 CPU 验收使用同样五轴、两面板及全候选逐条核验。每个协议 164 条候选全部通过官方 singleton 核验，各分项最大误差均为 0。小样本 v1 和 v2 评分分别约 `1.5` 和 `5.3` 核秒/场。以此粗算，1,024 场合计约 `1.9` CPU 核时，32 核单独跑 v2 的理想计算时间约 `2.8` 分钟。实际墙钟时间还受进程启动、逐场缓存与 CPFS 负载影响。[小样本验收](../records/direction_probe-acceptance/summary.json)
