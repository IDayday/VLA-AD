# AlpaSim 同卡双流回放差异的数值核验

本记录使用固定的两段场景和两种冻结策略。来源为已经完成的正式 shard00 单流、DSW 首次单流、DSW 同卡双流，以及同一 DSW 卡上的第二次单流。GPU 并发门的原始判定已经固定，正式分片沿用每卡一条流。诊断只查 ASL、原输入追踪和运行收据。原生评估文件只检查是否存在，未打开指标或分数。

## 真实动作和状态

下表是 DSW 首次单流与同卡双流的同场、同臂配对。时间以该场起始相机帧为零。应用轨迹来自控制器真正接收的 planned_trajectory_in_rig，EGO 位姿来自逐物理 tick 的车体中心，不使用轨迹采样摘要推测。位置差为同一坐标系下的三维欧氏距离。

| 场景 | 策略 | 首像素差 | 首应用轨迹差 | 首 EGO 物理差 | 应用轨迹最大差 | EGO 全程最大差 | EGO 终点差 |
|---|---|---:|---:|---:|---:|---:|---:|
| cdd9448c | 原生 IL | 2.8 s | 2.8 s | 2.9 s | 12.20 m | 3.54 m | 2.02 m |
| cdd9448c | 直接头 | 2.9 s | 2.9 s | 3.0 s | 18.87 m | 3.47 m | 3.47 m |
| 5d794411 | 原生 IL | 0.9 s | 2.5 s | 2.6 s | 9.26 m | 7.78 m | 7.57 m |
| 5d794411 | 直接头 | 0.6 s | 2.7 s | 2.8 s | 18.68 m | 10.20 m | 10.20 m |

两个 5d794411 首像素差在固定的 2.2 秒预热期内。四份回放的驾驶器回传计划均改变。完整计时接近同一序列，其他演员的对齐位姿在这四次比较中全部精确相等。上表的最后一列对应同一最后时刻。逐行保存了实际计划、四元数角差、真实位置和控制器动态状态。 [前三来源细目](../runtime/alpasim-parallel-numeric-render-probe/complete.json)

## 首个变像素帧来自哪里

四个首差帧的原始 render RPC 已改变，但将请求中的 dynamic_objects 按原 track ID 对齐后，请求逐字节相等。对齐比较保留每个已识别 actor 的起止位姿、相机曝光时刻、相机位姿和内参、输出尺寸和车体 mask。它只用于追溯差异，原来冻结的工程裁定仍按原字节标准。真正的 render 请求内容要到首个不同动作之后的下一物理 tick 才改变。

首差帧的 1920×1080 解码画面分别有约 100.000%、100.000%、92.075%、92.016% 像素发生至少一通道变化。并行 JPEG 字节从约 0.39–0.48 MB 增至 2.07–2.79 MB。首个像素位置都是第 0 行、第 0 列、通道 0，单流为 0，双流按上表顺序分别为 57、57、24、125。该输出在进入策略前已发生实质变化，差异之后会沿控制和闭环反馈传播。现有回放没有随机改变同卡负载与 actor 传输顺序，不能单独确定渲染实现内部的触发机制。

四次比较中，驾驶器第一次真正消费不同图像的决策恰好也是第一条不同计划，分别为索引 6、7、3、5。该决策的时间、随机种子、导航指令、此前送达驾驶器的位姿和动态包均逐值一致。5d794411 的原生 IL 和直接头在这两个决策上还分别具有相同的原始 render RPC 字节，连 actor 发送顺序也一致。同一请求产生的图像分别改变了 1,906,800 和 1,906,906 个解码像素。更早的请求顺序与渲染器内部状态尚未通过受控干预区分。

正式归档单流和 DSW 首次单流的四个均显示完全相同的相机字节、模型轨迹、控制器轨迹、物理状态和比对事件。它们的部分 protobuf 记录仍有差异，出现在可用 mask 目录的枚举和 render 请求 actor 列表顺序。这提供了真实的序列化层差异对照。所有八份现场串、并流比较的相应帧中，没有 driver 提前终止、MPC 失败或 EGO 地面校正失败。两份 cdd9448c 回放在分叉后出现导航记录差异。ASL 未给出可直接使用的碰撞和出界事件判定，因此这里报告观测到的引擎事件字段。 [逐字段回执](../runtime/alpasim-parallel-numeric-render-probe/complete.json)

## 第二次单流

启动前确认卡的 UUID 与原工程门相同，显存只占 2 MiB、没有计算进程。设备、种子、场景顺序、策略、SDK22、渲染、控制器和 CPU 0–5 均复用原配置。首个复跑由宿主送达 SIGTERM，在第一份完整回合之前退出。为保留现有日志并完成真实复跑，后续使用独立项目目录、服务端口 31280 和独立进程会话启动同一个冻结 phase。 [首个复跑](../runtime/alpasim-parallel-dsw-repeat/launch-repeat.json) · [独立会话跟踪](../runtime/alpasim-parallel-dsw-repeat-monitor-v2.json)

第二次运行四回合全部完成，退出码为 0，墙钟 915.12 秒，采样峰值 12,928 MiB。逐场与 DSW 首次单流、正式 DLC 单流均复现真实轨迹和物理状态。两次 DSW 单流的四份相机载荷全量逐字节一致，EGO 最大差和终点差都是 0 米。可复验的原始 protobuf 差仅出现在 render actor 列表顺序，按 track ID 对齐后请求完全一致。16 份回放各有 198 个 MPC 诊断记录，均为零失败，也没有 EGO 地面校正失败或驾驶器提前停止。正式每卡单流的配置按原门继续执行。 [机器回执](../records/alpasim-parallel-numeric.json) · [完整比对及数组索引](../runtime/alpasim-parallel-numeric-final/complete.json) · [重复运行计时](../runtime/alpasim-parallel-dsw-repeat-v2/serial/performance.json)

~~~bash
cd /mnt/workspace/ICML-2027-candidate4/1202-vla-action-head
common=/mnt/workspace/Alpamayo/public/envs/alpasim-common
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$common/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$common/bin/python" -B src/alpasim_parallel_numeric.py \
  --repeat-root runtime/alpasim-parallel-dsw-repeat-v2 \
  --output runtime/alpasim-parallel-numeric-final
~~~
