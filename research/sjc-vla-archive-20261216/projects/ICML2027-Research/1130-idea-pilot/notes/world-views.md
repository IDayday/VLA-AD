# 同一自车状态下的 HUGSIM 原生双世界渲染

## 严格清路和单车

输入来自 196 个严格自然配对库。两个 YAML 只在场景标记和交通列表上不同，清路列表为空，交通列表恰有一辆相同静态重建上的原生 `ConstantPlanner` 车辆。逐从源环境核对障碍物时钟和物理记录，193 对有符合预设筛选规则的较晚姿态。锁定八个不同基础重建，取档案 IL 种子 20261121 的已执行清路轨迹。决策时刻为 2.00–4.50 秒。中心几何排序基于前方车辆距离和横向间距。[严格源库](../inputs/world-pairs/pairs.json) · [八个已锁姿态](../inputs/world-views/manifest.json)

CPU 预检通过全部八例。原生历史自车最后一步的自行车动力学重建与档案值相同，两套独立交通时钟实现的 XY 数值相同，公共前缀离新增车的最小分离间距为 6.66 m。另从原档案逐步组装 Qwen 的原生 `History`，与只取四个真实曝光时刻的实现核对，三相机 12 个图像槽、导航及非视觉输入逐元素相同。[CPU 物理预检](../inputs/world-views/cpu-preflight-000.json)

原 runner 会在正式第一帧前调用两次 reset。官方 `ConstantPlanner` 不检查时间是否重复，每次调用都按 0.25 秒推进。因此 t=0 的保留观察使用第二次交通更新，之后依次照原环境时钟推进。现场渲染使用一个原生 HUGSIM 环境，背景、相机、安装标定和曝光变换均共用。每步沿清路档案直接注入自车位姿和速度，保留同一个路面高度函数和原生导航。两次调用同一原生三相机光栅器，只有给它的动态 Gaussian 变换表分别含车或为空。程序逐步检查真实环境的前景接触、背景接触及路线终止条件，两个世界从共同清路历史出发。

在 (t-1.5,t-1.0,t-0.5,t) 分别输出三相机无损 PNG。每幅核对实际 c2w、原档案清路 PNG 摘要、交通像素支持及 Gaussian 车体的投影范围。可见性沿用自然配对库定义，至少 32 个通道差大于 2 的像素且最大连通块至少 16 个像素。投影范围仅用于定位审计。两次渲染共享一套相机与背景，历史图片会随世界内容变化。

每个原生视觉分支只运行一次 Qwen 贪心前置，保存末层最后有效缓存 token 的 `h_post_block`。从同一语言缓存分别运行 RL 与 IL，默认每世界一个固定种子，同一实际噪声张量供所有世界和两个头使用。输出包括生成文本、原生 50×3 计划、8×2 控制计划、前置/后端来源和耗时、按动作头的实际噪声摘要。CPU 物理交叉在固定 4 秒内跟踪同一计划，先算一次数值控制序列，再放入两个世界。另有原生 HUGSIM 的单物理步交叉验证入口。

## 慢速与快速的时序对照

同一原生 Gaussian 车在 (t) 时的外观、朝向、水平中心位置相同，两侧分别按固定 slow/fast 速度沿同一方向运动。历史和未来位置由当前世界坐标及速度决定。每个姿态由原生 HUGSIM 路面高度函数及 Gaussian 车的原始安装高度恢复完整 3D 变换。程序实际分别光栅化两个世界的当前三相机，三张 RGB 均按字节相同方可进入 Qwen。历史像素差低于预设可见阈值的案例一并运行，作为低可见负对照。可见子集按原生渲染记录单列。这条干预使用真渲染和外设的速度轨迹，可以隔离当前静态外观与运动历史。

每条输入含 `id`、严格库 `pair_id`、`actor_anchor:{xy_m:[x,y],yaw_rad}` 与 `speed_m_s:{slow,fast}`。x/y/yaw 使用 HUGSIM IMU 世界坐标。另给 `decision_step` 或 `base_case_id`，后一项从八例清路库继承决策时刻。给定自车历史时，它必须和对应清路档案逐值一致。若另给 4 Hz `actor_boxes_prefix:{slow,fast}`，每条使用 `[x,y,z,w,l,h,yaw]`，会复核恒速几何并在真实 renderer 中复核 z。速度等不作为 Qwen 数值输入。开发样例已通过 CPU 检查，正式图像须通过独立 GPU 光栅化的验收。[时序接口样例](../inputs/world-motion/development-manifest.json)

正式恒速清单的 195 条案例来自 73 个基础重建，锁定 4,680 个曝光槽。最早的步骤 6 已逐值复核原生历史，四个曝光来自步骤 0、2、4、6。清路单车开发八例与同一批重建的八条 `middle` 速度对照可一一接续。[正式恒速清单](../inputs/world-motion/manifest.json) · [CPU 全量预检](../inputs/world-motion/cpu-preflight-manifest-000.json)

额外的 `history_profile: equal_endpoints` 支持 1.5 秒区间内匀加、减速的配对，两侧互换最初速度并在决策时达到各自原来的终速。两个端点位置共享同一个解析式。渲染验收要求独立生成的首末三相机逐字节一致，并报告两个中间曝光的像素差和可见性。之后继续使用各自恒定终速，未来几何与同锚点、同终速的恒速对照逐值相同。73 例通过 CPU 预检，并在未来 0–4 秒的 17 个时刻逐点核对其恒速父案例。[首末同姿态清单](../inputs/world-motion/equal-endpoints.json) · [CPU 预检](../inputs/world-motion/cpu-preflight-equal-endpoints-000.json)

时序 Qwen 的 `--repeated-current` 在相同驻留模型内增加一个静态输入基线。将三个相机各自的共同当前帧填入本相机的四个视觉槽位，并复用相同的自车历史、导航和动作噪声。仍走原生处理器的十二槽计算路径。实际计时、语言特征和动作分别放入 `REPEATED_CURRENT.json` 和 `VLM_REPEATED_CURRENT.npz`，与 slow/fast 两分支产物按 case ID 连接。

## 单卡冒烟

| 样例 | 输入与动作检查 | 原生渲染 |
| --- | --- | --- |
| p00 清路/单车，t=3.0s | 清路 12 张 RGB 和原生 Qwen 处理后输入摘要全部复现。两分支的末层向量余弦为 0.97595。RL 和 IL 的 4 秒末端差分别为 0.232 m、0.143 m。 | 当前正前方 11,457 个像素通道差大于 2，投影车体框外为 0。两侧相机逐字节相同。环境装载 3.44 s，渲染与核对 5.70 s。 |
| m-36ad 慢速/快速，t=2.5s | 两分支的末层向量余弦为 0.99929，Qwen 贪心文本相同。RL 和 IL 的 4 秒末端差分别为 0.807 m、0.483 m。重复当前帧后，RL 对两侧原生历史的末端差分别为 2.448 m、3.250 m。 | 当前三相机哈希逐字节相同。三个历史正前方曝光分别有 4,045、3,846、3,923 个像素改变，投影联合框外为 0。环境装载 2.17 s，渲染与核对 5.62 s。 |

每个冒烟案例中，两个头和全部视觉分支消费同一实际动作噪声。慢速、快速与重复当前帧均实际经过完整 12 槽处理器。快速分支和重复当前帧的热推理分别用时 2.36 s、2.13 s，含语言和两头动作。Qwen 的 PyTorch 峰值为 13.31 GiB 已分配、13.75 GiB 已保留，卡上 1 秒采样峰值为 14,502 MiB。p00 原生单步骤把两种来源、两种规划头的控制分别传入两个世界，验证同一数值控制的后继自车姿态相同。以上均为链路冒烟。[p00 渲染](../inputs/world-views/rendered/p00-waymo-881121006469_0_200-t12/RENDER.json) · [p00 动作](../inputs/world-views/rendered/p00-waymo-881121006469_0_200-t12/ACTIONS.json) · [m-36ad 渲染](../inputs/world-motion/rendered/m-36ad052f32ae-middle/RENDER.json) · [m-36ad 动作](../inputs/world-motion/rendered/m-36ad052f32ae-middle/ACTIONS.json) · [重复当前帧](../inputs/world-motion/rendered/m-36ad052f32ae-middle/REPEATED_CURRENT.json)

八个清路/单车预检案例的清路 RGB 和原生 Qwen 输入摘要均精确复现。逐条复核两个来源、两个头和两个应用世界的 64 个原生单步输出。相同数值控制在两侧的后继自车姿态完全一致。另复核 32 个原生候选的 4 秒 CPU 跟踪序列。与这八组重建匹配的八个恒速时序案例均通过原生焦点帧哈希检查，生成完整 slow、fast 和重复当前帧的两个规划头动作。[单卡阶段用时](../monitor/world-views/pilot-eight-timing.txt)

## 正式时序面板验收

| 固定清单 | 历史可见 | 历史低可见 | 完成推理 |
| --- | ---: | ---: | ---: |
| 恒速，73 个基础重建 | 194 | 1 | 195/195 |
| 首末同姿态，73 个基础重建 | 73 | 0 | 73/73 |

268 例均通过原生历史物理接触检查及所需端点的三相机字节相等检查。CPU 完整复核全部 6,432 张原生图像的压缩包、804 个末层向量及 1,608 条原生候选轨迹。每例的两个规划头和三个视觉分支实际消费同一噪声，两份向量文件保存的公共噪声也完全一致。唯一的低可见例 `m-a5967aee1a33-far` 原生四曝光中有 14、0、0、0 个像素达到通道差大于 2，保留全部推理。全部 slow/fast 的 Qwen 处理后摘要在本面板都不同。[全量验收](../inputs/world-motion/acceptance.json)

正式主窗口在一个 DSW GPU 上用时 45 分 25 秒。从已完成的八例继续处理，渲染阶段 12 分 43 秒，Qwen 阶段 32 分 42 秒。逐例原生渲染及核对中位时间为 1.84 秒。slow/fast 两分支的 Qwen 合计中位时间为 4.19 秒，重复当前帧为 2.08 秒。最大 PyTorch 保留显存为 13.75 GiB，卡上 5 秒采样峰值为 14,502 MiB。所有案例使用 Qwen-Drive 修订 `28484089a7cc8c335cf5089fb0745cf7c49b6eaa`，具体处理器、动作头、原生渲染器版本及文件摘要留在各案例回执。[主窗口计时](../monitor/world-views/board-timing.txt) · [显存采样](../monitor/world-views/board-gpu.csv)

## 入口与产物

~~~bash
cd /mnt/workspace/ICML2027-Research/1130-idea-pilot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B src/world_view_inputs.py
python -B src/world_view_cross.py preflight
CUDA_VISIBLE_DEVICES= bash src/qwen_run.sh src/world_view_qwen.py verify-archive
python -B src/world_motion_inputs.py --manifest inputs/world-motion/development-manifest.json
~~~

以下命令使用同一张明确分配的 GPU。渲染进程退出后再启动 Qwen 进程。现有入口支持 `--cases` 或按 `--shards`、`--rank` 独立运行单卡分片。

~~~bash
case_id=p00-waymo-881121006469_0_200-t12
bash src/world_view_render.sh render --cases "$case_id"
bash src/qwen_run.sh src/world_view_qwen.py infer --cases "$case_id" --heads rl il
bash src/world_view_render.sh transplant --cases "$case_id"
python -B src/world_view_cross.py cross --cases "$case_id"
~~~

时序对照使用 `bash src/world_motion_render.sh --manifest …` 和 `bash src/qwen_run.sh src/world_motion_qwen.py --manifest …`。重复传入 `--manifest` 可在一个进程处理两套时序清单。渲染器按严格源配对复用同一个背景与动态模型，Qwen 在整个分片中只初始化一次。清路单车产物为 `inputs/world-views/rendered/<case>/`，时序对照为 `inputs/world-motion/rendered/<case>/`。每个文件夹的 `frames.zip` 使用 `<world>/<camera>/<t_us>.png`。 `RENDER.json` 保存几何、逐曝光像素核对和渲染耗时，`ACTIONS.json` 和 `VLM.npz` 保存语言缓存证据、模型动作和共享噪声。 `TRANSPLANT.json` 与 `CPU_CROSS.json` 分别汇总原生单步物理和固定 4 秒的两世界交叉结果。
