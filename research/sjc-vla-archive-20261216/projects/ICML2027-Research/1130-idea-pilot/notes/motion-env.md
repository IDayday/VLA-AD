# HUGSIM 时间证据的原生环境四格验收

从冻结主清单按完整输入的 SHA-256 选择 8 个不同重建，每个数据源 2 个，近、中、远分别 3、2、3 个。选择只使用冻结输入和提前指定的数据源与距离档。每个重建执行慢车／快车 × proceed／yield，目标为 32 个原生环境回合。4 秒主窗口每回合最多 16 个 0.25 秒真实步。6 秒可作为独立执行窗口。[冻结清单](../results/world-motion-env/sample.json) · [CPU 输入验收](../results/world-motion-env/cpu-preflight.json)

## 4 秒原生环境结果

8 个重建、32 个回合全部验收，共 472 个实际 `HUGSimEnv.step`。8 个回合因前景接触结束。背景和参考路线均未造成终止，也未在这个面板中遮蔽前景结局。接触步、停止条件、奖励、路程及路线进度与独立 CPU 复算逐步一致。焦点三视角 RGB、自车和物体几何在每个重建的四臂间逐值相同。同一动作在慢车和快车世界的共同执行步中，自车运动逐值相同。8 组静态碰撞点集与读取同一场景权重产生的 CPU 点集逐点一致。[原生验收](../results/world-motion-env/acceptance-4s.json) · [复核汇总](../results/world-motion-env/controlled-summary-4s.json)

| 世界 | 动作 | 前景接触 | 平均实际路程 |
| --- | --- | ---: | ---: |
| 慢车 | proceed | 5 / 8 | 18.79 m |
| 快车 | proceed | 1 / 8 | 25.55 m |
| 慢车 | yield | 2 / 8 | 14.38 m |
| 快车 | yield | 0 / 8 | 14.46 m |

比较 CPU 与原生结果，横平面物体坐标的最大误差为 2.67×10⁻⁵ m，高度最大误差为 9.16×10⁻⁵ m，分离轴余量最大误差为 2.64×10⁻⁵ m。路程最大绝对误差为 0 m。表中的路程计算到真实回合停止或 4 秒边界。该小面板用于核验原生执行和简化物理口径的一致性。

## 环境注入

- 每个重建加载实际 HUGSIM 高斯静态场景、固定相机和该重建的唯一车模。对已录前缀恢复自车状态，核对环境的时间、速度、加速度、导航、相机位姿和碰撞条件。
- 每个回合恢复完全相同的自车焦点状态和时间。车模尺寸和世界坐标锚点都从同一份冻结输入读取。原生规划器的 `stats` 按 `[a, b, height, yaw, speed]` 注入，其中 `(a,b)=(-y_world,x_world)`。航向沿用 HUGSIM 自身的轴定义。将当前车辆高斯位姿写入渲染状态，焦点渲染耗用零个规划器推进步。随后由原生 `env.step` 驱动真实的 `ConstantPlanner`，每步推进一次。这样原生 runner 在加载期可能执行的两次 reset 不会偏移锁定焦点。
- 数值完全相同的动作控制发送给两速度世界。记录原生 `env.step` 内的前景与背景碰撞返回值、结束标记、奖励、路线进度与偏离、每步真实自车和车辆的世界框、渲染画面摘要。原生环境满足终止条件时结束该回合，CPU 未截断的前景对照仅作为参考。
- 对实际执行的每一步，在 CPU 上重新计算自行车积分、恒速车辆位置和高度、几何接触、路线与背景。环境裁出的背景碰撞点与 CPU 直接解码场景权重得到的点集逐元素比较，保留环境生成的地面及场景 PLY 摘要。保留两世界相同动作在公共观察步的自车运动逐步一致性。

## 执行与后续策略接口

```bash
CUDA_VISIBLE_DEVICES='' python -B src/world_motion_env_inputs.py preflight
CUDA_VISIBLE_DEVICES='' bash src/world_motion_env_run.sh plan
CUDA_VISIBLE_DEVICES=<assigned> bash src/world_motion_env_run.sh run --seconds 4
bash src/world_motion_env_run.sh assemble --seconds 4
```

可用 `--cases` 选择冻结的冒烟子集，用 `--shards` 与 `--rank` 分片执行。6 秒执行写独立回执。运行须由主线程分配设备。预检通过代表已核对场景、注入数值和动作合法性。屏蔽设备时，原生渲染依赖 tiny-cuda-nn 在导入时报告无法确定计算能力。真实步的验收来自获配设备后的原生回执。[CPU 渲染依赖日志](../results/world-motion-env/cpu-native-import.log)

`run_arm(env, case, world, control_policy, steps, cadence_steps)` 支持每 0.25 或 0.5 秒重新决策。策略回调收到相对步序号、三视角 RGB 和公开自车字段，并返回纵向加速度和转向速度。固定四格模式直接传入冻结控制序列。[运行入口](../src/world_motion_env_run.py)

## 原生重规划验收入口

重规划面板独立冻结 4 个 fold 4 重建，四个数据源各一个。每个重建对 `static/history/threshold/random` 四种协议分别运行两速度世界，共 32 臂。每个未提前终止的原生回合执行 16 个 4 Hz 物理步和 8 次 2 Hz 策略调用。每次调用用当前速度生成所选菜单动作的两步控制，第二个 4 Hz 控制沿用同一次决策。[重规划清单](../results/world-motion-env/replan/sample.json)

- 策略 `reset(case, world, initial_rgb_history)` 获得截至焦点的完整公开自车历史、当前世界四次曝光、前视相机公开内参以及不可识别速度的世界 token。两世界共享同一场景 token，供固定配额的随机日程使用。四次曝光间隔 0.5 秒。随后 `decision(step, rgb, ego)` 获得当前三视角实际 RGB、公开自车状态以及 `history_4hz` 最近 7 个 0.25 秒状态，偶数和奇数物理步都进入自车历史。控制器读取 `action`、`history_called` 与可选 `cache_hit`。
- 模型可选实现 `bind_cache(cache)`，使用模型核验标识、解码参数、种子、完整 RGB 与自车时序及额外模型输入计算只读缓存键。运行记录区分请求历史分支的次数和命中共享缓存的次数。真实提前结束会减少可执行决策与历史调用，保留逐回合原始数。
- CPU 回调核验覆盖四个重建、每个 8 个决策时刻、完整 4 Hz 自车拼接、策略回调接口和缓存隔离。另用真实归档的两段三相机历史、CPU 检测器和临时常数模型核验正式静态策略的进程间调用。相同首帧与自车历史给出了相同的输入摘要和动作。[CPU 回调验收](../results/world-motion-env/replan/cpu-callback-check.json) · [静态策略 RPC 验收](../results/world-motion-env/replan/mock-policy/cpu-static-rpc.json)

```bash
CUDA_VISIBLE_DEVICES='' bash src/world_motion_env_replan.sh plan
CUDA_VISIBLE_DEVICES=<assigned> bash src/world_motion_env_replan.sh run --bundle <frozen_bundle>
```

## 4 秒原生重规划结果

4 个冻结留出重建的 32 个回合全部验收，共 442 个原生物理步。全部控制与对应的二步菜单一致，未提前终止的门控和随机回合均实际使用 4/8 个历史调用。两世界的随机日程在共同执行窗口一致。静态策略在焦点图像和自车状态完全相同时给出相同初始动作。唯一的新模型输入与种子组合共 59 个，另有 53 次历史请求命中同输入缓存。缓存命中受执行顺序和不同协议轨迹重合影响。[验收回执](../results/world-motion-env/replan/acceptance.json) · [逐步核验](../results/world-motion-env/replan/validated-native.json)

| 策略 | 前景接触 | 实际决策次数 | 历史调用 | 历史缓存命中 | 实际总路程 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 静态 | 2 / 8 | 56 | 0 | 0 | 146.54 m |
| 始终用历史 | 3 / 8 | 55 | 55 | 0 | 150.16 m |
| 校准阈值 | 2 / 8 | 55 | 29 | 29 | 148.43 m |
| 同预算随机 | 2 / 8 | 55 | 28 | 24 | 146.37 m |

实际总路程累计到四秒或原生环境先结束的时刻。该面板验证真实闭环数据流、计时、预算和重规划可执行性，策略差异仅覆盖这四个重建。
