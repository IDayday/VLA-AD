# nuPlan 独立评估协议

## 输入和目标

- 使用 Motional nuPlan devkit v1.2 `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`。原始实体目录有 13,319 个 trainval DB（1,343 个录制前缀）和 1,349 个 test DB（132 个录制前缀）。四城市使用官方地图 GPKG。录制前缀按日期时间和车辆编号组合，源 DB 是该录制的子段。[官方 devkit](https://github.com/motional/nuplan-devkit/tree/nuplan-devkit-v1.2)
- 主要独立名单使用完整前缀剔除本地 NAVSIM mini、trainval 和 test 三目录中的 217 个录制，候选池剩 840 个 DB、86 个录制。从初态实车几何提前锁定四城各 6 个窗口，每录制 1 个，同城起点至少相距 75 米。选择时要求同向前车、初始至少 4 个车辆、足够的原始时间覆盖。该距离约束约束窗口起点，允许完整路线后来相交。影像原始归档和 Hugging Face 核对共覆盖 46 个已有 NAVSIM 录制前缀，24 个独立录制没有相机配对。 [测试名单](../inputs/engine-test24-sealed.json) · [输入逐项核对](../results/engine-input-audit.json) · [影像归档核对](../results/native/archive-audit.json)
- 机制压力名单有五个不同道路位置与录制，场景选择额外要求中间至少有另一辆真实同向车。`d1bf2624a83a566f` 已用于实现调试和顺序交换计时，余下四个保留为封存压力板。质控失败保留实际错误和分母。 [压力板](../inputs/engine-stress-heldout.json)
- 独立24场的七条预先指定候选包含四条以真实专家行驶几何为路径参考的数值控制，以及三条官方规划器输出。四控制为保持初速、+1.3 m/s² 加速、−2.0 m/s² 制动、平滑左微移 1.5 米。三条官方轨迹在真实初态调用 `SimplePlanner`、`LogFuturePlanner` 及 `IDMPlanner`，取初拍输出后在六世界共享该数值轨迹。`LogFuturePlanner` 使用记录中的未来自车状态，属于特权参考。单独重规划诊断在每拍调用 `IDMPlanner`。
- 四个有真实测试相机的开发窗口使用每窗 10 条 Qwen 原生候选。0.5 秒栅格的前 4 秒原生提交作为共同口径。后轴局部坐标转换为地图坐标。官方 LQR 临近终点仍需要追踪参考，末两个已提交点定义 4.0 秒后的恒速切线延拓，最多延拓至 5.2 秒，评分止于 4.0 秒。另一份冻结输入保留原生模型 5 秒、10 Hz 栅格。 [视觉开发名单](../inputs/native/nuplan-camera-smoke-scenarios.json) · [源输出](../results/native/nuplan-smoke/infer) · [4秒提交](../inputs/engine-vision-official-all.jsonl)

## 仿真接口和终点条件

固定数值轨迹由官方双阶段 LQR 与运动学自行车模型跟踪。每个世界通过官方 `Simulation` 重新初始化，按约 0.1 秒物理时钟执行。补足时间控制器的终止索引，完整包含起点与实际末拍。六个世界只替换选定真实前车的外生运动，从同一初始框、速度和记录的行驶路径出发。约 1 秒后对比保持、−0.7、−1.5、−3.5 和 +1.5 m/s²，再加约 2 秒后 −3.5 m/s²。刹停后不倒车。脚本移动到记录路径末尾时沿终点切线继续。研究对象是这组可重放的交通干预。

闭环反应模式由官方 IDM 驱动其他车辆，行人、锥、施工牌、护栏和通用物体重放真实轨迹。指定前车走 open-loop 观测入口，其占据框会影响相邻车，原版 IDM 对此类目标采用零投影速度。闭环重放模式的所有其他可用轨迹来自日志。固定模式下输入控制轨迹与实际 LQR 自车轨迹逐拍共享，区别来自交通。伴随路况重规划诊断中的自车轨迹允许变化。无影像渲染和模型解码进入计时。[官方闭环配置](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/docs/competition.md)

整窗通过位为每拍无任意实体接触，同时通过官方可行驶区合规和至少 0.2 的专家路线进度比。接触计首拍与末拍，并区分前景、静态和其他动态。仿真碰撞后继续按控制执行，接触记入整窗，形成一个合取二值目标。相较官方总分，该目标聚焦可定位的接触与路线指标。[官方指标](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/docs/metrics_description.md)

## 保证、拒答和成本

1. 显式重放轨迹可由预计算的官方自车跟踪、公开 HDMap 和各实体时空框直接评分。静态物体与已知前车的接触、路线失败同样可以率先排除反应式目标。一个圆盘上界保护可证明无其他接触的特殊情形。任何初态可能触发上游路径续接或终点重锚时，圆盘证明拒答。上游重锚有可复核的实际反例。 [反例程序](interface-route-endpoint.py) · [反例输出](../results/interface-route-endpoint.json)
2. IDM 反应式剩余位可能受其他车辆路径改变影响。同动作共享背景的无条件策略作为对照，比较其错误。真实同控制路径改变见 `1a1a559267eb5df8`。将反应式未来看成公开已知时，纯几何读取计时要与生产这份未来的原生成本分账。 [原生案例](../results/engine-smoke3/1a1a559267eb5df8.json)
3. 较简洁的守卫从真实运行的源世界记录每拍每辆 IDM 车的走廊查询、候选形状和最近对象，验证前景改变后所有关键读取保持。改变活跃前景、引入可竞争的最近对象、背景最近可能平局则回退到真实原生执行。全状态接口允许读取丰富的 trace，因此该方法属于程序与几何可读的接口。仅有整窗位的外部接口无法直接使用。
4. 精确数值守卫逐拍核对 active radius 后的参与者集合，以及每个原生 IDM 更新读到的相对距离、投影速度和后车长参数。在该顺序下比较同一动作内共享与共享其他已实际观察的动作。当输入状态一致且相同数值导致相同原生更新时，后续背景状态可按时间归纳共享。目标自车的静态关口、路线、受控前车接触以及对共享背景的接触均用目标位置重新计算。未经证实的动作调用原生，事后与逐拍真实几何复核。 [证书实现](../src/acquisition_trace.py)
5. 强对照包含完整反应式计算、固定自车与初态缓存、已知几何优先预筛、包围盒空间宽筛与精确相交、以及精确输入公共前缀逐步缓存。空间宽筛限定最近候选树，有近邻平局时回退到原生完整树。逐步缓存只复用实值 ego、前景和此前缓存键逐拍相同的前缀。各版本独立实际执行。守卫用源追踪和几何检查的成本换取有条件的整窗省算，即使改变前景程序也可能复用惰性背景。前缀缓存节省干预开始前的步，且与守卫的假设和收益范围不同。 [实际对照程序](../src/engine_acquire.py)

策略计时单列初始化、前车脚本、一次自车跟踪、路线、已知背景与前景几何、丰富轨迹记录、守卫读取和判别、第一次原生源查询、拒答原生回退与转移几何评分。两次相反方法顺序用于减弱缓存和系统热身影响。仅在明确注明使用已展开结果时报告推算时间，实际策略运行给墙钟。开发已开封窗口、原图开发窗口与独立24场分别聚合。固定轨迹和每拍重规划分别报告。

## 执行与复核

```bash
bash src/engine_campaign.sh main 0 2 8
bash src/engine_campaign.sh main 1 2 8
bash src/engine_campaign.sh stress 0 1 4
bash src/engine_campaign.sh vision 0 1 4
python -B src/engine_compare.py --results results/engine-formal-main-0-of-2 results/engine-formal-main-1-of-2 --output results/engine-formal-main-summary.json
```

主板每分片12个录制，建议配8 CPU、16 GiB，压力板4 CPU、8 GiB。CLI 使用包内 Python 依赖、只读 SQLite、项目内部地图锁；需 x86_64 Linux Python 3.12 和相同 `/mnt/data` 挂载。每窗单独维护回执、输入哈希、执行代码哈希、运行选项和 gzip 轨迹。重复执行只接续同哈希、同协议的缺项。范围与输入审计在目标结果前固定。 [批量入口](../src/engine_campaign.sh) · [执行器](../src/engine_nuplan.py)

同输入实际策略比较入口如下。每窗依固定编号交换运行顺序，按录制聚合墙钟与误差。穷举的目标轨迹只在策略已经完成后用于轨迹对齐和等价组上界。上界将公开几何已决的格移除，再按真实背景历史逐动作或跨动作合并。完整普通输入重复另计，不将前缀重合记作完整重复。

```bash
bash src/engine_campaign.sh policy-main 0 2 8
bash src/engine_campaign.sh policy-main 1 2 8
bash src/engine_campaign.sh policy-stress 0 1 4
python -B src/engine_policy_summary.py --results results/engine-formal-policy-main-0-of-2 results/engine-formal-policy-main-1-of-2 --output results/engine-policy-main-summary.json
```

开发计时与原生轨迹证据单列于 [开发实证](engine-development-evidence.md)。

前车输入审计使用官方可行驶区几何覆盖中心点。主板 144 个预定世界中 35 个需要在记录末点之后沿切线延拓，4 个世界至少一拍前车中心超出可行驶区，分布在 2 个场景。压力和相机开发板合计 48 个预定世界，中心均在可行驶区。主板完整口径继续保留全部预定格，原生有效性另外携带此输入标记。该核查在打开独立目标前完成。[前车脚本审计](../results/engine-leader-input-audit.json)

复建 Python 依赖时使用 [实测版本清单](../env/engine-requirements.txt)，安装到项目 `env/engine-deps`。官方源目录使用 `nuplan-devkit-v1.2` 标签和上文提交。地图根目录只在项目放置版本 JSON 和四城市数据目录的软链接，官方 `.maplocks` 写入该项目根。已存在环境通过 `src/engine_env.sh` 直接运行。
