# SimScale 源 A 的偏移初态与原生缓存核对

源 A 冻结的 2,048 个父场来自 85 个录制，对应的 2,048 个 recovery v1.0-0 偏移日志全部可读。抽查的 16 条日志与相应偏移初态逐一核对帧键、时间戳和自车平移。四个地图区域的本地 `map.gpkg` 均可定位。偏移原始帧含交通灯状态、路由道路块，以及自车及交通参与者的边框、速度和轨迹标识。[源 A 清单](../runtime/edge-source-recovery/rosters/fit-accepted.json) · [逐项只读核查](../runtime/edge-source-recovery/simscale-native-cache-audit.json)

| 核查项 | 命中 |
| --- | ---: |
| 原父键在既有 NAVSIM TRAIN 原生绑定中 | 2,048／2,048 |
| 偏移帧键在 TRAIN、TUNE、TEST、NavHard 任一既有绑定中 | 0／2,048 |
| 偏移记录的精确日志名及帧键在既有原生 v1、v2、NavHard 缓存目录中 | 各 0／2,048 |
| PDM 家族同名元数据文件 | 1,934／2,048 |
| 抽查同名 PDM 文件的自车位置和航向与 recovery 实际相同 | 6／15 |

本地解包资产的两个相关族分别有 44,866 和 65,026 个原始场景 `.pkl`，未发现同目录的原生 `metric_cache.pkl` 产品。现有原始地图与交通状态可用于独立构建偏移初态缓存。要做规定的小面板，仍需把精确偏移自车状态、同帧交通和已复核地图按原生 v2 `MetricCache` 入口重新构建，并对缓存内自车初态与绝对时钟作一致性验收。源日志与父场回报没有被代入评分，本轮保留已登记的恢复头原生评测优先级。[地图定位与缓存路径计数](../runtime/edge-source-recovery/simscale-native-cache-audit.json)
