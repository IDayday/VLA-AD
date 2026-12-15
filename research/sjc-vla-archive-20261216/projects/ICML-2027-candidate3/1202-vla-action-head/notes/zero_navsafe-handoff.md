# NavSafe-∞ v0.2.0 零样本交接

官方 280 场景的数据齐备。适配器用真实 NAVTRAIN 输入验证了官方 ReCogDrive-2B-IL 的路径，并在两套策略上得到逐比特相同的 VLM 前缀。正式闭环还需要我方可用的 NVIDIA NRE 26.04 渲染端。当前 DSW 和已绑定的 16 卡节点均只有 PPU 证据，现有其他项目的 PPU 渲染组件不能支撑官方协议的对比结论。

| 证据 | 结果 | 来源 |
| :--- | :---: | :--- |
| 官方数据 | 280 场景，105 个来源 log，6,687 个文件，共 425,496,310,014 字节 | [清单核查](../evidence/zero_navsafe/static.json) |
| 官方 ReCogDrive-2B-IL | DS 49.77 ± 0.76，SR 31.07 ± 0.94%，种子 0、1、1024 | [公开结果](https://navsafe-vail.github.io/#leaderboard) |
| 师兄 11 月 PPU 工程记录 | DS 47.68，82/280 成功。单种子、实验性渲染，18 场景可见性无验证 | [历史结果及摘要指纹](../evidence/zero_navsafe/static.json) |
| 官方适配器与共同 VLM 前缀 | NAVTRAIN 相机数据转换逐像素相同，原版 IL 与共同前缀实现的轨迹最大绝对差为 0 | [官方适配器 fixture](../evidence/zero_navsafe/navtrain-official-adapter.json) |
| 同种子重放 | 两臂各自轨迹逐元素复现。该热样本 IL 约 464 ms，新头约 398 ms，均含 VLM | [DSW 单样本记录](../evidence/zero_navsafe/navtrain-fixture.json) |
| 策略子进程 | 同一个 NAVTRAIN fixture 通过官方 VLA JSON 子进程接口，两个策略返回值与进程内调用逐元素一致 | [子进程 fixture](../evidence/zero_navsafe/navtrain-policy-subprocess.json) |
| 我方运行环境 | DSW 有单 PPU，公开评测模块与 gRPC 客户端导入通过。现有自有池 76 份设备回执只显示 PPU-ZW810E，当次 Pod 只读命令未启动 | [环境快照](../evidence/zero_navsafe/static.json) · [评测模块](../evidence/zero_navsafe/dsw-evaluator-runtime.json) · [池内回执](../evidence/zero_navsafe/pool-renderer-inventory.json) · [连接结果](../evidence/zero_navsafe/own-dlc-access.json) |

团队盘的 NavSafe 场景与 NAVSIM TRAIN 及 TUNE 的精确 token 和来源 log 重叠均为 0。与 NAVTEST 共有 175 个精确 token 和 104 个来源 log。零样本结论依赖 NAVTEST 与 NavSafe 均未参与模型筛选，使用 TRAIN/TUNE 的冻结决策后才能启动目标域。公开成绩用于说明协议级参照，正式比较使用同批次、同种子、同渲染器的匹配 IL 重跑。

## 观测与协议

两臂共同读取官方当前 `CAM_F0`、四个历史及当前位姿、当前速度和加速度、官方路由器发出的离散导航指令。遵循原版 1920×1120 的底部裁剪和 BGR→RGB。四个位姿按官方 2 Hz 历史转为当前自车坐标，按原版处理首帧的历史补齐。第四槽在提示中为 UNKNOWN，在共享动态输入中保持原 one-hot。IL 使用发布权重的 347 个张量及原 DDIM 采样，保留原 `get_action` 默认参数。新头把 0.1 s 网格中的 0.5、1.0、…、4.0 s 命令交给同一适配器。该适配器统一把前向、左向的命令转成官方控制器接收的左向、前向，航向保持相对当前车身。

官方 `v0.2.0` Git commit 为 `84dbc86e48b47461703e41d4eb91da926deb25e4`。本任务包有逐 blob 对照过的 651 个正式 `navsafe` 文件。启动入口直接调用官方 `run_bundle_eval.sh`、场景 recipe 和打分器，实验控制器是 LQR，仿真为 10 Hz，重规划为 2 Hz，开头 replay 8 帧，120 s 上限和碰撞终止，渲染保持全分辨率。指标从官方 `navsafe_metrics.json` 读取 DS 和 SR，逐种子报告分母和排除原因。 [官方协议及评分说明](https://github.com/VAIL-UCLA/NavSafe-infty/blob/v0.2.0/docs/navsafe_eval.md)

## 渲染端与估算

官方服务器需运行 NRE `26.04`、启用 `--enable-editing-actors` 和 `--enable-harmonizer`，缓存 `harmonizer_nontemporal.pt`。该服务必须能看到团队数据的 `/mnt/data/NavSafe` 原绝对路径，支持读取 actor assets、gait bank 及 280 个 bundle 的 USDZ。用自有机器或经授权的 renderer 资源。正式 16 路运行每路使用独立的 gRPC 端点，避免并行 actor edits 改动同一渲染场景。每回合以官方 gRPC 查询校验必需 scene ID；每对策略比较首轮图像、历史、车辆状态及 VLM 前缀的哈希。支持服务预加载全量场景，或由服务方提供每个 endpoint 自己的启动及切场命令。现有节点的只读尝试因本机 bridge 配置与现有配置冲突而未派发，节点团队数据实际可读性仍需在 gate 验证。

按官方脚本粗估的单回合 10 分钟，1,680 个回合均摊 16 路约 17.5 小时。若每回合额外冷启 3 分钟，约 22.75 小时。师兄两台 PPU 的不同协议合计 280 个 IL 回合，中位 198.7 s、P90 546.3 s、最大 848.5 s，合计 21.65 lane 小时。仅用实际 16 路 gate 的墙钟、I/O、失败率和显存估正式排期。 [官方启动脚本](https://github.com/VAIL-UCLA/NavSafe-infty/blob/v0.2.0/navsafe/benchmark/eval/run_full_benchmark.sh)

## 启动

下面命令在任务包根目录运行。模型配置支持封存的 public、transport、clean JSON 和 `zero_hug` 的旧配置。旧配置字段包括 `checkpoint`、`cells`、`tracking_table`、`decision`，可选 `head`、`state_key` 和 `name`。统一接口以实际间隔为准提交八个半秒位姿。封板文件同时绑定官方评测代码、场景集、模型和公开 IL 权重。

```bash
python -B src/zero_navsafe_protocol.py freeze \
  --model /absolute/frozen-model.json \
  --output "$PWD/cache/zero_navsafe-formal/plan.json"
```

外部渲染器登记格式如下。单卡文件提供一条 endpoint，gate 和 full 使用同一份 16 条 endpoint 文件。默认服务器已服务全量 USDZ。若使用切场部署，每条 endpoint 增加可执行的 `prepare_command` 参数数组，入口在每回合传入 `ZERO_NAVSAFE_SCENARIO`、`ZERO_NAVSAFE_BUNDLE`、`ZERO_NAVSAFE_RENDER_HOST`、`ZERO_NAVSAFE_RENDER_PORT`，随后校验场景 ID。直接在授权节点以 Docker 运行官方渲染器时，登记 `mode: "docker"`，仅使用独占的回环地址端口和 renderer GPU，Docker 分支由原版脚本管理。配置和日志都落当前任务包。

```json
{
  "backend": "official_nurec_grpc",
  "mode": "existing",
  "nre_release": "26.04",
  "dataset_revision": "6d9abd26e1d2e35e363d8d0d539984908e000d1a",
  "dataset_absolute_root": "/mnt/data/NavSafe",
  "harmonizer": "harmonizer_nontemporal.pt",
  "editing_actors": true,
  "endpoints": [
    {"host": "your-owned-renderer", "port": 8080}
  ]
}
```

`--eval-python` 是官方评测侧解释器，`--actor-python` 是支持该 ReCogDrive 的 VLM 解释器。可重复传入 `--eval-overlay` 加入评测侧依赖。NVIDIA gRPC 客户端需要官方生成代码兼容的 protobuf 5.29+ 与 grpcio 1.71.2+。本任务包的 `cache/zero_navsafe-deps` 提供了 py123d 0.5.1 和 protobuf 5.29.6 的本地 overlay，DSW 静态导入还复用了我方 Alpamayo 与 ReCogDrive 的解释器依赖。正式运行需在评测节点验证实际环境。清单与 gate 配置和正式计算保持相同，恢复时重复同一命令即可复用已完成的配对。

```bash
plan="$PWD/cache/zero_navsafe-formal/plan.json"
python -B src/zero_navsafe_run.py run --runner dsw --scope single --devices 0 \
  --plan "$plan" --renderer /absolute/renderer-one.json \
  --eval-python /absolute/navsafe-eval/bin/python --actor-python /absolute/vlm/bin/python \
  --output "$PWD/cache/zero_navsafe-formal/single"

cards=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
python -B src/zero_navsafe_run.py run --runner dlc --scope gate --devices "$cards" \
  --node "$HOSTNAME" --plan "$plan" --renderer /absolute/renderers-16.json \
  --eval-python /absolute/navsafe-eval/bin/python --actor-python /absolute/vlm/bin/python \
  --output "$PWD/cache/zero_navsafe-formal/gate"

python -B src/zero_navsafe_run.py run --runner dlc --scope full --devices "$cards" \
  --node "$HOSTNAME" --plan "$plan" --renderer /absolute/renderers-16.json \
  --eval-python /absolute/navsafe-eval/bin/python --actor-python /absolute/vlm/bin/python \
  --gate "$PWD/cache/zero_navsafe-formal/gate/VERIFIED.json" \
  --output "$PWD/cache/zero_navsafe-formal/full"
```

官方 recipe 解析得到 62 个带编辑场景和 218 个日志场景，62 个编辑场景均指定 8 帧预热。16 路 gate 每路测试一个带编辑场景，第一路额外测试一个日志场景，共 17 对、34 回合。每个编辑回合查验官方渲染日志的插入或替换记录。全量为 840 个配对、1,680 回合，每条 lane 有 52 或 53 个配对。正式汇总前重算回合文件 SHA256、核对完整场景×种子笛卡尔积，并以样本标准差汇总三个种子。已完成的 `PAIR.json` 可核对两臂相同的首观测与各自终止回执。 [官方 recipe 清单](../evidence/zero_navsafe/recipe-audit.json) · [16 路 gate 清单](../evidence/zero_navsafe/gate-layout-16.json) · [全量清单](../evidence/zero_navsafe/layout-16.json)

本轮实际证据仅含团队数据清单、官方代码和 NAVTRAIN fixture。没有模型封板文件或目标域运行产物。
