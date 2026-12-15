# WorldEngine · NR 评测和决策采集

[实验报告](../doc/work-output/1215-worldengine-throughput/report.html) · [实验范围](PLAN.md) · [上游团队设施](/mnt/data/WorldEngine/README.md)

当前为 TRACE 任务版。使用正式 GA1 E10、GA2 E10、GA2-EC E9 及真武 PPU 环境。团队版 WorldEngine 和数据原件均只读。命令从任务根目录运行，路径相对这个目录解析。长任务由公共计算池分配设备。按调用进程可见设备的局部编号传入卡号。

## 批量造数据建议

当前 `mine` 已使用二阶段的视觉特征复用、相机渲染加速和节点级地图预加载。16 卡使用每卡 4 条独立仿真、1 个渲染进程、2 个相同驾驶模型副本、节点 48 个 CPU 评分进程。以下命令供已获分配的 16 卡计算池任务使用。清单和阈值为验收示例。

```bash
code/env code/node.py mine manifests/navtrain-16x8.txt runs/my-collection \
  --devices "$(seq -s, 0 15)" --lanes 4 --renderers 1 --replicas 2 --cpu 48 \
  --model ga2-ec --version 2 --steps 8 --seed 20261122 --threshold 0.8
```

同机同清单 1,024 次决策的运行段从 65.73 秒降至 43.01 秒，含启停从 134.45 秒降至 106.96 秒。采集推荐配置适用于当前真武环境和 GA2-EC 短测。二阶段的单卡热测 8 路比 4 路快约 6%，尚未做 16 卡 8 路验收。详见[配对回执](tuning/checks/we1215-mine-prefork-04.json)。

地图由独立的 CPU 进程在模型启动时预读，依赖本机 Linux 的 forkserver 和抽象域套接字。进程间只共享地图起始数据，历史、评分器状态和计划随任务独立。视觉复用只对随包 GA 适配器的采集模式开启。

首版输出按原代码签名恢复。需要续跑首版任务时，用 `tuning/baseline/code/env` 执行 `tuning/baseline/code/node.py`，脚本、清单和输出目录均传绝对路径。新任务请使用新的输出目录。

## 两个入口

```bash
cd /mnt/workspace/TRACE/1215-worldengine-throughput

# 原生 8 步 NR 闭环，2 个测试起点
code/env code/node.py eval manifests/navtest-2x1.txt runs/my-eval \
  --model ga2-ec --devices 0 --lanes 2 --renderers 2 --replicas 2

# 同一世界的 8 个训练起点，每步 V2 评分，0.8 仅示范筛选
code/env code/node.py mine manifests/navtrain-1x8.txt runs/my-mine \
  --model ga2-ec --version 2 --threshold 0.8 --steps 8 \
  --devices 0 --lanes 4 --replicas 2 --cpu 2
```

每行一个不重复的已安装场景 token。评测在全节点逐个取起点。采集只接收官方 NAVTRAIN 训练成员，以重建单元为领取单位。卡内同一世界按空闲路数补起点，整组收尾才换世界。一个单元只给一张卡。并发数与副本数分开设置。16 卡用 `--devices "$(seq -s, 0 15)"`，CPU 评分进程数是节点总数。每次只选一个协议。筛选规则为 0～1 总分严格小于阈值，主种子默认 20261122，可通过 `--seed` 指定。

| 选项 | 含义 |
|---|---|
| `--model ga1 / ga2 / ga2-ec` | 从正式选模回执加载并验证权重。可配任一评分器 |
| `--version 1 / 2` | PDMS 或单阶段 ePDMS。同回合连续计算 EC，缺前一帧时按原规则撤去 EC 的权重 |
| `--lanes` | 单卡独立仿真数。逗号分隔的多个值仅供同一清单依次扫参 |
| `--replicas` | 每卡常驻模型副本数，同一路固定使用一个副本 |
| `--renderers` | 每卡渲染服务数。采集固定为 1，评测可设多路 |
| `--save CAM_F0,CAM_L0,CAM_R0,CAM_L2,CAM_R2` | 默认保留驾驶所需视角。缩减后不足以复现需要更多相机输入的模型 |
| `--all-cameras` | 渲染全部八路，仍只保存所选视角。默认只渲染驾驶及导出视角的并集 |
| `--driver / --python` | 驾驶插件文件及专用解释器或包装脚本。传绝对路径 |

驾驶模块公开 `Driver(model, seed)`，提供 `cameras`、可序列化的 `info`、`reset(session)`、`plan(session, history)`。内置适配见 [ga_driver.py](code/ga_driver.py)。每次传四帧，包含时间戳、JPEG 字节、相机内参、实际后轴位姿、速度加速度、导航指令。返回有限的 8×3 后轴局部轨迹，每 0.5 秒一个点，前、左、相对航向。仿真每次执行 0.5 秒。每条历史按会话隔离。GA 从 CAM_F0 按标定裁出第六路长焦。V2 评分的 EC 与 GA2-EC 选轨是两个独立计算。

## 样本和复核

每次运行在输出目录下生成 `00-lanesN/config.json`、逐起点 `accepted.json` 和 `summary.json`。仅命中筛选的起点有 `samples.zip`。归档以图像 SHA-256 为键，回合内相同图只存一份。不要把原始元数据里的日志相机路径拿去训练，实际闭环图像由读取器直接返回。只读可信任务自身产生的 pickle。

```bash
run=runs/my-mine/00-lanes4
code/env ops/samples.py index "$run" > runs/my-index.jsonl
code/env ops/samples.py rescore "$run/099625c7410d5f29/samples.zip"
code/env - "$run" <<'PY'
from store import load
from pathlib import Path
import sys
for archive in Path(sys.argv[1]).glob('*/samples.zip'):
    for sample in load(archive):
        history = sample['history']
        print(sample['id'], history[-1]['timestamp'], sample['metrics']['score'])
PY
```

上面的复评分命令需选择实际命中的归档。每个样本含模型可见历史、当时的预测、评分分项和单列的特权上下文。后者含标定、地图名称、路线、灯态、参与者、实际历史及 NR 未来交通。未来交通在固定参考系表达，未来自车字段只作坐标变换，不含专家标签。重算使用团队地图和对应版本代码，无须再渲染。历史选轨依赖完整前序时，单个孤立样本不等于一段可恢复的仿真。不要把模型的低分计划当作专家答案。

采集需要足够长的未来数据。设驾驶 N 步，V1 要求场景 `max_steps >= N + 9`，V2 要求 `max_steps >= N + 7`。不足直接拒绝。分数反馈只用于落盘，模型无权读取评分用未来信息。任务按回合留存暂存图，排队上限为每路两个回合。长回合或大图应先检查主存。

同一代码和参数对同一输出目录重跑，核对回执与归档哈希，跳过已有回合。更换运行配置请使用新输出目录。删除按完整起点归档执行，先在已完成目录以 `code/env ops/samples.py drop "$run" --list 起点清单` 预览。确认范围后加 `--apply`。保留轻量分数与删除回执，已有外部索引需要重新生成。删除不会触及原始数据。

## 边界

仅支持 NR，尚未提供反应式挖掘、完整仿真快照恢复和后续训练。评测使用 WorldEngine 原生回合评分。采集使用闭环状态下的单次规划评价，按合成回合处理，不套原人驾豁免。两者单列。渲染依赖团队当前固定版 PyTorch 的 TorchScript 图接口，升级运行时需重新配对验收。
