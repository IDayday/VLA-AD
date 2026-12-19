# 复现与开销

## 公开核验

从本目录执行。首条 Python 命令只依赖标准库与 NumPy。校验公开文件、原回报分解、条件执行计数、预算表、方向选择、匿名日志配对区间与调用账。其余命令依赖仓库中的相邻目录。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
python -B verify.py
git merge-base --is-ancestor 82eba6d34f13f8acc4f9e49ed56cbab98ab1f522 HEAD
(cd ../noisemap19-icml-results && python -B verify.py)
(cd ../noisemap19-intent && python -B -m unittest -v && python -B reanalyse.py | diff -u derived.json -)
```

本轮先通过上次 66 项摘要、新 9 项单测，derived.json 重算一致。另运行 [signal_probe](../noisemap19-intent/signal_probe.py) 并保存[本机合成结果](synthetic.json)。与任务中的合成表只差一项，0.37570 对 0.37569，远小于 0.004675 的模拟标准误。这部分结果单独使用。

## 受控复跑

沿用[82eba6d 环境](../noisemap19-icml-results/REPRODUCE.md)及其旧依赖。设置 `PILOT82` 为 82eba6d 原私有运行根，`ARCHIVE_ROOT` 指向 2764f87，`NOISE_INPUT`、`BANK_ROOT`、`TRAIN_FEATURES`、`METRIC_ROOT`、`IL_CKPT`、`C2_CKPT`、`NUPLAN_MAPS_ROOT` 与原环境相同。原始项目和依赖已在 Python 搜索路径内。`RUN_ROOT` 用工作树外的新绝对路径。用上轮环境中的真实轨迹、训练缓存、地图、原模型、原始分片。禁止把测试日志用于选点。以下按依赖排列，实际在两台既有 16 PPU 机器上交错执行。入口只启动当前主机进程，资源调度、连接和容器控制由受控端完成。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
: "${PILOT82:?}" "${RUN_ROOT:?}" "${ARCHIVE_ROOT:?}" "${NOISE_INPUT:?}" "${BANK_ROOT:?}"
mkdir -p "$RUN_ROOT"
job() { bash src/launch.sh "$@"; }
python -B ../noisemap19-intent/signal_probe.py > "$RUN_ROOT/synthetic.json"
for op in anchors returns
do
  python -B "../noisemap19-intent/audit_$op.py" "$PILOT82" > "$RUN_ROOT/$op.json"
done
job common19
job roadset
job cohort19
job solve19
for stage in tiny check prior visual a_base pilotpairs dictionary reference assessment
do
  job drive "$stage"
done
job visual19
job revalidate check a_base prior visual pilotpairs
job revalidate dictionary reference assessment
job drive retest
job revalidate retest
job margin19
job returns19
job adapter
job searchpaths tiny
job revalidate fresh
job searchpaths fresh16
job revalidate fresh16
job execute19 dev
job execute19 eval
job read_a
```

`searchpaths tiny` 只表示单进程，本模块仍读取全部 144 帧。第一次实际运行得到单分片，原读取器要求 16 片而中止。保留首轮和失败记录，另开 fresh16 重跑，对齐原场景键和顺序后 44,928 条计划与跟踪坐标完全相同，最大评分差 9.02×10⁻¹² 以内。修正后先导及校准用已独立复核的单分片，复测用 16 分片。没有重复计入样本数。两个容器控制轮询曾遇到共享文件句柄失效，另读取新鲜状态后确认，结束时两机均已恢复原驻留任务。

操纵实验用 Python 3.10 CPU、gym-pusht 0.1.8、gymnasium 0.29.1、pymunk 6.11.1、pygame 2.6.1、Shapely 2.1.2 和 NumPy 1.26.4。使用同一私有输出根。

```bash
export SDL_VIDEODRIVER=dummy
bash src/launch.sh robot
bash src/launch.sh identify
bash src/launch.sh identify --unique
bash src/launch.sh weak
```

[导出脚本](src/package19.py)只在独立的同结构导出副本运行 `bash src/launch.sh package19`。保留 src、计划和相邻旧归档，移开副本中的历史导出表与 manifest.json。公开清单只载入预选统计，原始输出留在工作盘。平台节点时间来自受控调度端的 `invoke-<A或B>-<任务>-<十位时间戳>.json`，只读 DurationMs、Code、ExecutionState、RemoteExitCode。入口自身不生成平台记录。复跑需按当地实测重新记账。原始数据、连接、令牌、逐帧索引、权重、日志和内网路径均不公开。权重与代码摘要见[清单](manifest.json)。

## 开销和口径

- 23 次 DLC 调用，1 次非零退出，累计 823.738 节点秒，含启动与重试，双机有重叠。[执行明细](calls.csv)与[分阶段资源](resources.csv)分别保留。部署使用 wait15 和 road4，FP32、TF32 关闭，每卡微批 2、两路 I/O、四个评分进程，主干反传次数 0。地图全量与控制试验使用原始 V1 的 CPU 并行回放。
- C2 评分入口共 623,552 条，含 44,928 条重复对照。除 192 条微型检查，161 个分片的 623,360 条计划用原版 V1 完整道路几何单独复算，最大分差小于 9.02×10⁻¹²，跟踪坐标、车道和 F 判定一致。按五步解码计 3,117,760 个名义步骤。预热、额外基准、配对前缀、补齐和原生检查另耗算力，未独立计底层调用。复测批次每卡 2×96，生成 p50/p95 为 70.65/71.07 毫秒，含首次图执行，不含 I/O 与评分。峰值为进程内 PyTorch 分配量。
- 独立 CPU V1 另有 18,395 条库与 GT 轨迹、20,736 条求解、466,560 条控制与迁移、72 条翻转检查。每条跟踪 40 步。求解库只做验证，不进入模型训练。拟合范围及 7 组岭回归主对照的曝光相同，流与直接物理臂的参数和计算不同。反馈预算按每种方法实际可用查询配平，没有做设备秒等价的声称。
- 每个方向学习池为 512 个初态 × 3 流 × 每流 2 对。每个试验臂使用 64、256、1,024 对，前两档是对应训练流的子集。四种配对复用同一个正向结果，每次实际跑 5 条轨迹。参考和复测分开，估值不参与筛选。机器人示范预训练 192 回合、4,800 控制步，其后两组共 104,960 回合，按真实终止计步。控制步和重置账见 manifest.json。
- 5,000 次重抽按源日志成组，操纵任务按初态成组，三训练流只取平均，不扩充独立分母。先导日志估计的标准差对应 P1 主效用差 0.0856、内点成功率差 0.1825。按 0.01 和 0.02 的最小差异粗估分别需要 575、653 个独立日志。本次 P1 只有 33 个复测日志。P2 方案在关键预算下选择相同，缺少重新抽取足够训练流的方差证据。全部区间用于开发判断，没有确认性多重显著性结论。
