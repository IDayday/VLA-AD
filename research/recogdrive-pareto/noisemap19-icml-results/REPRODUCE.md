# 复现与核验

本轮代码与结果以[任务 e29f77b](https://github.com/IDayday/VLA-AD/commit/e29f77bed28f0173c2ad29b79fed4c5fac4611ac)为起点。先还原上次的配对关系，再提交[计划与拆分 d96d1e7](https://github.com/IDayday/VLA-AD/commit/d96d1e7c31e94df810041dbb40e2de916bbc7e1f)。新增的[分段增益比较](P3/addition.json)在看到标量结果后提出，单独列为探索。

## 只使用公开材料

在本目录执行，使用 Python 3.10+ 和 NumPy。第一条 Python 命令独立可用，检查本次公开文件、P1 的解析与延迟对照、P2 的 41 个日志配对区间、P3 三组转移和增益统计、成本和复算摘要。其余两条需相邻的历史目录。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
python -B verify.py
python -B P1/figure.py | diff -u P1/figure.svg -
(cd ../noisemap19-results && python -B verify.py)
(cd ../noisemap19-icml && python -B -m unittest -v && python -B reanalyse.py | diff -u derived.json -)
```

本次旧归档通过 76 项文件摘要、104 张覆盖表等检查。任务代码 9 项单测通过，重算 JSON 无差异。公开检查以匿名汇总为输入，逐条仿真要使用下述受控环境。

## 受控服务器复跑

沿用[上一轮数据与运行环境](../noisemap19-results/REPRODUCE.md)。需要原 NAVSIM V1、nuPlan、地图、训练特征、权重和旧实验全部分片。配置 `TRAIN_FEATURES`、`METRIC_ROOT`、`IL_CKPT`、`C2_CKPT`、`NUPLAN_MAPS_ROOT` 和原运行时的 `PYTHONPATH`。`BANK_ROOT` 包含 `meta/train103.json` 及 `gridstart18`、`full19`、`intentfull17`。`NOISE_INPUT` 指向更早的原始实验目录，含 `paired.json`、`random.json` 和子目录。`ARCHIVE_ROOT` 指向 2764f87 的私有运行根。`RUN_ROOT` 使用库外全新共享绝对路径。保留旧树只读。

本轮两台 DLC 各 16 张 PPU，沿用 wait15 和 road4 评分调度。Python 3.12，C2 第 15,000 步权重，FP32，关闭 TF32。每卡微批 2、两路 I/O、四个异步评分进程。小试单卡，正式分片每机 16 个进程，地图回放使用 48 个 CPU 工作进程。下列命令按数据依赖顺序写出。实测 P2 与 P1、P3 交错运行，分片完成后才读取。入口只调用本机程序，不会申请资源、改变驻留任务或建立连接。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
: "${RUN_ROOT:?}" "${ARCHIVE_ROOT:?}" "${NOISE_INPUT:?}" "${BANK_ROOT:?}"
mkdir -p "$RUN_ROOT"
job() { bash src/launch.sh "$@"; }
for j in redraw controls
do
  python -B ../noisemap19-icml/private_pairs.py "$j" > "$RUN_ROOT/$j.json"
  python -B ../noisemap19-icml/private_pairs.py "$j" --extra > "$RUN_ROOT/$j-extra.json"
done
job split_ic
diff -u split.json "$RUN_ROOT/split.json"
job library
job replay_ic natural
job roads_ic archive
job strata_ic
for tag in tiny check pilot fit cal
do
  job cross_ic "$tag"
done
job fit_ic
job pilot_checks
job competition fit
job train_other
for tag in tiny check cal
do
  job deploy_ic "$tag"
done
job select_ic cal
job deploy_ic reference
job select_ic reference
job deploy_ic eval
job compare_ic
job verify_ic deploy/eval deploy/cal deploy/reference cross/pilot cross/cal cross/fit other/fit
for tag in tiny check cal test extra
do
  job grid_ic "$tag"
done
job checkgrid tiny check
job analyze_grid cal test extra
job verify_ic grid/test grid/extra grid/cal
cp P3/addition.json "$RUN_ROOT/"
for tag in tiny check cal test extra
do
  job schedule_ic "$tag"
done
job read_schedule cal test extra
job refine_ic test extra
job verify_ic schedule/test schedule/extra
job verify_ic schedule/cal
job value_ic
```

另在 Python 3.10 CPU 环境执行两项控制实验，使用同一工作目录与变量。Push-T 使用 gym-pusht 0.1.8、gymnasium 0.29.1、pymunk 6.11.1、pygame 2.6.1、Shapely 2.1.2、NumPy 1.26.4、OpenCV 与 cffi。

```bash
export SDL_VIDEODRIVER=dummy
bash src/launch.sh transfer car
bash src/launch.sh transfer push
```

[导出代码](src/package_ic.py)按白名单读取本轮结果。只在相同仓库结构的单独导出副本中运行 `bash src/launch.sh package_ic`，保留计划、拆分和代码，使用新的空结果目录 P1、P2、P3，并移开副本中旧的 manifest.json 和 recheck.json。程序校验已有 JSON 的字节一致性。平台调用时间由本轮调度端记录在私有 `invoke-<A或B>-<任务>-<十位时间戳>.json` 中，使用 DurationMs、Code、ExecutionState 和 RemoteExitCode 四个字段。单独跑模型不会生成这份平台记录。复跑时按本机实测重新收集。平台连接、任务标识、轨迹、日志键、用户权重与缓存均不公开。

## 实际开销与故障

- [调用账](calls.csv)记录 30 次平台执行，节点时间合计 1,689.859 秒，包含进程启动与重试。双机有重叠，不能据此推算从开始到结束的历时。3 次非零退出分别涉及启动前状态检查、竞争组启动和网格测试末尾的共享文件可见性。核对状态后恢复，完整分片沿用，正式组另行原版复核。两机已恢复原驻留任务。
- [分阶段资源](resources.csv)统计评分入口的 5,005,048 条计划，含小试和重复对照。对应名义五步 25,025,240 次、十赫兹跟踪 200,201,920 步。图预热、原生一致性检查、额外基准、补齐、重复评分与输出端干预会改变实际计算量。未单独记录底层算子调用数。另有两库 17,145 条候选和旧目标 8,192 条回放。C2 反传为 0。
- 单进程 PyTorch 峰值分配 468.36 MiB。P2 复测每卡两帧 × 96 路的生成批次 p50/p95 是 70.55/71.08 毫秒。P3 标量留出两帧 × 192 路为 114.62/115.85 毫秒。统计含首次图执行，未计 I/O 和异步评分。其他阶段缺失的延迟留空。
- [独立复核](recheck.json)覆盖 13 组 × 16 分片的 4,841,984 条正式评分路径。按原始 V1 标量转换与完整道路几何复算，最大评分偏差小于 2.57×10⁻¹¹，跟踪坐标差小于 4.77×10⁻⁷。车道和五项通过标志均一致。在线抽查及慢路径数另见资源表，两项有重叠。
- CPU 路口与 Push-T 各 20,736 次初态重置，分别用时约 0.39、30.24 秒。Push-T 首次核对因 5.55×10⁻¹⁷ 浮点误差触发逐位相等断言，改为绝对差小于 10⁻¹² 后完整重跑，最大差 1.67×10⁻¹⁶。路口首轮通过严格相等检查，旧输出未单列这一误差字段。
