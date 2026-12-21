# 复现与审计

原始代码固定于 [026590e](https://github.com/IDayday/VLA-AD/commit/026590ee84010ba97c107ae7fb910fb7873f04f0)。从包含此报告的分支运行。请沿用[上轮运行环境](../noisemap23-scorer-results/REPRODUCE.md)与[本轮执行单](../noisemap24-intent-scorer/SERVER_CODEX.md)。OLD 为 1c8aeb4 对应私有归档，包含 FullParts、Dense4096、extra、recovery/rebuilt 及两档现场结果，NEW、Z 分别为 fc35ede 和 2cf6a9b 对应归档，P1 指向同一划分，均只读。G 指向仓库根。所需特征、地图和回放引擎沿用旧环境，OUT 用空白私有目录。无需私有数据时可在结果目录单独执行 `python -IB verify.py` 复查汇总关系。

## 初始化与核验

```bash
set -euo pipefail
umask 077
export G P1 OLD NEW Z QROOT NAV8 HIGH IL_CKPT BANK_ROOT METRIC_ROOT FEATURE_LOCAL OUT
export P="$G/research/recogdrive-pareto" X="$OUT" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export V="$P/noisemap24-intent-results"
cd "$P/noisemap24-intent-scorer"
mkdir -p "$OUT/observe"
cp "$V"/code/*.sh "$OUT/"
cp "$V/code/observe.py" "$OUT/observe/sitecustomize.py"
# Write exit codes to the private shared filesystem for dependent stages.
job() (
  name=$1
  shift
  trap 'echo $? > "$OUT/$name.status"' EXIT
  "$@"
)
bash run.sh check
CUDA_VISIBLE_DEVICES=15 bash run.sh routing --batch 8
bash run.sh fresh plan --limit 16384 > "$OUT/plan.json"
job f8 bash "$X/f8.sh"
job smoke bash run.sh fit smoke --tier pilot --arm intent --batch 4 --eval-batch 8 --steps 2 --interval 2 --workers 0
job testlive bash "$X/testlive.sh"
```

8 帧用单卡、单分片，回放 8 个工作进程。首帧现场验证保留两键、每键 16 条原始候选中的最终赢家，逐项对照旧池。其结果不进入主统计。权重和输入只认摘要匹配的版本。

## 采集与拟合

下列为按依赖顺序的复现示例。两节点共享私有目录，均加载上述环境、job 函数并在任务代码目录执行。两台机器各有 16 张 PPU。实跑时先导训练与采集重叠，各训练单进程单卡，无分布式同步。两节点的 fresh_shards 分别在本机使用卡 0 到 15。等待两份生成状态为 0 后再分四片回放，每节点两个进程池，每池 30 个工作进程。验收前不启动 D 组。

```bash
# Node A
job fresha bash "$X/fresh_shards.sh" 0
# Node B
job freshb bash "$X/fresh_shards.sh" 16
# Node A, then node B uses ranks 1 and 3 instead
for r in 0 2; do job "score$r" bash "$X/await-raw.sh" "$r" & done
wait
# Node A
job verifyall bash "$X/verify-all.sh"
```

同一父模型的批量、步数、选点和训练数据均固定。每臂 4 个读取进程，每 512 步按内验证 free 的 S 存优，平手取早，完整跑到 2,048 步。观测模块只在退出时写运行环境、框架峰值和墙钟时间。配对在先导训练第 1,024 步的内验证中略高于 flat，增补假配对。id 检查单独加入请求编号。

```bash
for arm in plain flat pair intent id sham; do
  job "P_$arm" bash "$X/train.sh" "P_$arm" 0 pilot "$arm" 19
done
job poolP bash "$X/pool.sh" 13 P_plain P_flat P_pair P_intent
job poolPid bash "$X/pool.sh" 11 P_id
job poolSham bash "$X/pool.sh" 9 P_sham
# Node A
job group19 bash "$X/dgroup.sh" 19 0 13
job group37 bash "$X/dgroup.sh" 37 2 15
# Node B
job group71 bash "$X/dgroup.sh" 71 2 13
```

## 独立生成与回放

真实流程只运行 free。每臂 16 片，每片每帧按键 91、137 各重新生成 16 条。只提交各自选中的一条给 14 个回放进程。leaders 与裁剪诊断只读旧池。以下顺序可串行复现，各组之间可并发，先完成交付再运行比较。执行脚本只跳过已完成的分片，异常退出应先核验输出文件。

```bash
pilot=(P_plain P_flat P_pair P_intent P_id P_sham)
bash "$X/evalgroup.sh" P a P_plain P_pair
bash "$X/evalgroup.sh" P b P_flat P_intent
bash "$X/evalgroup.sh" P b P_id P_sham
bash "$X/live.sh" compare "${pilot[@]}"
tags=("${pilot[@]}")
for group in D D37 D71; do
  arms=("${group}_flat" "${group}_pair" "${group}_intent")
  bash "$X/evalgroup.sh" D a "${arms[@]}"
  bash "$X/live.sh" compare "${arms[@]}"
  tags+=("${arms[@]}")
done
```

## 导出

使用新目录复查，避免覆盖归档。export 校验私有池、赢家槽位、完整轨迹和九项评分。seeds 重新读取逐帧结果，按日志配对。公开 verify 只检查汇总、选模、摘要一致性和算术关系，不替代私有数据复算。

```bash
dest="$OUT/public"
mkdir -p "$dest"
cp -r "$V/code" "$V/verify.py" "$dest/"
python -B "$dest/code/export.py" "$OUT" "$dest" "$OLD" "${tags[@]}"
python -B "$dest/code/seeds.py" "$OUT" "$P1" "$dest/seeds.json" "$G" "$Z" "$OLD"
python -IB "$dest/code/routing_table.py"
python -IB "$dest/code/tables.py"
python -IB "$dest/verify.py" "$P/noisemap23-scorer-results/runs.json"
```
