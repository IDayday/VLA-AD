# 重现第 4 节的固定基线训练

只检查公开包时在当前目录执行 `python -IB verify.py`。这会验证清单、五个正式脚本、配置与公开计数。验证原始轨迹需要受控环境。

先按[部署](../noisemap19-intent-v2-mf-setup/README.md)准备官方 TF 检查点和观测数据，按[固定池脚本](../noisemap19-mf-results/reproduce.sh)生成 BANK。保留三折 txt、键 91 的 npz、训练折 train-parts 及供后续分析的留出键 137。原始训练分折来自 PILOT82 的 samples.json。需要 METRIC_ROOT 对应的 V1 缓存和 OPENSCENE_DATA_ROOT 下的 maps、sensor_blobs 与 trainval 日志。

从含 V1 和依赖的解释器起步。下列 G 是 VLA-AD 根目录，MF 是上游根目录，MANEUVERFLOW_WORKSPACE 是对应的已建环境，O 是独立的私有输出目录。工作目录为本文件所在目录。两套 navsim 分进程加载。

```bash
set -euo pipefail
umask 077
: "${G:?}" "${MF:?}" "${BANK:?}" "${PILOT82:?}" "${METRIC_ROOT:?}" "${O:?}" "${OPENSCENE_DATA_ROOT:?}"
export G MF BANK PILOT82 METRIC_ROOT O OPENSCENE_DATA_ROOT
mkdir -p "$O"
export P="$G/research/recogdrive-pareto"
export V="$P/noisemap19-intent-v2" NAVSIM_EXP_ROOT="$O/exp"
export SCORE_PYTHON="$(command -v python)" SCORE_PATH="$G:${PYTHONPATH:-}" SCORE_VLA="$G"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE LIMIT
here=$PWD
source "$MANEUVERFLOW_WORKSPACE/activate.sh"
cd "$here"
export PYTHONPATH="$V:$MF"
python -Bu code/frozen.py train cal eval
python -Bu code/service.py
python -B code/route.py
python -Bu code/train_fresh.py --out "$O/probeA" --test 4
python -Bu code/train_fresh.py --out "$O/fixed"
(
  export PYTHONPATH="$SCORE_PATH" CUDA_VISIBLE_DEVICES='' NAVSIM_DEVKIT_ROOT="$SCORE_VLA"
  "$SCORE_PYTHON" -Bu code/check_scoring.py first "$O/first-score.json" "$O/fixed/19/b0001-0025.npz"
  "$SCORE_PYTHON" -Bu code/check_scoring.py failures "$O/fallbacks.json" "$O"/fixed/*/b*.npz
)
python -B code/start_report.py "$O/summary.json"
```

训练每 25 步保存完整块。恢复时校验配置与摘要，继续未完成部分。每块含输入序号、动作、噪声、评分与参数，只能保存在私有目录。四步测试与正式运行目录分开。正式配置记录实际代码摘要。运行时间、并行评分回退、缓存序列化与设备浮点差可能改变输出文件摘要。首批报告按固定块读取，训练继续后统计边界不变。
