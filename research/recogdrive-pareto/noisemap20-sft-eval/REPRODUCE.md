# 启动与检查

使用 `python -IB verify.py` 核对本次公开配置和快照。依赖 PyTorch 的 `python -B code/test_cadence.py` 在临时目录中用极小的合成状态检查第 110 轮接续、非固定轮次最优、并列取早、残缺文件拦截、原检查点删除和 last 轮换。它不产生驾驶数据。

## 后续 SFT

沿用[第 1 轮说明](../noisemap19-sft-results/REPRODUCE.md)的特征与标签准备、环境和两机独占任务分工。将 RUNNER 改为这里的 launch.sh，监控改为这里的 observe.sh。以下示例从本目录执行，每个节点各用一条监控命令，参数只列本节点所属实验。示例只演示两个任务。

```bash
set -euo pipefail
HERE="$PWD"
source ../noisemap19-sft-results/dlc.sh
export RUNNER="$HERE/launch.sh"
bash "$HERE/observe.sh" node1 B-19 D0-19 &
bash "$R/code/queue.sh" 0 B-19 &
bash "$R/code/queue.sh" 1 D0-19 &
wait
```

训练器与评测器共用 cadence.py。每轮验证结束后留出指定轮权重，同时在独立进程中订阅完整状态。运行输出位于私有 P1 下。sota/组名-种子/index.json 给出最新验证轮、已复测节点及各指标最优文件。curves/轮次/组名-种子/report.json 保存回放统计。用 `python -B code/snapshot.py 输出文件` 重读检查点并生成可审计的摘要。

## 已在运行的训练

本次没有重启训练。原监控管理 1、5、20、50、100、150、200。两个节点分别在本地启动 retain.py 和带 `--legacy-running` 的 evaluate_retained.py，补充 110、120、130、140、160、170、180、190，各自按所属 8 个作业共登记 64 次增量评测。新进程只读取现成的进度和模型，在下个轮次覆盖 last 之前复制。两份旧监控和增量监控任务互斥。对新实验使用上面的整套启动命令即可。
