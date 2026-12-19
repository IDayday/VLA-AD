# 按相同步数复核

在本目录执行 `python -IB verify.py`，用标准库验证清单、每个对比的点估计、配对分母、引导复算、环境组和权重索引。完整复跑需要[正式训练栈](../noisemap19-sft-results/REPRODUCE.md)、[原有环境对及生成脚本](../noisemap20-sft-early/REPRODUCE.md)、[同轮主对照](../noisemap20-sft-e20/REPRODUCE.md)和私有目录。所有动作与权重留在受控存储。

使用原正式节点的 dlc.sh 和已有工作目录。P1 下应有原 IL、第 1、5、20 轮及 ordered 下的初始配对索引和第 5 轮干预。只在对应权重和第 20 轮全部评测分片就绪后运行。下列命令每阶段可单独执行。生成过的同一干预目录只能复用到同一权重和参数。

```bash
set -euo pipefail
umask 077
here=$PWD
: "${P1:?}" "${P:?}" "${G:?}" "${QROOT:?}" "${OUT:?}"
export P1 P G QROOT
export E="$P/noisemap20-sft-early/code"
export PYTHONPATH="$P/noisemap20-sft-e20/code:$P/noisemap20-high-d0/code:$P/noisemap20-sft-eval/code:$P/noisemap19-sft-results/code:$G:${PYTHONPATH:-}"
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=3 python -B "$E/ordered.py" B-19-20 D0-19-20
python -B "$E/sensitivity.py" "$P1"/curves/20/{A-19,B-19,C-19,D0-19,D10-19,neg-19,B-37}
pids=()
for rank in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$((rank*2)) python -Bu "$E/guidance.py" 20 "$P1/guide20" --start "$rank" --stride 8 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
WORKERS=12 python -B "$E/guide_score.py" "$P1/guide20" "$P1/curves/20/D10-19"
python -B "$here/code/controls.py" "$OUT"
python -B "$here/code/guide_pairs.py" "$OUT"
python -B "$P/noisemap20-sft-eval/code/snapshot.py" "$OUT/retained.json"
```

A、C、D10、neg、B37 为单组原评测字典，B 和 D0 的单组文件在[第 20 轮主对照](../noisemap20-sft-e20/README.md)。自然与转弯的 levels 表记录各自 95% 区间，paired 表以同一条来源日志内的差值为抽样单元，guide-paired 另记相对 w=1 的 15 个配对差。0-64 表示常规策略的 64 槽覆盖，1-64 表示可用时另报的八类轮转。R 为 F×PDMS。所有复测统计均不用于选权重。

留存表是核查时刻快照。原库 7 组已有第 20 轮评分，D0-37 暂存完整第 6 轮检查点供续训，其第 1 和 5 轮已评。C-19 在第 7 轮后从完整检查点恢复，第 1 到 20 轮各有一项校验记录。所有最佳项均复查文件内容、轮次、步数及 SHA256。第 100 至 200 轮每 10 轮另评，保留验证损失最低项和开发集相应指标的最佳权重。保留索引会随后续训练更新。
