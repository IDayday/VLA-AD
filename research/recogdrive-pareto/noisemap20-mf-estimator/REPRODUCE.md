# 核查采样和梯度

在本目录执行 `python -IB verify.py` 会独立枚举四槽例子，校验清单、每时间段的加权汇总及计数，无需私有数据。`python -B code/group_math.py` 生成 NumPy 版本。

按[前次训练](../noisemap20-mf-online/REPRODUCE.md)取得训练块和环境，继续沿用 P、V、O、BANK、MF 以及两个解释器。分析不修改训练块。infer_one.py 只有在三个种子全部到达第 1,600 步后才运行。每条策略只生成一个候选，144 个独立的策略与随机键组合在批维推理。代码在留出评测前公开，训练期结果不包含本次留出分数。

```bash
set -euo pipefail
export PYTHONPATH="$P/noisemap20-mf-online/code:$V:$MF"
python -B code/held_policy.py
python -B code/train_audit.py "$O/fixed" "$O/audit" --seeds 19 --limit 800
(
  export PYTHONPATH="$SCORE_PATH" CUDA_VISIBLE_DEVICES='' NAVSIM_DEVKIT_ROOT="$SCORE_VLA"
  mapfile -t files < <(find "$O/fixed/19" -name 'b*.npz'|LC_ALL=C sort|sed -n '1,32p')
  test "${#files[@]}" -eq 32
  "$SCORE_PYTHON" -Bu "$P/noisemap20-mf-online/code/check_scoring.py" failures "$O/audit/redo-19-800.json" "${files[@]}"
)
```

summary.json 对应 train-19-800.json，rescoring.json 对应 redo-19-800.json。check_counts 的四列是抽查时点、标量重放时点、回退事件、使用原始评分路径的场景组。单个进程一经回退就继续使用原版，此后即使达到抽查时点也不再比较两条路径。私有文件中含场景序号和动作，仓库只保留合计及散列。
