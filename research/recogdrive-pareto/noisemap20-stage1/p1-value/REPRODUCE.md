# 按原任务书复查单轨选择

从本目录运行 `python -IB verify.py`，只需要 Python 标准库。检查源权重摘要、两期导出、分折、回放差异、四键合并、按日志配对的差值、R 和 F 的执行分解。各报告以 0～1 表示分数和比例，三元组为点估计与配对重抽区间两端，正文乘 100。

## 私有复跑

使用[正式 SFT 环境](../../noisemap19-sft-results/REPRODUCE.md)和[服务器任务书](../../noisemap20-intent-value/SERVER_CODEX.md)，原始训练权重只能从可信私有存档读取。P1 指全量实验，QROOT 指高分 D0。原脚本、模型定义和路径参数以同分支 bde326e 为准。先完成原任务书第 0 项。第 20 和 50 轮各做一次，工作目录放在 P1/value-study/轮号。为避免和已有运行相撞，复跑应在独立实验根目录下提供原输入。

1. 原第 1～3 项把所有输入、参数和档案切换到同一轮。两个审计结果写入 D0-cache.json、D10-cache.json。用 swap_router.py 导出 D0hr.ckpt 和 D10hr.ckpt，分别把标准输出保存为 D0-swap.log 和 D10-swap.log。高分来源必须是同轮同种子。先 16 后 2,048，目录分别为 fit-16 与 fit-2048。每次运行 collect、score 和两次 fit。fit 命令标准输出放在对应目录下的 PDMS.log 和 R.log。预注册目标为 VR。
2. 下列命令使用原任务书第 4 项的七个规格，逐模型独立执行同一 generate 函数。每个规格由模型名、训练臂与对应绝对路径组成，原始 B、D0、D10 使用该轮原权重。权重只有归档格式不同，不替换流匹配目标、推理路径或噪声。命令默认单卡顺序跑，实际按独立卡分配。额外五组依赖[较大的读出](../value/REPRODUCE.md)。在三组全量权重及换头模型相应阶段完成后才运行。
3. 公开的辅助代码在本目录 code 下。附表和主表先后分别合并。主表用原脚本 score 评分，然后逐轨复算。附表对所有轨迹走完整多边形路径，并与已核验的主表再比一次。完整的私有原始分数始终保留在工作区。

```bash
set -euo pipefail
umask 077
: "${P1:?}" "${QROOT:?}" "${G:?}" "${epoch:?}"
P="$G/research/recogdrive-pareto"
PV="$P/noisemap20-intent-value"
WORK="$P1/value-study/$epoch"
export P P1 QROOT WORK
export PYTHONPATH="$PV:$PWD/../value/code:$P/noisemap19-sft-results/code:$G:${PYTHONPATH:-}"
mkdir -p "$WORK/report" "$WORK/units"
python -Bu code/fold_check.py "$WORK" "$epoch"
CUDA_VISIBLE_DEVICES='' python -Bu code/original.py "$WORK" fit --workers 24
step=$((epoch*665))
stem=$(printf 'epoch%03d-step%d' "$epoch" "$step")
for name in D0 B D10 D0hr D10hr V VR; do
  case "$name" in
    D0|B|D10)
      arm="$name"
      file="$P1/sota/$name-19/$stem-full.ckpt"
      if [[ ! -s "$file" ]]; then file="$P1/sota/$name-19/$stem-weights.ckpt"; fi ;;
    D0hr|D10hr) arm=${name%hr}; file="$WORK/$name.ckpt" ;;
    V) arm=D0; file="$WORK/fit-2048/fit-PDMS.ckpt" ;;
    VR) arm=D0; file="$WORK/fit-2048/fit-R.ckpt" ;;
  esac
  mkdir -p "$WORK/units/$name"
  python -Bu "$PV/one.py" generate --work "$WORK/units/$name" --models "$name:$arm:$file"
done
python -Bu code/merge.py "$WORK"
CUDA_VISIBLE_DEVICES='' python -Bu "$PV/one.py" score --work "$WORK/fresh" --workers 24
CUDA_VISIBLE_DEVICES='' python -Bu code/original.py "$WORK" fresh --workers 24
python -Bu code/followup.py "$WORK" "$WORK/report"
for name in High FullR FullFP HighR HighFP; do
  python -Bu code/extra.py "$WORK/units/$name" "$epoch" "$name"
done
python -Bu code/merge.py "$WORK" --extra
CUDA_VISIBLE_DEVICES='' python -Bu code/original.py "$WORK" extended --workers 24
python -Bu code/followup.py "$WORK" "$WORK/report" --extra
python -Bu code/decompose.py "$WORK" "$WORK/report"
```

每轮有 2,048 × 8 × 2 条独立监督槽。原 collect 每帧另算 1 条无监督用单轨，并在首帧核对有无缓存的前向。16 帧冒烟是固定前缀。训练折日志交叉验证重新拟合末层，不更动主实验权重。每个被测模型在 512 帧各用 4 把全新键，主表 14,336 次单轨，附表额外 10,240 次。扩展评分含主表的 14,336 条，不多计为新生成。转向数据与自然组分别汇总，开发折不纳入复测。附表口径和新增分解分别见 [scope.md](code/scope.md) 和 [margin.md](code/margin.md)。

主比较 CSV 仅从已公开的两份 one.json 汇总。在当前目录运行 `python -IB code/public_table.py copy.csv` 即可逐字复核。表内分数和比例都按 100 换算。原始 JSON 保留完整精度，CSV 显示五位小数。
