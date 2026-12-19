# 第 5 轮与独立诊断复跑

沿用[正式训练](../noisemap19-sft-results/REPRODUCE.md)的环境、私有索引、模型、评测键和评分服务。在本目录执行。训练配置、各轮损失和第 5 轮权重摘要见 training.json。脚本依赖相邻目录中的 curve、compare 和 score_curve 模块。

```bash
here="$PWD"
source ../noisemap19-sft-results/dlc.sh
export PYTHONPATH="$R/code:$G:$PYTHONPATH"
python -Bu "$here/code/pairs.py"
CUDA_VISIBLE_DEVICES=0 python -Bu "$here/code/ordered.py" A-19-0 B-19-5 D0-19-5
python -Bu "$here/code/sensitivity.py" "$P1"/mini-control/IL "$P1"/epoch1/{B,D0} "$P1"/curves/1/{A-19,C-19,D10-19,neg-19,B-37,D0-37} "$P1"/curves/5/{A-19,B-19,C-19,D0-19,D10-19,neg-19,B-37,D0-37}
CUDA_VISIBLE_DEVICES=0 python -Bu "$here/code/guidance.py" 1 "$P1/guide1"
WORKERS=3 python -Bu "$here/code/guide_score.py" "$P1/guide1" "$P1/curves/1/D10-19"
EXPORT="$P1/public5" python -Bu "$here/code/summarize.py"
```

A-19-0 在 ordered.py 中表示未续训的原版 IL。环境试验需本地特征缓存。引导试验在 DSW 上使用原始逐帧视觉特征，FEATURE_LOCAL 指向不存在 complete 的目录。该路径允许跨机器小数值差异。各次复跑需新建输出目录，不能混入其他权重的分片。

私有分析输出中 eN-sS 表示第 N 轮和训练种子 S。种子 19 的首轮逐模型表已在[首轮归档](../noisemap19-sft-results/README.md)。按日志配对重采样的 95% 区间在 natural 与 turn 文件里。核验公开摘要使用 `python -IB verify.py`。
