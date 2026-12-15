# 原生 Qwen 三视四帧额外种子 TUNE 稳健性

原生 Qwen 静态库的正式比较仍为 `rank_levels`、`levels`、`single_level`、`distill` 四个训练目标与种子 270781/270782。正式训练、原路径下的 TUNE 评分和代表冻结沿用原八头。正式代表在原两种子内按 v2 ePDMS、v1 PDMS、较早种子排序。

16 卡工作节点同时训练一组独立的额外复现。第 9 至 16 张可见卡承载相同四目标与新增种子 270783/270784。两组均使用同一冻结原生 Qwen 64×2560 表征、192 宽及两层的单轨头、26,000 更新、每更新 48 对、同一 8192 静态库和原两版官方训练分。各目标的超参数保持原配方，两个新增种子用于初始化和各自固定的动作与场景随机流。组内相同种子的四目标必须交付相同的首批、全程曝光哈希和样本数。两个独立种子的全程曝光哈希必须有别。 [原配方](../config/qwen-native-tiles-scratch.json) · [额外配方](../config/qwen-native-tiles-extra-seeds.json)

额外组独立在完整 17,475 场 TUNE 双协议验证全部八个末步头，保留分种子逐头输出。用途是开发阶段的种子敏感性检查，官方模型代表名单只取原组。原组训练回执格式、语料、权重、评分和冻结入口沿用既有版本。 [原正式冻结](qwen-isolated-final.md)

## DLC 命令与证据

从任务包根目录执行。训练任务申报 16 张卡，建议 73 核和 910 GiB 总内存，沿用本项目既有 16 卡 Qwen 训练的内存档。两组能同时读入 TRAIN 主体，每进程复制约 26.2 GiB 的视觉阵列。包装器按环境可见顺序切成两个互斥的八卡组，并将设备、试验、命令和协议 SHA 记录在 `runtime/qwen_native_tiles_16lane/allocation.json`。

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B src/node.py run python -u -B src/qwen_native_train16.py launch

# 补充组独立 CPU 校验与评分
python -B src/qwen_native_train16.py audit-extra
python -B src/score_grid.py --grid config/qwen-native-tiles-extra-seeds.json \
  --runs runtime/qwen_native_tiles_extra_seeds --output results/qwen-native-tune-extra-seeds --workers 30
python -B src/qwen_native_train16.py audit-extra-score
```

额外组训练审计重查同配方数据、权重和预测 SHA、模型种类与最终步数、正式 TUNE 完整键和无标签观察边界。`supplementary-training-audit.json` 保存逐头预测身份和实际曝光。原生 scorer 输出 `v1`、`v2` 和 `summary.json`。`supplementary-tune-audit.json` 再核两种评分回执的模型及预测 SHA、完整键、评分器单轨一致性以及逐场匹配，每头同时保留 ePDMS 和 PDMS，字段 `official_selection_eligible=false`。 [训练和独立复核入口](../src/qwen_native_train16.py)
