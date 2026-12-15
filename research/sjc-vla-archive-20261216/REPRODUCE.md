# 复核与复现实验入口

## 获取此分支

```bash
git clone --filter=blob:none --sparse --branch archive/sjc-vla-research-20261216 https://github.com/IDayday/VLA-AD.git
cd VLA-AD
git sparse-checkout set research/sjc-vla-archive-20261216
python research/sjc-vla-archive-20261216/tools/verify_archive.py
```

校验器读取逐文件SHA256、检查高分表与选模回执、同权重EC配对和凭证模式，不导入Torch，也不启动训练。

## 外部资产与环境

将 assets.example.json 复制为本地 assets.local.json，填写实际路径，再运行：

```bash
python research/sjc-vla-archive-20261216/tools/check_high_score_assets.py --assets /absolute/path/assets.local.json
```

需要原nCOC E7基模、NAVSIM传感器/地图、两版评分缓存、完整训练索引、训练标签、测试自车元数据，以及原实验兼容的PPU运行环境。最终GA LoRA/动作头权重也未打包；仅保留检查点身份、SHA256和评测回执。缺少这些外部资产时可以审阅和校验代码/结果，不能直接重现整套训练成绩。

源码依赖保留：

- `projects/Alpamayo/1127-batch4-edge-navsim-posttraining/vendor/`：固定版本 Alpamayo recipes/SFT与Edge SDK。
- `projects/Alpamayo/1127-batch4-edge-navsim-posttraining/code/navsim_data.py`：输入处理。
- `projects/Alpamayo/1126-edge-single-85/checkpoints/v023-stock-rig-motion/policy/`：历史相机/观测适配源码；该目录只含筛选的源码/配置，不含模型张量。
- `projects/ReCogDrive/1028-drivor_batch1/upstream/DrivoR/`：DrivoR模块及原版本NAVSIM依赖。
- `projects/ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/`：v2评分实现。
- `projects/compute-pool/poollib/`：原训练/评测导入的辅助库。

各任务的原 environment.sh、配置和绝对资产路径保留。迁移时需重建任务私有环境、映射外部资产并核对manifest/检查点身份；没有把本次归档包装为跨机器无需配置即可运行的发行版。

## 高分实验原始入口

主任务：`projects/Alpamayo/1214-ga-full-navtrain/`。

| 入口 | 用途 |
|---|---|
| `code/prepare.py` | 完整官方NAVTRAIN输入、标签与覆盖验收 |
| `code/run_fast.sh dsw g2 OUTPUT_DIR` | GA1单卡真实冒烟及梯度检查 |
| `code/run_fast.sh dsw g2v2 OUTPUT_DIR` | GA2单卡真实冒烟及梯度检查 |
| `code/run_fast.sh smoke16 GROUP OUTPUT_DIR` | 单节点16卡真实冒烟 |
| `code/run_fast.sh train16 GROUP OUTPUT_DIR` | 正式训练，GROUP为g2或g2v2 |
| `eval-pipeline/run.sh` | NAVTEST推理与评分流水线 |
| `inertial/navtest.py` | GA2候选的因果EC重排 |
| `benchmarks/` | NAVHARD、HUGSIM、AlpaSim、NavSafe适配与评测 |

以上是原始接口说明，运行前须完成外部资产和环境配置。历史调度/资源脚本保留为来源，具体JobId、路径和资源约束需由新实验配置确定。

## 结果的适用范围

本次只验证材料完整性与结果记录之间的一致性，没有重跑GPU训练/仿真，也未重新验证所有探索项目的原始结论。完整NAVTRAIN包含官方验证部分，NAVTEST参与选模；训练种子2、主评测种子20261122。ICML内部模拟评审不代表真实会议投稿或录用。
