# SJC VLA 研究项目归档 · 2026-12-16

收录 Alpamayo 高分多轨迹规划方案及近期代表性项目的实际源码、配置、实验计划、结果回执和正式报告。原工作区只读；这是独立分支上的材料快照。

原项目的 AGENTS.md 以 SOURCE_GUIDELINES.md 保存，避免把历史任务约定作为归档分支的新执行指令；历史绝对路径软链接已在可核实的同一来源工作区内展开，并记录其原目标。

- [高分方案：架构、训练与结果口径](HIGH_SCORE.md)
- [项目与源码目录](CATALOG.md)
- [复现入口与外部依赖](REPRODUCE.md)
- [ICML 候选方向与稿件状态](ICML_STATUS.md)
- [跨基准成绩 CSV](results/high_score_summary.csv) · [逐轮成绩](results/epoch_scores.csv) · [同权重 EC 配对](results/paired_ec.csv)
- [逐文件来源与 SHA256](provenance/FILES.jsonl) · [筛选范围](provenance/SELECTION.json) · [脱敏记录](provenance/REDACTIONS.json)
- [按文件记录的排除项](provenance/EXCLUDED_FILES.json)
- [第三方来源及许可证说明](THIRD_PARTY.md)

## Alpamayo 正式主种子结果

| 模型 | 权重 | NAVTEST v1 PDMS | v2 单阶段 ePDMS | NAVHARD 双阶段 ePDMS | AlpaSim Scene Score |
|---|---|---:|---:|---:|---:|
| 原始 Alpamayo 2 Edge | 原权重 | 70.49 | 69.14 | 21.37 | 0.9234 |
| nCOC SFT 基线 | E7 | 88.83 | 88.72 | 37.03 | 0.6548 |
| GA1 | E10 | **95.55** | 93.44 | 44.37 | 0.5443 |
| GA2 | E10 | 94.15 | 94.43 | 44.91 | 0.4732 |
| GA2-EC | E9 | 93.82 | **95.22** | **46.56** | 0.4899 |

成绩来自原实验回执，本次整理没有重新训练或评测。最高 PDMS 与 ePDMS 来自不同配置。完整 NAVTRAIN 的 103,288 场参与训练，包含官方验证部分；NAVTEST 参与十轮检查点选择；主表只有一个评测种子。高 NAVSIM 得分并未在 AlpaSim 上带来一致改善。

## 收录项目

Alpamayo、LoopVLA、TRACE、WM_data_synthesis、ReCogDrive、Qwen-Drive、ICML2027-Research、ICML-Drive-Composition、ICML-2027-candidate3、ICML-2027-candidate4，以及手机摄影应用 FrameMate。另附高分方案实际引用的 SDK、DrivoR、NAVSIM 与计算池辅助库源码。

四个 ICML 目录包含研究稿和内部模拟评审材料；本归档不表明实际会议投稿或录用。LoopVLA、TRACE、合成数据等方向按各自计划和报告区分已验证结果与探索目标。

## 使用方式

```bash
python research/sjc-vla-archive-20261216/tools/verify_archive.py
```

从仓库根目录执行。只读取归档文件，不导入加速卡框架。HTML 正式报告可下载后用浏览器打开。项目原始文档中的绝对路径和未收录历史任务链接保留为来源信息；本页、CATALOG 和 HIGH_SCORE 提供本次归档的相对链接。

模型权重、原始驾驶数据、逐场景大数组、运行环境、缓存和凭证未包含在 Git 中。复现实验需另行准备外部资产及兼容运行环境，见 REPRODUCE。
