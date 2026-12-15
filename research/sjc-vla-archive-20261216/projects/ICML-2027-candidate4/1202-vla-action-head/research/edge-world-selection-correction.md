# World4Scorer v2 发布选轨的修正

2026-12-04 04:42 UTC。第一次蒸馏监督对齐在 5,120 个 FIT 场景的一个近并列输出上未通过。查作者不可变提交 7814310e 的实际 run_navsim_v2.sh 第35行，舒适项权重是 2.1。本项目原始候选提取复用了 DrivoR 版本的 2.0。原技术门曾确认同一配置下的作者 predict_step 输出，因此那份门覆盖了代码、图像、提案及旧配置的执行一致性，没有独立确认 v2 公式的权重。

原始 64 条姿态和六个 logits 均被保存，作者两套协议只在模型最后几行用这六项选择候选。保留原始文件及其散列，把修正后的 v2 选择写在独立的 author-selection 目录。先以 PPU 原精度逐场重现原 v1 和旧 v2 的索引；再按公开的 (10,13,6,14,15,2.1) 计算新 v2 索引，选择行直接从已保存的 64 条实际动作读取。对原生项目的若干真实场景同时复算整模型 predict_step。全部已存的 64 条原生仿真结果可用新索引逐个提取，无需重新推测其回报。学生只使用修正后的赢家列，v1 教师资格按其自身原生回执判断。

[作者脚本](https://github.com/World4Scorer/World4Scorer/blob/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9/tools/inertial_reranking/run_navsim_v2.sh#L35) · [逐场复算入口](../src/edge_world/official_selection.py) · [未经更改的公开候选](../runtime/edge-world-teacher/exports/priority-fit/complete.json)
