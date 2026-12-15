# 项目、代码与报告目录

本页由实际收录的逐文件清单生成。原始项目目录结构保留在 `projects/` 中。

| 项目 | 源码文件 | 研究/开发内容 |
|---|---:|---|
| [Alpamayo](projects/Alpamayo/) | 1137 | Edge多轨迹生成与评分、SFT、闭环RL和跨基准评测。正式高分与旧探索分开保留。 |
| [FrameMate](projects/FrameMate/) | 102 | 实时手机摄影构图助手；Android应用与模型后端源码。 |
| [ICML-2027-candidate3](projects/ICML-2027-candidate3/) | 451 | 历史观测与上一条实际发令对重规划决策的作用；候选研究稿。 |
| [ICML-2027-candidate4](projects/ICML-2027-candidate4/) | 1176 | 仿真动作分数向真实提交策略的转移；Edge生成/评分头与后续探索。 |
| [ICML-Drive-Composition](projects/ICML-Drive-Composition/) | 176 | 保持选路、优化加减速到达时序；研究稿、实验与复现代码。 |
| [ICML2027-Research](projects/ICML2027-Research/) | 381 | 稀疏仿真反馈的可信监督与查询成本；匿名研究稿及内部模拟盲审。 |
| [LoopVLA](projects/LoopVLA/) | 96 | 循环计算位置、深度与续训，以及Super规划/CoC标注；按阶段报告评价。 |
| [Qwen-Drive](projects/Qwen-Drive/) | 212 | IL/RL基线、失败文本校正、表征分析与干预。 |
| [ReCogDrive](projects/ReCogDrive/) | 3225 | 冻结驾驶模型的表征修复、专家路由、成本对照、聚类和核心消融。 |
| [TRACE](projects/TRACE/) | 319 | 关键事件教师接管、教师基准、WorldEngine接口和采集加速；学生训练收益不能由设施验收替代。 |
| [WM_data_synthesis](projects/WM_data_synthesis/) | 223 | 多视角驾驶数据合成及语义/动作一致性质检；保留候选不等于训练收益已验证。 |
| [compute-pool](projects/compute-pool/) | 8 | 高分训练与评测导入的辅助库源码；不包含实际队列状态或凭证。 |

## Alpamayo

- [源码：Alpamayo/1126-edge-single-85/code](projects/Alpamayo/1126-edge-single-85/code/)：97 个文件
- [源码：Alpamayo/1210-edge-navsim-llm-only/stage6/code](projects/Alpamayo/1210-edge-navsim-llm-only/stage6/code/)：95 个文件
- [源码：Alpamayo/1126-navsim-adaptation/code](projects/Alpamayo/1126-navsim-adaptation/code/)：45 个文件
- [源码：Alpamayo/1127-batch4-edge-navsim-posttraining/vendor/alpamayo-recipes-622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2edge_sft/tests](projects/Alpamayo/1127-batch4-edge-navsim-posttraining/vendor/alpamayo-recipes-622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2edge_sft/tests/)：36 个文件
- [源码：Alpamayo/1210-edge-navsim-llm-only/stage5/code](projects/Alpamayo/1210-edge-navsim-llm-only/stage5/code/)：35 个文件
- [源码：Alpamayo/1210-edge-navsim-llm-only/stage4/code](projects/Alpamayo/1210-edge-navsim-llm-only/stage4/code/)：24 个文件
- [源码：Alpamayo/1121-first-baselines/code](projects/Alpamayo/1121-first-baselines/code/)：23 个文件
- [源码：Alpamayo/1214-batch2-edge-navsim-drivor/inertial](projects/Alpamayo/1214-batch2-edge-navsim-drivor/inertial/)：23 个文件
- [源码：Alpamayo/1214-ga-full-navtrain/inertial](projects/Alpamayo/1214-ga-full-navtrain/inertial/)：23 个文件
- [源码：Alpamayo/1214-batch2-edge-navsim-drivor/benchmarks](projects/Alpamayo/1214-batch2-edge-navsim-drivor/benchmarks/)：20 个文件
- [源码：Alpamayo/1214-ga-full-navtrain/benchmarks](projects/Alpamayo/1214-ga-full-navtrain/benchmarks/)：20 个文件
- [源码：Alpamayo/1127-batch4-edge-navsim-posttraining/code](projects/Alpamayo/1127-batch4-edge-navsim-posttraining/code/)：17 个文件

正式报告（HTML下载后打开）：

- [1121-first-baselines/baseline_report.html](<projects/Alpamayo/doc/work-output/1121-first-baselines/baseline_report.html>)
- [1126-edge-single-85/historical-trained-systems.html](<projects/Alpamayo/doc/work-output/1126-edge-single-85/historical-trained-systems.html>)
- [1126-edge-single-85/report.html](<projects/Alpamayo/doc/work-output/1126-edge-single-85/report.html>)
- [1126-navsim-adaptation/report.html](<projects/Alpamayo/doc/work-output/1126-navsim-adaptation/report.html>)
- [1127-batch4-edge-navsim-posttraining/report.html](<projects/Alpamayo/doc/work-output/1127-batch4-edge-navsim-posttraining/report.html>)
- [1127-wod-e2e-adaptation/report.html](<projects/Alpamayo/doc/work-output/1127-wod-e2e-adaptation/report.html>)
- [1127-wod-e2e-feasibility/report.html](<projects/Alpamayo/doc/work-output/1127-wod-e2e-feasibility/report.html>)
- [1208-alpagym-multinode/report.html](<projects/Alpamayo/doc/work-output/1208-alpagym-multinode/report.html>)
- [1208-alpagym-multinode/闭环强化学习汇报.html](<projects/Alpamayo/doc/work-output/1208-alpagym-multinode/闭环强化学习汇报.html>)
- [1208-alpagym-node16/progress-brief.html](<projects/Alpamayo/doc/work-output/1208-alpagym-node16/progress-brief.html>)
- [1208-alpagym-node16/report.html](<projects/Alpamayo/doc/work-output/1208-alpagym-node16/report.html>)
- [1208-alpagym-team-rl/report.html](<projects/Alpamayo/doc/work-output/1208-alpagym-team-rl/report.html>)
- [1208-alpagym-two-node-feasibility/report.html](<projects/Alpamayo/doc/work-output/1208-alpagym-two-node-feasibility/report.html>)
- [1209-alpagym-async-grpo/report.html](<projects/Alpamayo/doc/work-output/1209-alpagym-async-grpo/report.html>)
- [1210-edge-navsim-llm-only/report.html](<projects/Alpamayo/doc/work-output/1210-edge-navsim-llm-only/report.html>)
- [1213-alpasim-single-eval/report.html](<projects/Alpamayo/doc/work-output/1213-alpasim-single-eval/report.html>)
- [1213-batch1-edge-navsim-drivor/report.html](<projects/Alpamayo/doc/work-output/1213-batch1-edge-navsim-drivor/report.html>)
- [1213-hugsim-concurrency/report.html](<projects/Alpamayo/doc/work-output/1213-hugsim-concurrency/report.html>)
- [1213-simscale-super-labeling/report.html](<projects/Alpamayo/doc/work-output/1213-simscale-super-labeling/report.html>)
- [1214-batch2-edge-navsim-drivor/report.html](<projects/Alpamayo/doc/work-output/1214-batch2-edge-navsim-drivor/report.html>)
- [1214-edge-navsim-briefing/report.html](<projects/Alpamayo/doc/work-output/1214-edge-navsim-briefing/report.html>)
- [1214-ga-full-navtrain/report.html](<projects/Alpamayo/doc/work-output/1214-ga-full-navtrain/report.html>)
- [1214-navsafe-eight-fast/report.html](<projects/Alpamayo/doc/work-output/1214-navsafe-eight-fast/report.html>)
- [1214-navsafe-official-eval-optimization/report.html](<projects/Alpamayo/doc/work-output/1214-navsafe-official-eval-optimization/report.html>)

## FrameMate

- [源码：FrameMate/model-backend/tests/unit](projects/FrameMate/model-backend/tests/unit/)：14 个文件
- [源码：FrameMate/model-backend/framing](projects/FrameMate/model-backend/framing/)：12 个文件
- [源码：FrameMate/tests/e2e](projects/FrameMate/tests/e2e/)：11 个文件
- [源码：FrameMate/model-backend/training/subject](projects/FrameMate/model-backend/training/subject/)：7 个文件
- [源码：FrameMate/app/src/main/java/cn/framemate/edit](projects/FrameMate/app/src/main/java/cn/framemate/edit/)：6 个文件
- [源码：FrameMate/model-backend/training/reframing](projects/FrameMate/model-backend/training/reframing/)：6 个文件
- [源码：FrameMate/model-backend/training/reliable](projects/FrameMate/model-backend/training/reliable/)：6 个文件
- [源码：FrameMate/app/src/main/java/cn/framemate/camera](projects/FrameMate/app/src/main/java/cn/framemate/camera/)：5 个文件
- [源码：FrameMate/model-backend/tests/integration](projects/FrameMate/model-backend/tests/integration/)：5 个文件
- [源码：FrameMate/app/src/main/java/cn/framemate/gallery](projects/FrameMate/app/src/main/java/cn/framemate/gallery/)：4 个文件
- [源码：FrameMate/model-backend](projects/FrameMate/model-backend/)：4 个文件
- [源码：FrameMate/app/src/test/java/cn/framemate/camera](projects/FrameMate/app/src/test/java/cn/framemate/camera/)：3 个文件

## ICML-2027-candidate3

- [源码：ICML-2027-candidate3/1202-vla-action-head/src](projects/ICML-2027-candidate3/1202-vla-action-head/src/)：437 个文件
- [源码：ICML-2027-candidate3/1202-vla-action-head/src/native](projects/ICML-2027-candidate3/1202-vla-action-head/src/native/)：10 个文件
- [源码：ICML-2027-candidate3/1202-vla-action-head/paper](projects/ICML-2027-candidate3/1202-vla-action-head/paper/)：1 个文件
- [源码：ICML-2027-candidate3/1202-vla-action-head/paper/edition-g](projects/ICML-2027-candidate3/1202-vla-action-head/paper/edition-g/)：1 个文件
- [源码：ICML-2027-candidate3/1202-vla-action-head/paper/edition-h](projects/ICML-2027-candidate3/1202-vla-action-head/paper/edition-h/)：1 个文件
- [源码：ICML-2027-candidate3/1202-vla-action-head/paper/replanning](projects/ICML-2027-candidate3/1202-vla-action-head/paper/replanning/)：1 个文件

正式报告（HTML下载后打开）：

- [1202-vla-action-head/1206-experiments.html](<projects/ICML-2027-candidate3/doc/work-output/1202-vla-action-head/1206-experiments.html>)
- [1202-vla-action-head/archive-20261203.html](<projects/ICML-2027-candidate3/doc/work-output/1202-vla-action-head/archive-20261203.html>)
- [1202-vla-action-head/archive-20261204T083022Z.html](<projects/ICML-2027-candidate3/doc/work-output/1202-vla-action-head/archive-20261204T083022Z.html>)
- [1202-vla-action-head/index.html](<projects/ICML-2027-candidate3/doc/work-output/1202-vla-action-head/index.html>)
- [1202-vla-benchmark-survey.html](<projects/ICML-2027-candidate3/doc/work-output/1202-vla-benchmark-survey.html>)

## ICML-2027-candidate4

- [源码：ICML-2027-candidate4/1202-vla-action-head/src](projects/ICML-2027-candidate4/1202-vla-action-head/src/)：331 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_external](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_external/)：242 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_target_explore](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_target_explore/)：202 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_evening](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_evening/)：98 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_closed_paper](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_closed_paper/)：38 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_proposals](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_proposals/)：38 个文件
- [源码：ICML-2027-candidate4/1207-simscale-ranked-pair/code](projects/ICML-2027-candidate4/1207-simscale-ranked-pair/code/)：31 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_full_support](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_full_support/)：25 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_world](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_world/)：21 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_cluster](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_cluster/)：14 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_backbone](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_backbone/)：12 个文件
- [源码：ICML-2027-candidate4/1202-vla-action-head/src/edge_hugsim](projects/ICML-2027-candidate4/1202-vla-action-head/src/edge_hugsim/)：12 个文件

正式报告（HTML下载后打开）：

- [1202-vla-action-head/architecture.html](<projects/ICML-2027-candidate4/doc/work-output/1202-vla-action-head/architecture.html>)
- [1202-vla-action-head/index.html](<projects/ICML-2027-candidate4/doc/work-output/1202-vla-action-head/index.html>)
- [1202-vla-action-head/qualifying-combinations.html](<projects/ICML-2027-candidate4/doc/work-output/1202-vla-action-head/qualifying-combinations.html>)
- [1207-ranked-head-selection/index.html](<projects/ICML-2027-candidate4/doc/work-output/1207-ranked-head-selection/index.html>)
- [1207-shared-generator-scorers/index.html](<projects/ICML-2027-candidate4/doc/work-output/1207-shared-generator-scorers/index.html>)
- [1207-simscale-ranked-pair/index.html](<projects/ICML-2027-candidate4/doc/work-output/1207-simscale-ranked-pair/index.html>)
- [1210-navsafe-271011/index.html](<projects/ICML-2027-candidate4/doc/work-output/1210-navsafe-271011/index.html>)

## ICML-Drive-Composition

- [源码：ICML-Drive-Composition/1202-factorial-policy/src](projects/ICML-Drive-Composition/1202-factorial-policy/src/)：40 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/hug](projects/ICML-Drive-Composition/1202-factorial-policy/src/hug/)：24 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/public_recog](projects/ICML-Drive-Composition/1202-factorial-policy/src/public_recog/)：13 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/v2](projects/ICML-Drive-Composition/1202-factorial-policy/src/v2/)：10 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/hug/rankmatched](projects/ICML-Drive-Composition/1202-factorial-policy/src/hug/rankmatched/)：9 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/projection](projects/ICML-Drive-Composition/1202-factorial-policy/src/projection/)：7 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/hug/confirmation](projects/ICML-Drive-Composition/1202-factorial-policy/src/hug/confirmation/)：6 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/hug/iteration](projects/ICML-Drive-Composition/1202-factorial-policy/src/hug/iteration/)：6 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/hug/clock](projects/ICML-Drive-Composition/1202-factorial-policy/src/hug/clock/)：5 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/hug/iteration_ba](projects/ICML-Drive-Composition/1202-factorial-policy/src/hug/iteration_ba/)：5 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/hug/iteration_bba](projects/ICML-Drive-Composition/1202-factorial-policy/src/hug/iteration_bba/)：5 个文件
- [源码：ICML-Drive-Composition/1202-factorial-policy/src/hug/pace](projects/ICML-Drive-Composition/1202-factorial-policy/src/hug/pace/)：5 个文件

正式报告（HTML下载后打开）：

- [1202-factorial-policy/index.html](<projects/ICML-Drive-Composition/doc/work-output/1202-factorial-policy/index.html>)
- [1202-il-retiming/index.html](<projects/ICML-Drive-Composition/doc/work-output/1202-il-retiming/index.html>)

## ICML2027-Research

- [源码：ICML2027-Research/1130-idea-pilot/src](projects/ICML2027-Research/1130-idea-pilot/src/)：195 个文件
- [源码：ICML2027-Research/1201-submission-study/src](projects/ICML2027-Research/1201-submission-study/src/)：81 个文件
- [源码：ICML2027-Research/1201-submission-study/src/smart](projects/ICML2027-Research/1201-submission-study/src/smart/)：17 个文件
- [源码：ICML2027-Research/1201-submission-study/src/nuscenes](projects/ICML2027-Research/1201-submission-study/src/nuscenes/)：15 个文件
- [源码：ICML2027-Research/1201-submission-study/src/native](projects/ICML2027-Research/1201-submission-study/src/native/)：12 个文件
- [源码：ICML2027-Research/1201-blind-review/src](projects/ICML2027-Research/1201-blind-review/src/)：10 个文件
- [源码：ICML2027-Research/1201-submission-study/notes](projects/ICML2027-Research/1201-submission-study/notes/)：9 个文件
- [源码：ICML2027-Research/1201-blind-review/src/fresh_menus](projects/ICML2027-Research/1201-blind-review/src/fresh_menus/)：7 个文件
- [源码：ICML2027-Research/1201-blind-review/src/learning](projects/ICML2027-Research/1201-blind-review/src/learning/)：7 个文件
- [源码：ICML2027-Research/1201-blind-review/results/learning/anonymous-reproduction](projects/ICML2027-Research/1201-blind-review/results/learning/anonymous-reproduction/)：6 个文件
- [源码：ICML2027-Research/1130-idea-pilot/results/independent-review](projects/ICML2027-Research/1130-idea-pilot/results/independent-review/)：4 个文件
- [源码：ICML2027-Research/1201-blind-review/src/gap_axis](projects/ICML2027-Research/1201-blind-review/src/gap_axis/)：4 个文件

正式报告（HTML下载后打开）：

- [1130-idea-pilot/index.html](<projects/ICML2027-Research/doc/work-output/1130-idea-pilot/index.html>)
- [1201-blind-review/index.html](<projects/ICML2027-Research/doc/work-output/1201-blind-review/index.html>)
- [1201-submission-study/index.html](<projects/ICML2027-Research/doc/work-output/1201-submission-study/index.html>)

## LoopVLA

- [源码：LoopVLA/1207-batch2-super-navsim-labeling/code](projects/LoopVLA/1207-batch2-super-navsim-labeling/code/)：57 个文件
- [源码：LoopVLA/1207-batch1-loop-adaptation/phase2-depth-study/code](projects/LoopVLA/1207-batch1-loop-adaptation/phase2-depth-study/code/)：24 个文件
- [源码：LoopVLA/1207-batch1-loop-adaptation/code](projects/LoopVLA/1207-batch1-loop-adaptation/code/)：15 个文件

正式报告（HTML下载后打开）：

- [1207-batch1-loop-adaptation/report.html](<projects/LoopVLA/doc/work-output/1207-batch1-loop-adaptation/report.html>)
- [1207-batch2-super-navsim-labeling/report.html](<projects/LoopVLA/doc/work-output/1207-batch2-super-navsim-labeling/report.html>)
- [1208-two-batch-briefing/report.html](<projects/LoopVLA/doc/work-output/1208-two-batch-briefing/report.html>)

## Qwen-Drive

- [源码：Qwen-Drive/1127-batch2-rl-v1-text-correction/phase4/code](projects/Qwen-Drive/1127-batch2-rl-v1-text-correction/phase4/code/)：79 个文件
- [源码：Qwen-Drive/1128-batch4-rl-representation-intervention/code](projects/Qwen-Drive/1128-batch4-rl-representation-intervention/code/)：32 个文件
- [源码：Qwen-Drive/1127-batch2-rl-v1-text-correction/phase3/code](projects/Qwen-Drive/1127-batch2-rl-v1-text-correction/phase3/code/)：30 个文件
- [源码：Qwen-Drive/1126-batch1-baseline/code](projects/Qwen-Drive/1126-batch1-baseline/code/)：21 个文件
- [源码：Qwen-Drive/1125-qwen_drive_integration/code](projects/Qwen-Drive/1125-qwen_drive_integration/code/)：17 个文件
- [源码：Qwen-Drive/1127-batch2-rl-v1-text-correction/code](projects/Qwen-Drive/1127-batch2-rl-v1-text-correction/code/)：10 个文件
- [源码：Qwen-Drive/1127-batch2-rl-v1-text-correction/phase2/code](projects/Qwen-Drive/1127-batch2-rl-v1-text-correction/phase2/code/)：9 个文件
- [源码：Qwen-Drive/1128-batch3-rl-representation-analysis/phase2/code](projects/Qwen-Drive/1128-batch3-rl-representation-analysis/phase2/code/)：8 个文件
- [源码：Qwen-Drive/1128-batch3-rl-representation-analysis/code](projects/Qwen-Drive/1128-batch3-rl-representation-analysis/code/)：6 个文件

正式报告（HTML下载后打开）：

- [1125-qwen_drive_integration/index.html](<projects/Qwen-Drive/doc/work-output/1125-qwen_drive_integration/index.html>)
- [1126-batch1-baseline/index.html](<projects/Qwen-Drive/doc/work-output/1126-batch1-baseline/index.html>)
- [1127-batch2-rl-v1-text-correction/index.html](<projects/Qwen-Drive/doc/work-output/1127-batch2-rl-v1-text-correction/index.html>)
- [1128-batch4-rl-representation-intervention/index.html](<projects/Qwen-Drive/doc/work-output/1128-batch4-rl-representation-intervention/index.html>)

## ReCogDrive

- [源码：ReCogDrive/1115-cold_start_posttraining_comparison_batch22/code](projects/ReCogDrive/1115-cold_start_posttraining_comparison_batch22/code/)：226 个文件
- [源码：ReCogDrive/1102-repair_framework_consolidation_batch13/code](projects/ReCogDrive/1102-repair_framework_consolidation_batch13/code/)：220 个文件
- [源码：ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_new_controls_v1/code](projects/ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_new_controls_v1/code/)：144 个文件
- [源码：ReCogDrive/1102-repair_framework_consolidation_batch13/stage3d_native_core_space_v1/code](projects/ReCogDrive/1102-repair_framework_consolidation_batch13/stage3d_native_core_space_v1/code/)：141 个文件
- [源码：ReCogDrive/1102-repair_framework_consolidation_batch13/stage3c_space_end_to_end/code](projects/ReCogDrive/1102-repair_framework_consolidation_batch13/stage3c_space_end_to_end/code/)：136 个文件
- [源码：ReCogDrive/1113-minimal_repair_workflow_cost_batch21/code](projects/ReCogDrive/1113-minimal_repair_workflow_cost_batch21/code/)：134 个文件
- [源码：ReCogDrive/1106-il_v2_core_ablations_batch16/code](projects/ReCogDrive/1106-il_v2_core_ablations_batch16/code/)：128 个文件
- [源码：ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_vlm_posttraining_distillation_v1/code](projects/ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_vlm_posttraining_distillation_v1/code/)：119 个文件
- [源码：ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/code](projects/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/code/)：118 个文件
- [源码：ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_paper_supplement_v1/code](projects/ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_paper_supplement_v1/code/)：116 个文件
- [源码：ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_core_posttraining_long_budget_v1/code](projects/ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_core_posttraining_long_budget_v1/code/)：80 个文件
- [源码：ReCogDrive/1119-il_v2_repair_clustering_batch23/code](projects/ReCogDrive/1119-il_v2_repair_clustering_batch23/code/)：74 个文件

正式报告（HTML下载后打开）：

- [1027-representation_research_briefing/representation_repair_briefing_v2.html](<projects/ReCogDrive/doc/work-output/1027-representation_research_briefing/representation_repair_briefing_v2.html>)
- [1027-route_information_diagnosis_batch7/route_information_diagnosis.html](<projects/ReCogDrive/doc/work-output/1027-route_information_diagnosis_batch7/route_information_diagnosis.html>)
- [1027-route_information_diagnosis_batch7/route_information_stage2.html](<projects/ReCogDrive/doc/work-output/1027-route_information_diagnosis_batch7/route_information_stage2.html>)
- [1027-route_information_diagnosis_batch7/route_information_stage3.html](<projects/ReCogDrive/doc/work-output/1027-route_information_diagnosis_batch7/route_information_stage3.html>)
- [1027-route_information_diagnosis_batch7/route_information_stage4.html](<projects/ReCogDrive/doc/work-output/1027-route_information_diagnosis_batch7/route_information_stage4.html>)
- [1027-route_information_diagnosis_batch7/route_information_stage5.html](<projects/ReCogDrive/doc/work-output/1027-route_information_diagnosis_batch7/route_information_stage5.html>)
- [1028-drivor_trajectory_selection_batch8/drivor_trajectory_selection_stage1.html](<projects/ReCogDrive/doc/work-output/1028-drivor_trajectory_selection_batch8/drivor_trajectory_selection_stage1.html>)
- [1028-drivor_trajectory_selection_batch8/drivor_trajectory_selection_stage2.html](<projects/ReCogDrive/doc/work-output/1028-drivor_trajectory_selection_batch8/drivor_trajectory_selection_stage2.html>)
- [1102-navsim_v2_epdms_evaluation/navsim_v2_epdms.html](<projects/ReCogDrive/doc/work-output/1102-navsim_v2_epdms_evaluation/navsim_v2_epdms.html>)
- [1102-repair_framework_consolidation_batch13/stage0_sources_and_protocol.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage0_sources_and_protocol.html>)
- [1102-repair_framework_consolidation_batch13/stage10_single_expert_control.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage10_single_expert_control.html>)
- [1102-repair_framework_consolidation_batch13/stage1_reproducible_workflow.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage1_reproducible_workflow.html>)
- [1102-repair_framework_consolidation_batch13/stage2_strength_and_main_results.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage2_strength_and_main_results.html>)
- [1102-repair_framework_consolidation_batch13/stage3_representation_ablations.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage3_representation_ablations.html>)
- [1102-repair_framework_consolidation_batch13/stage3b_selection_bridge.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage3b_selection_bridge.html>)
- [1102-repair_framework_consolidation_batch13/stage3c_space_end_to_end.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage3c_space_end_to_end.html>)
- [1102-repair_framework_consolidation_batch13/stage3d_native_core_space.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage3d_native_core_space.html>)
- [1102-repair_framework_consolidation_batch13/stage4_epdms_transfer.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage4_epdms_transfer.html>)
- [1102-repair_framework_consolidation_batch13/stage4b_il_pdms_transfer.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage4b_il_pdms_transfer.html>)
- [1102-repair_framework_consolidation_batch13/stage5_synthetic_rl.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage5_synthetic_rl.html>)
- [1102-repair_framework_consolidation_batch13/stage6_repair_after_synthetic_rl.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage6_repair_after_synthetic_rl.html>)
- [1102-repair_framework_consolidation_batch13/stage7_deployment_cost.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage7_deployment_cost.html>)
- [1102-repair_framework_consolidation_batch13/stage7_final_summary.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage7_final_summary.html>)
- [1102-repair_framework_consolidation_batch13/stage8_multi_expert_capacity.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/stage8_multi_expert_capacity.html>)
- [1102-repair_framework_consolidation_batch13/supplement_candidate_order.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_candidate_order.html>)
- [1102-repair_framework_consolidation_batch13/supplement_il_native_scorer_transfer.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_il_native_scorer_transfer.html>)
- [1102-repair_framework_consolidation_batch13/supplement_il_no_scoring_scene.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_il_no_scoring_scene.html>)
- [1102-repair_framework_consolidation_batch13/supplement_il_v2_best_single_expert.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_il_v2_best_single_expert.html>)
- [1102-repair_framework_consolidation_batch13/supplement_il_v2_e2e.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_il_v2_e2e.html>)
- [1102-repair_framework_consolidation_batch13/supplement_il_v2_single_center.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_il_v2_single_center.html>)
- [1102-repair_framework_consolidation_batch13/supplement_rl_native_scorer_transfer.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_rl_native_scorer_transfer.html>)
- [1102-repair_framework_consolidation_batch13/supplement_rl_no_scoring_scene.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_rl_no_scoring_scene.html>)
- [1102-repair_framework_consolidation_batch13/supplement_rl_untrained_auxiliary.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_rl_untrained_auxiliary.html>)
- [1102-repair_framework_consolidation_batch13/supplement_scoring_scene_pair.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_scoring_scene_pair.html>)
- [1102-repair_framework_consolidation_batch13/supplement_scoring_scene_pair_matched_ego.html](<projects/ReCogDrive/doc/work-output/1102-repair_framework_consolidation_batch13/supplement_scoring_scene_pair_matched_ego.html>)
- [1102-representation_repair_briefing_batch12/representation_repair_briefing.html](<projects/ReCogDrive/doc/work-output/1102-representation_repair_briefing_batch12/representation_repair_briefing.html>)
- [1102-single_front_repair_advancement_batch12/stage1_coverage_and_selection_diagnosis.html](<projects/ReCogDrive/doc/work-output/1102-single_front_repair_advancement_batch12/stage1_coverage_and_selection_diagnosis.html>)
- [1102-single_front_repair_advancement_batch12/stage2_expert_library.html](<projects/ReCogDrive/doc/work-output/1102-single_front_repair_advancement_batch12/stage2_expert_library.html>)
- [1102-single_front_repair_advancement_batch12/stage3_synthetic_data.html](<projects/ReCogDrive/doc/work-output/1102-single_front_repair_advancement_batch12/stage3_synthetic_data.html>)
- [1102-single_front_repair_advancement_batch12/stage4_selection_and_relations.html](<projects/ReCogDrive/doc/work-output/1102-single_front_repair_advancement_batch12/stage4_selection_and_relations.html>)
- [1102-single_front_repair_advancement_batch12/stage5_integration_and_delivery.html](<projects/ReCogDrive/doc/work-output/1102-single_front_repair_advancement_batch12/stage5_integration_and_delivery.html>)
- [1106-il_v2_core_ablations_batch16/ablation_comprehensive.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html>)
- [1106-il_v2_core_ablations_batch16/ablation_summary.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_core_ablations_batch16/ablation_summary.html>)
- [1106-il_v2_core_ablations_batch16/dimension_and_expert_count.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_core_ablations_batch16/dimension_and_expert_count.html>)
- [1106-il_v2_core_ablations_batch16/frontend_ablations.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_core_ablations_batch16/frontend_ablations.html>)
- [1106-il_v2_core_ablations_batch16/random_grouping_analysis.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_core_ablations_batch16/random_grouping_analysis.html>)
- [1106-il_v2_core_ablations_batch16/selection_ablations.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_core_ablations_batch16/selection_ablations.html>)
- [1106-il_v2_expert_commonality_batch17/expert_commonality_k8_k32_comparison.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_expert_commonality_batch17/expert_commonality_k8_k32_comparison.html>)
- [1106-il_v2_k32_cross_benchmark_evaluation/il_v2_k32_cross_benchmark.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_k32_cross_benchmark_evaluation/il_v2_k32_cross_benchmark.html>)
- [1106-il_v2_k32_cross_benchmark_evaluation/il_v2_k32_deployment.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_k32_cross_benchmark_evaluation/il_v2_k32_deployment.html>)
- [1106-il_v2_k32_cross_benchmark_evaluation/k32_main_workflow.html](<projects/ReCogDrive/doc/work-output/1106-il_v2_k32_cross_benchmark_evaluation/k32_main_workflow.html>)
- [1110-posttrained_base_repair_workflow_batch19/stage1_posttrained_base_repair.html](<projects/ReCogDrive/doc/work-output/1110-posttrained_base_repair_workflow_batch19/stage1_posttrained_base_repair.html>)
- [1110-posttrained_base_repair_workflow_batch19/stage2_route_representatives_repair.html](<projects/ReCogDrive/doc/work-output/1110-posttrained_base_repair_workflow_batch19/stage2_route_representatives_repair.html>)
- [1110-posttraining_and_regression_briefing/posttraining_and_regression_briefing.html](<projects/ReCogDrive/doc/work-output/1110-posttraining_and_regression_briefing/posttraining_and_regression_briefing.html>)
- [1110-related_work_reproduction_batch20/related_work_reproduction_and_regression.html](<projects/ReCogDrive/doc/work-output/1110-related_work_reproduction_batch20/related_work_reproduction_and_regression.html>)
- [1113-minimal_repair_workflow_cost_batch21/inference_cost.html](<projects/ReCogDrive/doc/work-output/1113-minimal_repair_workflow_cost_batch21/inference_cost.html>)
- [1113-minimal_repair_workflow_cost_batch21/literature_cost_survey.html](<projects/ReCogDrive/doc/work-output/1113-minimal_repair_workflow_cost_batch21/literature_cost_survey.html>)
- [1113-minimal_repair_workflow_cost_batch21/minimal_workflow_cost.html](<projects/ReCogDrive/doc/work-output/1113-minimal_repair_workflow_cost_batch21/minimal_workflow_cost.html>)
- [1115-cold_start_posttraining_comparison_batch22/cold_start_comparison.html](<projects/ReCogDrive/doc/work-output/1115-cold_start_posttraining_comparison_batch22/cold_start_comparison.html>)
- [1119-appendix_d_visual_evidence/qualitative_routing.html](<projects/ReCogDrive/doc/work-output/1119-appendix_d_visual_evidence/qualitative_routing.html>)
- [1119-il_v2_repair_clustering_batch23/repair_clustering.html](<projects/ReCogDrive/doc/work-output/1119-il_v2_repair_clustering_batch23/repair_clustering.html>)
- [1119-training_cost_comparison/training_cost_comparison.html](<projects/ReCogDrive/doc/work-output/1119-training_cost_comparison/training_cost_comparison.html>)

## TRACE

- [源码：TRACE/1215-worldengine/code](projects/TRACE/1215-worldengine/code/)：46 个文件
- [源码：TRACE/1215-worldengine/tests](projects/TRACE/1215-worldengine/tests/)：33 个文件
- [源码：TRACE/1215-worldengine-throughput/checks/we1215-mine-prefork-04/code](projects/TRACE/1215-worldengine-throughput/checks/we1215-mine-prefork-04/code/)：21 个文件
- [源码：TRACE/1215-worldengine-throughput/code](projects/TRACE/1215-worldengine-throughput/code/)：21 个文件
- [源码：TRACE/1215-worldengine-throughput/tuning/candidate/code](projects/TRACE/1215-worldengine-throughput/tuning/candidate/code/)：21 个文件
- [源码：TRACE/1215-worldengine-throughput/checks/we1215-mine-stream-03/code](projects/TRACE/1215-worldengine-throughput/checks/we1215-mine-stream-03/code/)：19 个文件
- [源码：TRACE/1215-worldengine-throughput/checks/we1215-eval16-02/code](projects/TRACE/1215-worldengine-throughput/checks/we1215-eval16-02/code/)：16 个文件
- [源码：TRACE/1215-worldengine-throughput/checks/we1215-eval16-serial/code](projects/TRACE/1215-worldengine-throughput/checks/we1215-eval16-serial/code/)：16 个文件
- [源码：TRACE/1215-worldengine-throughput/checks/we1215-mine16-02/code](projects/TRACE/1215-worldengine-throughput/checks/we1215-mine16-02/code/)：16 个文件
- [源码：TRACE/1215-worldengine-throughput/tuning/baseline/code](projects/TRACE/1215-worldengine-throughput/tuning/baseline/code/)：16 个文件
- [源码：TRACE/1210-batch1-pufferdrive_teacher/code](projects/TRACE/1210-batch1-pufferdrive_teacher/code/)：15 个文件
- [源码：TRACE/1215-worldengine-throughput/checks/we1215-eval16-01/code](projects/TRACE/1215-worldengine-throughput/checks/we1215-eval16-01/code/)：15 个文件

正式报告（HTML下载后打开）：

- [1210-batch1-pufferdrive_teacher/report.html](<projects/TRACE/doc/work-output/1210-batch1-pufferdrive_teacher/report.html>)
- [1210-privileged-teacher-feasibility/report.html](<projects/TRACE/doc/work-output/1210-privileged-teacher-feasibility/report.html>)
- [1215-navsim_trajectories/report.html](<projects/TRACE/doc/work-output/1215-navsim_trajectories/report.html>)
- [1215-worldengine-throughput/report.html](<projects/TRACE/doc/work-output/1215-worldengine-throughput/report.html>)
- [1215-worldengine/report.html](<projects/TRACE/doc/work-output/1215-worldengine/report.html>)

## WM_data_synthesis

- [源码：WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code/phase3](projects/WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code/phase3/)：93 个文件
- [源码：WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code](projects/WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code/)：55 个文件
- [源码：WM_data_synthesis/1211-batch1-edge_six_view_synthesis/code](projects/WM_data_synthesis/1211-batch1-edge_six_view_synthesis/code/)：21 个文件
- [源码：WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code/phase4](projects/WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code/phase4/)：20 个文件
- [源码：WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code/phase6](projects/WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code/phase6/)：20 个文件
- [源码：WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code/phase5](projects/WM_data_synthesis/1212-batch2-navsafe_video_synthesis/code/phase5/)：9 个文件
- [源码：WM_data_synthesis/1211-batch1-edge_six_view_synthesis/code/phase3](projects/WM_data_synthesis/1211-batch1-edge_six_view_synthesis/code/phase3/)：5 个文件

正式报告（HTML下载后打开）：

- [1212-batch2-navsafe_video_synthesis/report.html](<projects/WM_data_synthesis/doc/work-output/1212-batch2-navsafe_video_synthesis/report.html>)

## compute-pool

- [源码：compute-pool/poollib](projects/compute-pool/poollib/)：8 个文件
