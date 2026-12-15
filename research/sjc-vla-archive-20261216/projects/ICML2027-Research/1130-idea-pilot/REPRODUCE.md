# 如何复查这项选题

从正式报告的 [数据与决策结果](../doc/work-output/1130-idea-pilot/index.html#evidence) 或下表进入逐项证据。下列相对路径均从本文件所在的任务包起算。共享模型、数据、环境和其他项目源码用只读路径引用。

| 要复查的问题 | 先看 | 可以再查哪一层 |
| --- | --- | --- |
| 同一时刻的相机是否相同，轨迹是否来自真实模型 | [三相机渲染验收](inputs/world-motion/acceptance.json)、[Alpamayo 原生推理验收](results/world-motion-alpa15/acceptance.json) | [锁定的输入清单](inputs/world-motion/manifest.json)、[一个 Qwen 原生输出](results/motion-native/rl/m-36ad052f32ae-middle.json) |
| 四个已知反馈能推出多少新标签 | [新时刻板](results/motion-label-transport/blind54/acceptance.json)、[交叉车道板](results/motion-label-transport/crossing/acceptance.json) | 各板同目录的 `blind-features.npz`、`blind-predictions.npz`、`verified-contacts.npz` 依次为盲输入、三态预测、实际标签 |
| 无法识别的项有没有两种物理解释 | [两求解器与高精度检查](results/motion-symbolic/README.md)、[标准车身示例](results/motion-symbolic/example-passenger.json) | [逐案审计的哈希](results/motion-symbolic/audit-lock.json)、[事后共享位姿边界处理](results/motion-symbolic/shared-acceptance.json)，重新求解时使用独立任务副本 |
| 询问账本与逐条穷举是否公平 | [独立核对](results/delivery-audit/README.md)、[训练集逐案收据](results/motion-certificate-student/training-audit.json) | [纯目标去重和免费送源重合项两种口径](results/delivery-audit/target-accounting.json)、[按序开放的原始账本](results/motion-label-transport/query-traces.json) |
| 真实环境的耗时、背景及偏离路线如何计入 | [168 个原生复核回合](results/world-gap-native-validation/summary.md)、[8 个重建上的在线计时](results/world-native-query/summary.md) | [双臂各自真正执行的次数和时间](results/world-native-query/acceptance.json)、[逐格结果](results/world-native-query/label-parity.json) |
| 真实驾驶学生有无改善 | [128 场景官方结果](results/navsim-motion-transfer/summary.json)、[160 个场景 16 路原生候选](results/navsim-native-bank/summary.json) | [2,560 条官方评分分项](results/navsim-native-bank/official-components.npz)、[160 场景外部核对](results/navsim-native-bank/acceptance.json) |
| 自然风险菜单与场景责任扣分 | [96 个开发行程](results/natural-risk-panel/findings.md)、[33 个新确认行程](results/natural-risk-panel-confirm64/findings.md) | [真实交通体的指定端点](notes/natural-observed-prior.md)、[零／四探测及历史先验](results/natural-observed-prior/summary.json) |
| 相同四个探测的学生 | [学生训练账本](results/natural-sparse-student/training.json)、[全部已锁定的测试选择](results/natural-sparse-student/choices-lock.json) | [场景内排序与官方驾驶指标](results/natural-sparse-student/summary.json)、[无需标签的几何对照](results/natural-sparse-student/posthoc-geometry-baselines.json) |
| 直接改用已知几何是否更好 | [冻结的真几何询问函数](results/independent-review/geometry_plan.py)、[开放接口的调用下界](notes/background-bound.md) | [26 候选的 301 项查问独立复放](results/independent-review/mixed26-geometry-replay.json)、[自然学生相同先验对照](results/natural-sparse-student/prior-control-summary.json) |
| 研究选题和实验先后次序 | [计划](PLAN.md)、[工作日志](WORK_LOG.md) | [已读相关工作](notes/clearance-novelty.md)、[两台 DLC 公共排队观测](monitor/queue-latest.json) |

## 在本 DSW 重算

以下命令使用已落盘的数据，仅重建任务内的派生统计、图或报告。历史盲预测、解盲锁及原生模拟回执保存在原位置。需要重新生成模拟轮次时，先建立独立任务副本并给出新的输出根目录，保留原先的冻结时间与校验和。

```bash
cd /mnt/workspace/ICML2027-Research/1130-idea-pilot
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/env/mpl"
python -B src/motion_target_accounting.py
CUDA_VISIBLE_DEVICES='' python -B src/motion_delivery_audit.py
plot_lib=/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/deps
PYTHONPATH="$plot_lib" python -B src/motion_teacher_figures.py
PYTHONPATH="$plot_lib" python -B src/motion_witness_figure.py
PYTHONPATH="$plot_lib" python -B src/natural_risk_figure.py
python -B src/natural_sparse_student_eval.py
python -B src/natural_sparse_baselines.py
python -B src/natural_student_prior_control.py evaluate
python -B src/report_symbolic_section.py
python -B src/report_natural_risk.py
python -B src/report_observed_prior.py
python -B src/report_binary.py
python -B src/report_forks.py
python -B src/report_fresh_sections.py
python -B src/build_motion_report.py --final
python -B src/final_evidence_audit.py
bash src/check_motion_report.sh
```

独立算术复核只读原始实验，重新汇总每个状态、每个世界的目标数、认证正确性、补问和标签一致性。完整符号复查使用项目内的 Z3、cvc5 和高精度角点投影，运行环境与阶段顺序见[求解记录](results/motion-symbolic/README.md)。RGB 生成、Qwen、Alpamayo、原生环境与 NAVSIM 官方评分分别使用其已有运行环境，精确参数、输入哈希和版本随各自验收文件保存。
