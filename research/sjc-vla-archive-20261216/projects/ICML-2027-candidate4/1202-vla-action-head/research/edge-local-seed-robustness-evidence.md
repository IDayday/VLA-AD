# 插值效果跨五套冻结生成器复核

保持 0.008 两列阈值、三分之一插值、4 米与 0.35 弧度门，使用每套生成器原有的双列评分器。271012 是相同主训练方案的第二个生成器，用其独立训练的原生和软分混合评分。另四套使用各自训练的软分评分器。保持原 B 总体提名。[原登记](edge-local-seed-robustness.md) · [权重和预注册签名](../runtime/edge-local-consensus/seed-robustness/frozen-policy.json)

| 271012 的动作规则 | C PDMS | C ePDMS | NAVTEST PDMS | NAVTEST ePDMS |
| --- | ---: | ---: | ---: | ---: |
| 同阈值硬近邻 | 93.573 | 90.644 | 93.475 | 91.702 |
| 门内向 DrivoR 插值 | 93.893 | 91.271 | 93.772 | 92.193 |
| 总向 DrivoR 插值 | 93.852 | 91.270 | 93.908 | 92.340 |

在 C 和 NAVTEST 两版评分上，五个生成器的无门插值均高于各自的同阈值硬行为选择，20 个配对区间下限均为正。正式 NAVTEST 上，取消门限也在五个生成器和两个协议的10个配对区间中均为正。271012 在 C 的无门减门内约为 −0.041 [−0.170, 0.070] PDMS 和 −0.001 [−0.176, 0.172] ePDMS，两区间包含零。这些对比共用相同录制，彼此相关。[逐种子配对 C](../runtime/edge-local-consensus/seed-robustness/confirm/paired.json) · [逐种子配对 NAVTEST](../runtime/edge-local-consensus/seed-robustness/TEST/paired.json)

C 覆盖 6,895 场、23 个录制，含跨帧舒适有效值 5,750。NAVTEST 覆盖 12,146 场、44 个录制，含跨帧舒适有效值 10,040。两版协议各自读取相同逐场预测。最初 C 的公共 CLI 限制只接受 TUNE 子面板，保留该失败和原预测，复跑仅切换到支持已签 C 全量面板的同一原生评分库入口。[C 入口](../src/edge_evening/local_seed_source_native.py) · [执行和配对](../src/edge_evening/local_seed_robustness.py)
