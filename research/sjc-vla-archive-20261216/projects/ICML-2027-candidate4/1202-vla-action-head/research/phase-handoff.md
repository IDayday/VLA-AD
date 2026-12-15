# 周额度收尾与在运行的实验

北京时间 2026-12-03 03:50:46，公共脚本报告剩余 14%，上一读数为 15%。本次按负责人规定的午后截止点之前分支结束会话。正式配置和各节点保留，数值以对应完整回执为准。 [阈值事件和队列快照](../records/phase-close.json) · [中文正式报告](../../doc/work-output/1202-vla-action-head/index.html) · [匿名论文与附录工作稿](../paper/build/manuscript.pdf)

## 已经能回答的问题

第一冻结代表在 NAVSIM v1 PDMS、v2 单阶段 ePDMS、NavHard 双阶段 ePDMS 和 HUGSIM 严格 HD-Score 分别为 88.0865、88.2305、28.1127、0.09584。独立的 Qwen-Drive 单前视复现已对 22 个头跑完两套单阶段和两阶段测试。从头训练两个固定种子的 NavHard 等秩减单层为 +2.072 分，按录制重采样 95% 区间 [0.067,3.950]。绝对成绩仍未过线。第一骨干的八配方补充确认在完整 NAVTEST 上也表明，等秩减困难对回归为 −0.182 PDMS 和 −0.089 ePDMS，两项区间覆盖零。 [第一冻结成绩](../records/frozen-navsim-paired.json) · [Qwen 全量结果](../results/qwen-final-v1/complete.json) · [八配方的 v2 原生汇总](../runtime/first-objective-confirmation/scores/v2/complete.json)

真实动作头逐场都可以到达高分库命令的最近邻区域，但实际困难对回归损失在 v1 至少 126/2,048 场、v2 至少 78/2,048 场排除这种选择。收紧训练目标并不必然提高跨场共用策略的实际驾驶分。程序已逐位复验 160,750 条真实读出轨迹，保留宽盒、有限执行器和原生仿真三种不同证据。 [完整证书](../runtime/executable-witness/panel-2048/summary-verified.json) · [独立复核入口](executable-witness-verifier.md)

## DLC 结果如何接续

| 研究项 | 冻结与正式范围 | 后续回执入口 |
| --- | --- | --- |
| NavSafe-∞ | 团队 PPU 移植，280 场同场三臂，S0。原单流及同卡双流真实逐步对照已通过。 | 在 `runtime/navsafe_senior_ppu/runs/formal-s0-v1/complete.json` 查全量可计分分母、实际分及相对自身基线提升。[移交单](../records/navsafe-s0-two-lane-transition/receipt.json) |
| AlpaSim | NuRec 26.01，875 场冻结两臂。保留串行，团队已确认可披露分数。 | 官方汇总归 `records/alpasim-final875-acceptance/acceptance.json`，配对置信区间归 `results/alpasim-frozen-paired/complete.json`。[配置](alpasim.md) |
| 冻结强教师与新 VLA 学生 | DrivoR v1 85k 已导出 85,813 个 TRAIN 命令，18 个前视学生训练完成。固定 v1-rank-s1，隔离项目 TUNE。 | 全量正式结果按 `src/qwen_isolated_final_report.py --family extra` 的独立入口发布。另已安排同一公开非 VLA 教师在 12,146 场逐轨复跑，对照真实学生差距。[教师隔离](extra-teacher-contract.md) · [教师基准实验](extra-teacher-benchmark.md) |
| 原生输入与在线微调 | Qwen 三相机四时刻特征、强教师析因，另有 ReCogDrive 两层 rank32 原图微调。在线实验先做一遍 85,813 场的四格配对，过完整 TUNE 门才增加训练种子并进入正式测试。 | [Qwen 析因](native-teacher-factorial.md) · [已核 16 卡配置的额外开发种子](qwen_native_extra_seeds.md) · [在线四臂与继续条件](online-levels-scaling.md) · [计算队列和计分入口](online-levels-eval-engineering.md) |
| 后续诊断与补充确认 | 第一骨干原 24 个正式头，另有困难对回归的新物理约束。数学实验在 512 场发现至少 20 个新增正例才扩展到 2,048 场。 | 第一项汇总归 `results/first-objective-confirmation/complete.json`。物理诊断归 `runtime/kinematic-cell/panel-512-result/complete.json` 及条件性全量回执。[八配方登记](first-backbone-objective-confirmation.md) · [物理约束登记](kinematic-cell-contract.md) |

初次迭代模拟审稿和两次直接盲审都尚未启动。应等待投稿材料及主指标证据完备，再按隔离机制执行。 [独立审稿流程](../review/harness/NATIVE.md)

第二节点 `dlch36bkb1sl1c3u` 已启用本项目后台接续。云端 Running、真实 16 张 PPU、容器身份、新鲜心跳和任务归属均核实后才绑定。第一节点没有可调度的 8 卡组，原 8 卡 Qwen 任务和其未领取的依赖已保存并换成 16 卡任务。前 8 卡继续原实验，后 8 卡补两个单独报告的开发种子。 [第二节点当前状态](../records/dlc-second-admission/STATE.json) · [节点接续依据](dlc-second-admission.md) · [训练队列迁移回执](../records/native-grid16-queue-transition/receipt.json)
