# 一次前视编码学生的独立确认运行

[冻结确认协议](hidden-plan-confirmation-contract.md)沿用既有标准 AgentInput 和已发布的 TRAIN 验证强度。主链直接运行原冻结部署入口，前视候选与推理状态复用 15,859 个已验收的官方当前请求。这次不会再运行图像编码。评分前核对原真 DSW99 中的首四个请求，并检查目标实际 16 个 rank 各八条的候选身份、来源和原基点决策。原生分开执行 v1.1/v2.2。

主链的 13 个真实策略包含 base、self_row、soft_row、teacher_row，各组报告三个单头、两种子均值、三种子均值和实际三头融合。补充链独立运行 14 个真实策略，包括 9 个两成员融合、teacher/direct 的三个单头和真实融合、验证预选最强 self-factor/factor 融合。补充链单卡在相同批形对四条真请求逐项核对原学生和 ValueHead 的原始读出。补充原生评分在主报告后，主链不阻塞于补充链。

- [主 16 卡推理](../evidence/c3-1202-hidden-plan-confirm-infer-v1-submission.json) · [主双版原生](../evidence/c3-1202-hidden-plan-confirm-native-v1-submission.json) · [主报告](../evidence/c3-1202-hidden-plan-confirm-report-v1-submission.json)
- [补充推理](../evidence/c3-1202-hidden-plan-confirm-supp-infer-v1-submission.json) · [补充双版原生](../evidence/c3-1202-hidden-plan-confirm-supp-native-v1-submission.json) · [补充报告](../evidence/c3-1202-hidden-plan-confirm-supp-report-v1-submission.json)
- [原学生冻结来源](../evidence/hidden-plan-v1/selection.json) · [直接价值对照锁定](../evidence/hidden-value-control-v1/selection.json)

主链已验收 15,859 个请求、26 个源采集记录，两版各 13 条策略。真实 self_row 三成员融合从基点 ePDMS 92.1534 提至 92.4981，配对差 +0.3447 点，95% 区间 [0.1868, 0.4639]。无 EC 下降 0.1137 点，95% 区间 [−0.2374, −0.0145]。同容量 soft_row 和 teacher_row 的实际融合分别为 92.4657 和 92.4550，自历史差值仅 +0.0324、+0.0430 点，两个区间均跨零。三单头均值相对基点 +0.3269 点 ePDMS，三个种子的方向一致。确认支持学生读头作用，未建立自历史相对两种强对照的增量。[完整配对分数和区间](../results/hidden-plan-confirmation-v1.json) · [全覆盖](../evidence/native/hidden-plan-confirmation-v1/core/COVERAGE.json)
