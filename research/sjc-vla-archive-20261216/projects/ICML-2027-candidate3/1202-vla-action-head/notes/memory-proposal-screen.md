# 固定历史候选支持筛查记录

先冻结 [研究协议](memory-proposal-screen-contract.md)，SHA-256 为 `dfda09d76de92376d9bf333bfceca954b5147998d1110f5b11dee21af9ce2bc1`。以现有标准 AgentInput 构造当前及上一策略的输入。当前动作共享 8,192 个粗分，原 K64 完整包含于同池的 M192。每条真实预算策略独立执行被调用 fine 层的候选宽度检查。v1.1 和 v2.2 分别加载各自原生环境，向量重算后以原生单轨迹核验所选动作及固定边界动作。TUNE 开发评分仅处理实际已选动作。

DSW 四个官方输入的原 K64 ID、分值、默认动作与上一命令同既有标准 AgentInput 输出逐位相同。通过原生 EC 布尔函数核对。两个 β 和三个头共计 15 次真实宽度 64、3 次真实宽度 192，GPU 22.9 秒，峰值分配 7.89 GB。两版均完整重算 768 个候选，分别 20 个独立原生单轨迹核验，最大误差为零。这四个请求仅用于接口、形状、运行时和一致性验收。[单卡证据](../evidence/memory-proposal-screen-dsw-v1.json)

TRAIN 128 在 12 个源采集 session、52 个日志内取自固定入口，两版缓存均完整。预先提交绑定 DLC 的真 16 卡推理及两个 CPU 原生作业。报告按冻结公式生成晋级判定。独立 CPU 状态作业仅在 UPGRADE 时提交 1,577 个 TUNE-dev 请求，STOP 写终止收据。[16 卡候选提取](../evidence/c3-1202-memory-proposal-audit-16-v1-submission.json) · [v1.1](../evidence/c3-1202-memory-proposal-audit-v1-native-v1-submission.json) · [v2.2](../evidence/c3-1202-memory-proposal-audit-v2-native-v1-submission.json) · [晋级报告](../evidence/c3-1202-memory-proposal-audit-report-v1-submission.json) · [门后分支](../evidence/c3-1202-memory-proposal-audit-dispatch-v1-submission.json)

真 16 卡已验收 128 个请求，各卡 8 行，128 个合法前项，候选唯一性逐行通过。38.15 秒节点墙时、7.89 GB 单卡峰值，16 个 rank 的实际 fine 调用宽度一致。[多卡工程收据](../evidence/memory-proposal-screen-dlc16-v1.json)

- [候选选择](../src/memory_proposal_screen.py) · [两版原生重算](../src/memory_proposal_native.py) · [配对统计与晋级](../src/memory_proposal_report.py) · [固定队列入口](../src/memory_proposal_queue.py)
