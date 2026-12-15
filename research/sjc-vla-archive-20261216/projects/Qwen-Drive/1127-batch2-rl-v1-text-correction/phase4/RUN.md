# 运行、计数和恢复

所有路径相对本阶段。本阶段只在第三阶段已冻结、仍未通过的 A 类场景上找新增校正文。清单在 `work/roster.json`，此前 91 对使用 `../phase3/work/accepted-pairs.json` 和重放索引。实际门槛由 `../phase3/code/criteria.py` 实现。在项目运行环境内执行，单卡绑定 0，四个常驻推理进程和三个 CPU 评分进程共用持久队列。

- 审阅者的提案可由 `python -B code/state.py TOKEN PROPOSAL.json` 幂等提交。正式请求、推理、分项及决策在 `work/jobs/TOKEN/序号/`。
- `code/service.py` 执行正式及搜索任务。输入预处理、逐 token 强制重放、冻结 RL 动作头、原噪声、八点提交与官方评分都复用前阶段。快速搜索候选仅在 `work/screen/` 产生；其中评分不能计入累计配对。
- `code/feasibility.py` 将在线动作轨迹与经验证的离线参考分成沿路和横向/航向两部分，各自或共同调整后用官方单候选评分。`code/frontier.py` 比较已有正式稿在同一时域与参考的差距。参考从不替代正文中的视觉依据。
- `code/card_search.py --watch`、`code/screen_search.py`、`code/sequence_search.py` 和 `code/boundary_search.py` 负责调度核实过的场景事实、动作以及有条件的不同阶段，并把预筛入围稿提交正式重放。支持语义的最终回执由独立核图者记录在 `work/audit/TOKEN/序号.json`。
- `code/ledger.py --watch` 从正式服务提交完成日志、评分及独立核对结果更新 `work/status.json`、`work/accepted-pairs.json` 和 `work/replay-index.json`。每份入选稿都会重算三种子门槛、核对输入与噪声摘要、结束 token 和实际提交轨迹。达到 200 个独立场景后产生 `work/target-reached` 停止新提交。
- 发布章节用 `python -B code/report_campaign.py`，再执行批次的 `code/publish.py` 将其合并到正式 HTML。历史阶段的计数各自保留。
