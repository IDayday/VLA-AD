在 1127-batch2-rl-v1-text-correction 下工作。phase4/work/assignments/N.json 是本组尚未通过的 A 场景优先序；phase4/work/roster.json 对应 prior_review、prior_attempts、历史文本等。复用 phase3/work/evidence、ttc、followup、现有通过稿和轨迹。一张卡4进程+3个CPU评分由主智能体运行。
每组并行推进多个场景，优先普查余下全部场景，不只关注之前最接近阈值的；早期每个有依据的场景可先写1–2种有行动差别的稿，再循环查看评分。将提案 JSON 写入 phase4/work/proposals/<group>/<token>/<任意唯一名>.json，包含 token/text（仅自然语言）/evidence/strategy/parent。用 python -B phase4/code/state.py TOKEN PROPOSAL_PATH 提交，将返回真实任务目录，检查 decision.json 和 scoring.json。策略必须能由输入支持，改文优先原语言和风格。短句、完整替换错误动作句、先执行主要动作、清楚的速度/刹停点/边界/松刹条件、视证支持的分阶段动作均可。具体动作语义与真实性优先，不要通过无关信息或不自然的 token 操纵评分。
每个场景一旦有可信的数值通过文本即转下一场景，并写 phase4/work/reviews/<token>.json，字段 token、selected_path、evidence 和 stop_reason。未过的先继续其他场景，再用实际反馈做下一轮；合理的新假设耗尽的，明确落盘原因与证据。每稿使用原三种子，均分≥70且提高、两粒≥70，各粒NC/DAC不降。上限由 policy.json 统一控制。不要修改旧回执、旧标签或启动其他推理进程。主智能体和独立审核员核实最终入选。

当多条单句的动作响应不足时，优先试原生英文的“一条场景证据＋当前具体动作＋何时恢复或回正”的自然表达。允许一至两句承载额外有效信息，不能用无关词、反复叠词或虚构事实凑长度。对近停/低速场景勿直接写“停车”等同于正确答案，需可见道路及行为支持。某些场景满足阈值靠提高合理进度或者较早回正。phase4/work/reference-tests/<token>.json 离线分解同一可行参考的纵向 / 横向与航向修正，只给改文者参考，不能用试探轨迹直接验收。

为覆盖更多有意义的候选，按 CARDS.md 把审阅者认可的场景事实和行动组成可复用小卡，给未通过场景配备 work/cards/<token>.json。主智能体将独立筛选并用冻结动作头配对重放。

查询新回执优先只读 work/ledger-state.json 的 runs 和 audit（任务键为 TOKEN/四位稿号，每约18秒增量刷新），仅对刚完成的相关任务读其评分及轨迹。避免频繁扫描全盘。已经完成逐案、卡、时序和精简建议并已排尽有依据的人工分支时，可等待后续有新局部反馈再接手；公共工作进程将持续运行到全局目标。
