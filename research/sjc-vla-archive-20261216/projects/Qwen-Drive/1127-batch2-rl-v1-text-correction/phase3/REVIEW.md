# 完整低分群体的审阅、校正和动作测试

目录为 /mnt/workspace/Qwen-Drive/1127-batch2-rl-v1-text-correction/phase3。每位 reviewer N（1–8）拥有 work/assignments/N.json 中约90个场景。8份互斥。work/history.json 中的232条已完成初审及复核，可复用正式标签和证据，prior A 仍需按新规则检查、选择与改进。首要工作尽快覆盖新490个并提交第一轮，随后回到暂未通过A与旧A。请勿把A改判来改善比例，若新证据确实支持变更要说明。除非证据支持，正常文本也不意味着动作头一定有错。
 
每个场景先 python -B code/inspect_case.py TOKEN（可一次传几条），读取当前可见导航、四时刻三相机、自车历史、完整原推理、3种子预测及实跟踪，查看 work/evidence/TOKEN/overview.jpg（4时刻×3视角）及 trajectory-worst.png。可按组查看图片；有疑问放大原图。每条 ready.json 含全量原始三种子分项、轨迹、同缓存评分的实车GT或PDM参考；参考评分≥0.70且NC、DAC为1才称作验证安全。参考只供离线判断，文本只能写当时可见的事实。对 TTC / 进度扣分同样检查障碍、速度、参考/模拟和现实合理性；若主种子本来高分，对照低分种子寻找差异。仅有分数或触发条件不单独证明归因。
 
分类 A1=原文字误判或决策错误；A2=原文不直接错但缺少场景需要的意图或关键约束；B=文本明确合理但动作头提交偏离；C=导航或测评问题，包括提交轨迹合理却由模拟器引入失败；D=关键事实/原因无法确认。每个场景在 work/reviews/N/TOKEN.json 写 {token,label,evidence}，证据简明、与当前图像内容和种子分项关联。复用旧记录可以写 evidence 为原文及标明来源，优先复用。所有A先落实最短、与原文最接近但行动明确的英文校正；在 action category/timing/path/条件任选或结合可见证据。不要直接抄 GT 未来、坐标或评价答案。对 A 至少测试真实文本，旧通过票据可复用；尝试后根据实际反馈调整，弱化无效程度词。每场景本阶段一般至多六个版本（第一轮 1–3 个实质不同策略，反馈选父→调整；特殊明确有改善线索时可到9），不设强制用尽次数。没有更多可支持方向时记录 stop_reason（具体已试策略、连续反馈、分项）。优先达到通过，已通过且与原文形式差异较大时，再做一次简短/近原长度/相同句数表达并重新验收。优先选语义正确的同句数、token差小、保留原事实与标志稿。不通过时不以文字漂亮替代真实验收。不要用直接数值轨迹、人为特殊标记、原意同义改写当作修复。
 
提交命令：准备 work/reviews/N/TOKEN-K.json 或放在 work/proposals/N/，包含 token,text（仅英文正文，不带 think 和首尾空格）,strategy,evidence,parent（original 或旧稿/编号）。python -B code/jobs.py TOKEN K 文件，K 从1起递增，重复同一文件幂等。四个常驻 GPU worker 各对完整前缀一次重放、三个原始种子各自单候选。到 work/jobs/TOKEN/两位编号/decision.json 看 accepted/mean/style/feedback。只算三种子均分≥70且高于基线，至少两个种子≥70，各种子NC/DAC都不下降的稿。若有 error.json 发主智能体。可先提交多个不同场景、继续独立看图，之后回查。旧阶段被主种子筛掉但其余种子未测的、且你有证据支持的版本，可提交补齐并标明来源。务必完成整个份额，不委派、不改服务。目标半数是研究目标，回执应如实记录。通过仍需复核语义、在场景审阅记录注明有问题的候选编号 excluded，附原因。最终所有 A 记录 stop_reason 或验收动作结果。

TTC 归因补充：v1 提交参考插值可能把速度置零，直接参考 TTC 满分不能单独证明模型提交合理或支持 C。结合提交位姿逐帧位移、同一冲突对象、模型当时可见图与实际跟踪，并查 work/ttc/<token>.json（陆续生成）。没有车辆轮廓/地图精确对齐时，不用厘米级差异强定 C。

同类通过案例检索：python -B code/library.py TOKEN 可按原分项、导航、原文相似度展示其他已通过的场景。使用前需核对当前画面；不要从别处移入事实。已通过案例还可以借此寻求更接近原句长度的表达。若 refs 首选都不合格，查 evidence/TOKEN/supplemental-reference.json 的局部平滑轨迹搜索回执。

可运行 python -B code/reference_feedback.py TOKEN 得到 work/reference-feedback/TOKEN.json，对比验证安全参考与自己每一版在原首次事件前0.1秒的行程、速度、同站横移，区别“末端缩短”和“在风险前形成了有方向的变化”。work/reference-focus.json 记录首批接近门槛的场景。参考是一种已验证行为，其他可证实的安全行为也应按实际执行评估。
