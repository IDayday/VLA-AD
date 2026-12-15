# 两轮等预算校正
从本任务包读取给你的四个场景及分支指派。每场景仅访问自己负责的分支。各次写 phase2/arms/<token>/<arm><round>.json，字段 token、parent、text（仅英文正文）、evidence（可见事实）、change（这次有何变化）；guided 另写 expected（量化方向）、timing、preserve。第一轮 parent="original"，第二轮 parent 取自己的第一轮 tag 或 "original" 并说明选择理由。
两个分支均可看 work/evidence/<token>/scene.json 和四帧相机、初审保存的原文意图、原始轨迹和常规基线评分。不可看其他分支、本阶段诊断的动作结果或已获救措辞。guided 分支额外可看 phase2/cards/<token>.json 和将发给你的本场景诊断反馈，以可见事实确定一个主要动作约束。free 分支按常规自由迭代并保留风格，使用常规分项和轨迹。两组都是每轮一个不同版本，每版三种子，第二轮等各自第一轮回执再撰写。第一轮已通过时，第二次仍按预算做一种尽量短的可见证据支持表达，按场景只计一次。
