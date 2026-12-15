# 公开 GTRS 教师在团队 PPU NavSafe 的原生输入工程核验

张师兄的只读正式 280 场汇总列出 IL 和 RL 原版与修复，工程目录的正式结果没有发布 GTRS VoV。本项目已验收的 GTRS 参考学生 DS 61.49441 属于 G2 VLA，不用于估计原教师表现。公开榜单给出某个 GTRS 版本的 74.25，榜单项与这里权重的 SHA、280 名册、PPU 渲染器的对应缺少证据。

实际复用团队源码的原生 GTRSDenseAdapter 和已有发布权重 `gtrs_dense_vov_sim_expert_navhard.ckpt`，加载项目已校验 VoV 指纹和 16,384×40×3 原词表。相机渲染、手工编辑规则、种子 0、8 帧原车回放、每 5 帧重规划和 10 Hz LQR 均来自冻结主试验。三相机输入按作者裁切和拼接成为 2048×512 的 RGB 图，旁路独立复拼与模型实际张量逐位相等。其余两路只随原渲染管线用于保留物理同源性，未进入 GTRS 模型。原生八维状态为导航四项、车体系速度与加速度。

DSW 真场 `0027991369e05ab2` 对应阅稿 B 已有真实回合。首张真实渲染、f0/f5/f8 的前左、前、前右图像字节、初态位置航向、前八帧行驶轨迹与该回合对齐。七次发令直接使用作者词表被选中的 40 个未来点，时标 .1 秒至 4.0 秒，偏航记录保留原始输出，LQR 按原生 lateral/forward 位置执行。完整工程执行 8 帧回放和 22 帧闭环，调试时长上限在原生评测中归为 trace_exhausted。没有同一权重的正式 PPU 教师 DS。

[团队正式汇总及权重审计](../runtime/edge-external/navsafe/official-gtrs-teacher/prior-audit.json) · [DSW 真图、发令与 LQR 回执](../runtime/edge-external/navsafe/official-gtrs-teacher/dsw-same-native-v1/engineering-accepted.json) · [G2 参考学生 280 原生成绩](../runtime/edge-external/navsafe/gtrs-final-eligible/matched-full/complete.json)
