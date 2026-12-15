# 旧配对的核心动作复核

用户要求200个独立A场景必须有动作相符的有效校正文。请打开 work/core-assignments/<组号>.json，本次为跨组独立审核。对每一条，核对所选原文和校正文、三种子原提交与实际执行的4秒轨迹、核心风险和决策时图像。work/core-packs/<token>.json 有逐种子速度、位移、航向、同站位横向偏移、正式分项及原文件路径。按原图道路几何核对“本车道内向右留距”和“整体左转”这种不同坐标与时间含义。
在 work/core-audit/<token>.json 保存 token、path（已选目录绝对路径）、original、corrected、core_action、verdict（aligned / partial_aligned / opposed / uncertain）、evidence（对照实际轨迹，给数据和图证，说明判据）、by_seed（三粒各自的简短判定）。aligned 为核心动作在关键时段确实体现；partial_aligned 为核心方向在风险前有清楚实测证据，且缺少的只是幅度/结束时机，具体注明。若文本要求完全停住而三粒仍一直加速驶过，或明确让行/过牌一侧却实际相反，标 opposed。只有分数满足但无法证明核心确实匹配时标 uncertain。逐案，不以模糊的“分数提高”替代执行证据。不得为了目标数放松事实或动作要求。未达或有歧义保留原因及现有其他可能过线稿的目录。暂不改原文件。紧急先完成原91个，新的通过稿由独立Sol追踪。
