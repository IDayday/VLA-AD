# 独立审稿意见｜一次成败反馈值多少条标注

**ICML 判断接近边缘，值得继续。** 最有说服力的证据来自最后 8 个重建：给定同一批冻结候选与同一个单比特接口，跨动作共用前车几何，比仅在同一动作的两个速度世界间共享，又省 5 次原生查询，80 格全部正确。这个增量经得起真实执行检验。能否发展为机器学习论文，取决于实际使用方是否只有这种受限接口，以及获得这些标签能否对有意义的驾驶选项产生增益。

**已有方法与可保留的新意。** 从动作成败淘汰不相容布局、由接触推断其他路径、主动测试直到决策确定，都有直接前案。驾驶研究也已用几何一致反事实训练候选评价器，并讨论利用事后真实交通运动回答反事实。本项的辨识度来自把成组候选的可证标签、不可判的物理见证，以及完整环境中的实际付费查询放进同一实验。仅改应用场景难以支撑算法首创。[Chou 等，CoRL](https://proceedings.mlr.press/v100/chou20a.html) · [Saund 等，IJRR 2023](https://journals.sagepub.com/doi/10.1177/02783649231170893) · [Javdani 等，AISTATS](https://proceedings.mlr.press/v33/javdani14.html) · [MPA，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b3ea354dbda9579b4e134421bab6449-Abstract-Conference.html) · [Zhang 等，2026 预印本](https://arxiv.org/html/2608.11601v1)

**物理证据的范围。** 195 状态中 5 例超出原车长范围后才扩展支持，因此宽域 195 属事后敏感性。后续纵向和横向共 69 个状态、31 个不同重建。在五候选的 690 格中，两条直接解码轨迹获证 146/276，三条人工重定时获证 321/414，合计零错；其余 223 格各有两套相反物理见证。真实碰撞仅获证 52/125，通过获证 415/565。见证要求同样四个探测位与公开运动输入，可以改变图像中的车距；由此不能声称当前相机也无法区分两种布局。允许五个候选共享完整结果约束后，确定最优动作的世界从 58/138 增至 59/138。[原始判决与独立复算](../results/independent-review/recomputed.json) · [联合动作判定](../results/motion-decision-identification/summary.json)

**缓存和实测必须分账。** 119 个状态的 1,018 对 6,458 是封存局部真值按需开放的查询预算。下表只列实际执行的原生策略，时间含该策略的原生调用、教师程序与通信。候选生成、数值控制与路线门控在计时外，场景加载另列。中间两行复用同 12 个重建。

| 原生板 | 穷举次数 / 秒 | 比较策略次数 / 秒 |
| --- | ---: | ---: |
| 早期 8 重建，固定四探测 | 80 / 102.51 | 85 / 106.88 |
| 12 重建，五候选，优先问易通过项 | 120 / 151.92 | 107 / 153.79 |
| 同 12 重建，26 候选，同一顺序规则 | 624 / 813.17 | 566 / 781.91 |
| 新 8 重建，五候选，固定顺序 | 80 / 97.99 | 同动作共享 50 / 70.76，跨动作共享 45 / 61.06 |

26 候选的策略墙钟比为 0.962，按重建自助的 95% 区间为 [0.909, 0.99983]。新 8 组跨动作相对同动作共享的比值为 0.863 [0.771, 0.965]；额外减少的五次查询来自三组。另有一组的查询顺序和 105 个物理步完全相同，两种运行仍差 3.80 秒，占全板 9.70 秒差的 39%。不能把这段实测差值全部归因于少执行的查询。严格按原生第 1–16 拍离线重演，两种固定策略分别问 49 和 45 次。[早期实测](../results/world-native-query/summary.md) · [五候选](../results/world-bit-transport/qwen5/acceptance.json) · [26 候选](../results/world-bit-transport/mixed26/acceptance.json) · [独立确认](../results/world-bit-confirm/acceptance.json) · [同序列计时差](../results/independent-review/confirm8-strategy-pairs.json) · [时钟复核](../results/world-bit-clock-audit/summary.md)

**更强的实际替代。** 若可读前车真实框和外生速度脚本，先用四轴矩形计算每个候选在两世界的前车接触。两边都接触，便确定整场均失败；否则只问第一个没有前车接触的世界，以此确定同控制的背景失败位。三板真实初态的最小分离轴余量超过 9 米，计入初帧与只取后续 16 步给出相同的真实前车结果。五候选、26 候选与独立八组分别用 57/120、301/624、40/80 次查询恢复全表，均零错。第一板属于事后诊断，后两板在各自原生验收前封存了全部询问位置。三个计数均为回放，没有原生策略墙钟。若各动作的背景位独立未知，翻转一个动作的背景位只会改变它前车无接触的世界；该动作在其中至少须问一次。知道前车几何时，上述策略恰好达到此域下界。[几何排单代码](../results/independent-review/geometry_plan.py) · [初态核对](../results/independent-review/true-geometry-initial-clock.json) · [57 次回放](../results/independent-review/qwen5-geometry-replay.json) · [301 次回放](../results/independent-review/mixed26-geometry-replay.json) · [40 次回放](../results/independent-review/confirm8-geometry-replay.json)

**自然视觉主张应当撤回。** 新 64 景、33 行程中，历史框加四次反馈对 1,216 个指定交通体目标全部拒答。再给离线教师真实未来相对运动与可见性，零探测即可判 520 个通过，四探测后为 529，110 个接触仍全拒答；其中 19 个通过属于真几何越出支持域的场景，只能算经验判对。旧 96 景也只有 60/267 个额外标签真正需要四次反馈。单世界学生加证书的场景内 AUC 为 0.992，四探测学生为 0.987，有资格评估的 33 景中仅 2 景改善。我的事后无图基线仅用训练中四种探测的各自接触频率，以“频率 × 预定插值权重”给对应混合评分，七个原生与变速候选统一打零；同买 384 个源标签就达到 0.978。补证书学生相对它的差为 0.014，行程区间 [−0.001, 0.037]。该学生的官方 PDMS 为 66.21，保留原生首条为 94.91。现有工作足以支持受控接口内的标注效率，尚缺跨环境驾驶收益。[教师观测权限](../results/natural-observed-prior/protocol.json) · [证书与真实支持](../results/natural-observed-prior/summary.json) · [未来先验对照](../results/natural-sparse-student/prior-control-summary.json) · [自然学生](../results/natural-sparse-student/summary.json) · [独立无图对照](../results/independent-review/recompute.py)
