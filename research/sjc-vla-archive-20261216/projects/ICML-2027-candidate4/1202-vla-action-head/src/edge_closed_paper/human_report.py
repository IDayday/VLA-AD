"""Current joint human-reference deployment, including optional completed external suites."""
from pathlib import Path
from report_results import table
from edge_closed_paper.values import common_human_values, full_navsafe_score, load

T=Path(__file__).resolve().parents[2]

def headline(link):
    a=common_human_values()
    b=load('runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/service-exact-complete.json')['native']
    bh=load('runtime/edge-target-explore/ensemble-navhard-exact/accepted.json')['native_score']['value']
    br=load('runtime/edge-external/proposal-ensemble-exact-cpu/WOD/expert-identity-corrected.json')['official_results']['paired']['B_RFS']
    hc=load('results/evening-scorecard/closed-deployment/six-hard-hug-components.json')['metrics']['hdscore']
    h=lambda x,n: f'{x:.{n}f}' if isinstance(x,(int,float)) else '待全量回执'
    ns=[]
    for relative,arm in [('human-final-a','human-six-e10-a00'),('ensemble-final-b','proposal-ensemble-se2-mean')]:
        complete=T/'runtime/edge-external/navsafe'/relative/'matched-full/complete.json'
        if complete.exists():
            ns.append(full_navsafe_score(load(complete.relative_to(T)),arm))
        else:ns.append(None)
    repeated=load('results/evening-scorecard/closed-deployment/hug-registered-repeat-effects.json')
    paired_hug=repeated['B_mean_minus_each_reference']['two_B_mean_minus_two_hard_mean']
    qualified=load('results/evening-scorecard/closed-deployment/epdms-role-sources.json')['values']
    rows=[
        ['A · v1，ε=.001，α=0',h(a['AVone'],3),h(a['AVtwo'],3),h(a['AHard'],3),h(a['AHug'],4),h(ns[0],2),h(a['AWod'],3)],
        ['B · v2，ε=.004，α=0',h(qualified['BVone'],3),h(qualified['BVtwo'],3),h(qualified['BHard'],3),h(qualified['BHug'],4),h(qualified['BNavSafe'],2),h(qualified['BWod'],3)],
        ['历史联合计分对照 · ε=.008，α=1/3',h(b['v1']['service_score'],3),h(b['v2']['service_score'],3),h(bh,3),h(hc['one_third'],4),h(ns[1],2),h(br,3)]
    ]
    text='<h3>同一 B 承担两项 ePDMS</h3><p class="result"><strong>A 的 v1 PDMS 是 '+h(a['AVone'],3)+'。B 用同一个固定动作头达到单阶段 v2 ePDMS '+h(qualified['BVtwo'],3)+' 和双阶段 NavHard '+h(qualified['BHard'],3)+'。</strong> 两者复用完全相同的六个提案评分头、三个只模仿人类轨迹的参考头以及同一前向代码。A 的 NavHard 列只供对照。联合计分对照的 HUGSIM 和 NavSafe 仍归它自己的配置。</p>'
    text+=table(['共同方法的设置','v1 PDMS','v2 ePDMS','NavHard','HUGSIM HD','NavSafe DS','Waymo RFS'],rows)
    text+='<p>三份参考权重各自用 72,075 个 NAVTRAIN 人类记录未来训练。部署时参考轨迹由本帧摄像头特征与已有自车状态预测。保持相同权重时，只按 v1 得分第一选槽的六头对照为 94.634，A 减这一对照是 −0.046 [−0.119, 0.020]。即使 α=0，人类参考也使 8,729/12,146 个观测至少改变一个头的选槽。旧 DrivoR 参考调参最高 94.611；统一人类参考的 A 与它相差 −0.024 [−0.107,0.058]。这个最后一项对照同时改变了超参数。</p>'
    text+=(f"<p>在相同观察下选槽相同，控制产生不同观察后，各自重新选槽。历史联合计分对照的两次完整 HUGSIM 分别为 "
           f"{repeated['first_B']['mean']:.5f}、{repeated['repeated_B']['mean']:.5f}，均值 {repeated['mean_B']['mean']:.5f}。"
           f"保持相同六组权重和选槽规则、关闭末端插值的两轮均值为 {repeated['mean_B']['mean']-paired_hug['mean']:.5f}，"
           f"同场净增 {paired_hug['mean']:+.5f} [{paired_hug['ci95'][0]:.5f}, {paired_hug['ci95'][1]:.5f}]。"
           "首轮对照的收益主要来自路线完成，无碰撞和 TTC 分项降低。共同设备、同卡顺序的复验也给出正差。"
           +link('全四次原生回合','runtime/edge-target-explore/six-hard-closure/same-hardware/four-runs.json')+'</p>')
    text+='<p>两角色用同一前向函数分别重放完整 12,146 个 NAVTEST 与 479 个 Waymo 观察，逐位复出各自原先报告的命令。前向运行时禁止打开旧 DrivoR 蒸馏权重和历史成绩。World4Scorer 提供两个角色共用的离线提案与评分监督。</p>'
    text+='<p>目前承担两项 ePDMS 的 B（ε=.004、α=0）达到 v1 93.461、v2 92.747、NavHard 46.184，Waymo 为 6.623，较直接输出同三份人类参考低 0.639 [0.390,0.891]，较 A 高 0.098 [−0.046,0.244]。它在 NavHard 的第二阶段较联合列硬对照提高 3.154 分 [0.613,5.406]。换成同列同 ε 的 1/6、1/3 插值后，NavHard 分别为 44.673、43.834。两个插值配置的观察与表中 B 分开记录。'+link('三个原生协议与分录制配对','runtime/edge-target-explore/human-v2-reactive-transfer/paired-three-native-protocols.json')+'</p>'
    text+='<p>NavSafe 是实时渲染的 280 场闭环。历史联合计分对照得 58.065，单提案 57.953，净差 +0.112 [−2.180,2.300]。原 64 槽为 62.931，原生 G2 专家为 64.740；B 相对两者分别低 4.867 和 6.675 分。进展项分别解释 −3.943 和 −6.258 分。该对照的 124 场成功、100 次驶出和 51 次责任碰撞均来自原始回合。'+link('同场分项与终止原因','runtime/edge-external/navsafe/ensemble-final-b/matched-full-with-single/native-score-decomposition.json')+'</p>'
    text+='<p>280 场相同接管观察上，联合计分对照的首个四秒计划平均长 21.315 米，原 64 槽为 21.319 米，G2 专家为 21.209 米。接管至首次重规划的 0.5 秒内，该对照比专家实际多移动 0.0003 米 [−0.0079,0.0102]。单次起步长度接近，但较长闭环的进展和终止事件出现差别。'+link('逐场接管轨迹与原生控制记录','results/evening-scorecard/closed-deployment/navsafe-handoff-plans.json')+'</p>'
    text+='<p>两阶段分数取决于初始回合的终点给各后续状态分配多大权重。B 比同六头联合列硬对照高 2.214 分。首阶段回报贡献 −0.651，同一批后续状态采用共同权重时贡献 −0.086，不同终点造成的权重改变贡献 +2.951 [0.696,4.790]。这解释了为什么单阶段和两阶段同属 ePDMS，却会对同一次插值给出不同方向。'+link('225 组的分项和录制区间','results/evening-scorecard/closed-deployment/navhard-branch-effects.json')+'</p>'
    text+='<p>实测 B 的航向修正 HUGSIM 为 0.40209。相对历史联合读出，原生 4 Hz 轨迹上低速帧占比由 14.4% 增至 30.9%，首路点位于车辆后方至少 2 cm 的占比由 2.3% 增至 15.1%。首个四秒计划更长 0.51 m，整回合反而少行驶 5.98 m [3.07,9.06]。终止碰撞少 41 场，完成九成路线少 26 场。'+link('1,308 份控制轨迹和终止事件','results/evening-scorecard/closed-deployment/hug-epdms-matched-motion.json')+'</p>'
    text+='<p>同六头逐头取原始 v2 argmax 的基线为 92.410 单阶段、45.747 两阶段。保留相同算力，让人类参考在近优集合内选轨，B 的单阶段增益是 +0.336 [0.213,0.471]，双阶段差 +0.436 [−0.991,1.858]。'+link('同六头、同三 BC、同计算成本对照','runtime/edge-target-explore/human-b-bounded-interpolation/fair-score-only.json')+'</p>'
    text+='<p>为什么同容量 v2 只多 0.336 分？逐场重建官方公式，跨两帧的舒适度贡献 +0.389 [0.319,0.459]，进展贡献 −0.115 [−0.161,−0.070]。去掉跨帧项并用其余四项重新归一化，差为 −0.068 [−0.166,0.046]。在 10,040 个相邻时间对上，用原生函数交换两帧的规划，当前帧贡献 +0.244、前一帧贡献 +0.145。'+link('完整分项与回放','results/evening-scorecard/closed-deployment/reference-gain-components.json')+' · '+link('图','results/evening-scorecard/closed-deployment/reference-gain-components.pdf')+'</p>'
    text+='<p>保持同一 v2 选择策略，将校正限在 0.25 米，完整 v2 为 92.837，NavHard 45.310，HUGSIM 从同卡硬 B 的 0.40209 提高到 0.42482，差 +0.02273 [0.00995,0.03628]。每回合多走 2.27 米 [0.76,3.93]，低速帧占比由 30.92% 降到 28.20%。相比硬策略，无碰撞分差 −0.0040 [−0.0128,0.0049]。'+link('逐场路线、动作与运行回执','results/evening-scorecard/closed-deployment/closed-reference-strength.json')+'</p>'
    text+='<p>另已将完整运行过的联合 1/3 规则用作 A、v2 单列硬规则用作 B，封装成同方法双角色。这个组合的 A 得 93.412 PDMS，HUG 实跑 0.45199，登记复跑 0.45870。其 B 得 92.747 和 46.184。A 距 94 还差 0.588 分。'+link('共同前向和实际 A/B 权重','delivery/edge-g2-ab-human-floor/README.md')+'</p>'
    text+='<p>A 四分之一插值在 436 场上为 0.43675，相对原硬 A 增加 0.04057 [0.01857,0.06443]，v1 为 94.195。端点固定 B 的闭环为 0.42710，v2 92.840，NavHard 45.605。另一个 94.5705 的 v1 时间窗对照，若对齐每场实际轨迹修正幅度，总分仅比恒定修正多 0.0645 [−0.0628,0.1942]。'+link('两种修正的全量闭环','results/evening-scorecard/closed-deployment/closed-reference-strength.json')+' · '+link('等幅 v1 核验','runtime/edge-target-explore/human-v1-endpoint-equal-rms/v1-accepted.json')+'</p>'
    text+='<p>固定另 63 条轨迹的真实教师实验已完成。220 个观测分属 23 及 32 个录制的两个面板。在 23 录制的确认面板，单独改变焦点轨迹带来 12.88–14.88 点平均绝对软分变化，单独改变陪伴轨迹带来 3.12–4.09 点。'+link('四格原值与配对统计','runtime/edge-world-focal-companion/paired-effects.json')+'</p>'
    text+='<p>窄容差 A 的 94.000513 PDMS 对应完整 HUGSIM 0.431098 和 Waymo RFS 6.830658。94.570505 的固定终点 A 完成了 Waymo 6.557773 与单卡工程，完整 HUG 未测。北京时间 12 月 6 日 23:07 周额度到 75%，按委托人最新指示收尾。节点切换及后续自动排单已关闭。'+link('关停与节点状态','records/dlc-rotation-dec07/closed-by-user.json')+'</p>'
    doc=T/'delivery/ab-closed-human-reading-final-dec06/manuscript.pdf'
    if not doc.is_file():doc=T/'delivery/ab-closed-human-two-eligible-dec06/manuscript.pdf'
    if not doc.is_file():doc=T/'delivery/ab-closed-human-native-gains-dec06/manuscript.pdf'
    if not doc.is_file():doc=T/'delivery/ab-closed-human-epdms-dec06/manuscript.pdf'
    if not doc.is_file():doc=T/'delivery/ab-closed-human-replications-dec06/manuscript.pdf'
    if not doc.is_file():doc=T/'delivery/ab-closed-human-dec06/manuscript.pdf'
    text+='<p>'+link('实际 A/B 双型号及使用方法','delivery/edge-g2-ab-human-v2hard/README.md')+' · '+link('同一 ePDMS 配置与 479 个真实输入复核','delivery/edge-g2-ab-human-v2hard/shared-evidence.json')+' · '+link('三份人类参考训练记录','records/edge-human-reference-provenance.json')+' · '+link('强对照与逐录制不确定性','results/evening-scorecard/closed-deployment/human-versus-drivor-v1.json')
    if doc.is_file():text+=' · '+link('统一方法的论文与附录',doc.relative_to(T))
    acceptance=T/'delivery/ab-closed-human-two-eligible-dec06/acceptance.json'
    if acceptance.is_file():
        text+=' · '+link('实际57页盲审PDF','delivery/ab-closed-human-two-eligible-dec06/manuscript.pdf')+' · '+link('两次独立直接 Weak Accept',acceptance.relative_to(T))
    return text+'</p>'

