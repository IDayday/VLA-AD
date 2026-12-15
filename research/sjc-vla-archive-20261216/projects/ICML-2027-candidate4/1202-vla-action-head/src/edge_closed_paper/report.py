"""Current two-policy report section, backed by exact native evaluations."""
import json
from pathlib import Path
from report_results import table

T=Path(__file__).resolve().parents[2]

def load(relative):
    return json.loads((T/relative).read_bytes())

def section(link):
    package='delivery/edge-g2-ab-six'
    archive='delivery/ab-transfer-review-dec06'
    draft='delivery/ab-closed-six-dec06' if (T/'delivery/ab-closed-six-dec06/source-verification.json').is_file() else 'delivery/ab-closed-draft-dec06'
    reviewed=T/'delivery/ab-closed-reviewed/acceptance.json'
    proof='evidence-plus-A-hug.json' if (T/package/'evidence-plus-A-hug.json').is_file() else 'evidence.json'
    roles=load(package+'/'+proof)['roles']
    hd=load('runtime/edge-target-explore/ensemble-hug-exploratory-full/paired-full.json')['matched']['full']
    name='proposal-ensemble-se2-mean';single='anchor-bc-mean-joint-a33';pure='anchor-bc-mean-pure-control'
    fmt=lambda n,nd:f'{n:.{nd}f}'
    rows=[]
    for role,title in [('A','A · 六生成器，三 DrivoR 参考'),('B','B · 六生成器，三 BC 参考')]:
        d=roles[role];n=d['NAVTEST']['official'];hh=d.get('HUGSIM')
        hscore=fmt(hh['scores']['hdscore'],4)+'（436 场）' if hh else '全量待验收'
        rows.append([title,fmt(n['v1']['score'],3),fmt(n['v2']['score'],3),fmt(d['NavHard']['score'],3),hscore,fmt(d['WOD']['RFS'],3)])
    rows.extend([['单生成器，同一组三 BC','93.404','92.851','',fmt(hd['means'][single]['hdscore'],4)+'（436 场）','6.861'],
                 ['同一组三 BC 直接输出','88.971','89.353','',fmt(hd['means'][pure]['hdscore'],4)+'（436 场）','7.262']])
    controls=load('runtime/edge-target-explore/navhard-b-control-decomposition/accepted.json')['immutable_B_and_controls']
    rows[2][3]=fmt(controls[single]['reported']['value'],3)
    rows[3][3]=fmt(controls[pure]['reported']['value'],3)
    hug_hard=load('results/evening-scorecard/closed-deployment/six-hard-hug-components.json')
    hard_wod=load('runtime/edge-target-explore/six-hard-closure/waymo-accepted.json')['scores']['paired']['RFS']['six-hard-mean']
    same=load('results/evening-scorecard/closed-deployment/six-interpolation-components.json')['protocols']
    rows.insert(2,['同六生成器，α=0 硬均值',fmt(same['v1']['score']['hard'],3),fmt(same['v2']['score']['hard'],3),fmt(controls['six-hard-mean']['reported']['value'],3),fmt(hug_hard['metrics']['hdscore']['zero'],4)+'（436 场）',fmt(hard_wod,3)])
    first='<p class="result"><strong>A 的 v1 为 '+rows[0][1]+'，B 的 v2 为 '+rows[1][2]+'。同一套 B 在完整 HUGSIM 上得到 '+fmt(hd['means'][name]['hdscore'],4)+'。</strong> NavHard 两阶段以 B 较高，'+rows[1][3]+'，目标为 45。</p>'
    fig='../../../1202-vla-action-head/results/evening-scorecard/closed-deployment/final-b-closed-loop.svg'
    study=('两种策略均在同一个冻结的 Alpamayo 2 Edge G2 视觉语言骨干上预测八个未来路点。两者都在一次视觉前向后运行六个独立训练的 64 候选头，再平均六条完整轨迹。A 在每头用 v1 单列选轨，向三 DrivoR 参考插值 1/6。B 用双列选轨，向三 BC 参考插值 1/3。权重、候选规则和插值在各环境固定。')
    report=first+'<p>'+study+'</p>'+table(['实际部署','NAVSIM v1','NAVSIM v2','NavHard','HUGSIM HD','Waymo RFS'],rows)
    report+='<p>HUGSIM 是航向修正版的实时闭环，共 436 场、81 个重建。B 比同权重三 BC 直出高 <strong>0.0705</strong>，重建配对区间 [0.0418, 0.1012]。比单生成器高 <strong>0.0211</strong>，区间 [−0.0003, 0.0435]。原生 G2 专家为 0.4802。Waymo 479 个评分帧、478 个序列的官方 RFS 以原生 G2 和纯 BC 较高。各项均保留自身的推理方式及统计单位。</p>'
    fallback=load('delivery/edge-g2-a-six-v1/evidence.json')
    report+='<p><strong>v1 新最高观察为 '+fmt(fallback['NAVTEST']['official']['v1']['value'],3)+'。</strong> 这套 A 的同一份发令在 v2 获 '+fmt(fallback['NAVTEST']['official']['v2']['value'],3)+'，NavHard 为 37.262，Waymo 为 6.621。另一个已过 v1 94 的六组硬选择方案在 NavHard 为 43.087。两组结果均由固定完整策略取得。'+link('六提案 A 的权重与四项回执','delivery/edge-g2-a-six-v1/README.md')+' · '+link('六套已测权重与读出全表','runtime/edge-target-explore/navhard-six-drivor/accepted.json')+'</p>'
    report+='<p><strong>同算力闭环的插值净增为 0.03759 HD [0.00888, 0.06603]。</strong> 同六头硬均值为 0.41440，正式 B 为 0.45199。对称乘积分解显示，路线贡献 +0.03773，驾驶质量贡献 −0.00014。无碰撞项降低 0.03484，TTC 降低 0.02721，配对区间均在零以下。首次两臂使用同型号的两台物理节点；同节点补验另行入账。'+link('逐场回报、分项与 81 重建区间','results/evening-scorecard/closed-deployment/six-hard-hug-components.json')+'</p>'
    report+=f'<figure><img src="{fig}" alt="B 相对三种真实参照和不同选参排除子集的配对 HUGSIM 差值及区间"><figcaption>左侧是全量闭环上的实际差值。右侧逐步排除选参用过的场景或重建，参照固定为单生成器。两种排除都基于这次已研究过的基准。</figcaption></figure>'
    report+='<details><summary>选参经过、强基线与闭环误差来源</summary><p>对六提案 B，32 场面板增益为 0.0042，低于最初要求的 0.015。在确认小面板误差较大后，看到 B 的全量结果前另行登记了完整 436 场探索运行，全部场景重跑。完整 B 的路线完成度为 0.5431，质量为 0.6056。相对单提案的 HD 增益中，路线项贡献 0.0110，质量项贡献 0.0101。排除前两次小面板用到的全部重建，余下 163 场、33 个重建，B 为 0.4621，配对差 0.0541 [0.0187, 0.0934]。</p><p>单提案的同槽硬选对照已有 v1 94.056 和 v2 92.278，分别向参考插值带来的协议增量为 0.419 与 0.573。相同每场可选数量下，单提案的场景评分比源集学来的固定槽偏好高 2.459 ePDMS [1.825, 3.104]。由一套提案换为六套带来的 v2 差为 0.110 [−0.103, 0.312]。主表中 NavHard 用完整 225 组、5,912 个请求。B 的一级 86.530、二级 50.226。</p></details>'
    report+='<p>最新同算力对照使用与 B 相同的全部六头、选槽、参考和平均，只去掉最后插值。它的完整 v2 为 <strong>92.982</strong>。保留插值的 B 为 92.961，差 −0.021 [−0.211, 0.178]。同样的插值在单生成器上提高 0.573，两种效应的配对差为 −0.595 [−0.807, −0.368]。六提案中，两帧舒适提高 2.181 个分项点，进展降低 0.727。'+link('四组相同录制的原生检验','results/evening-scorecard/closed-deployment/one-six-interpolation-interaction.json')+'</p>'
    report+='<p>'+link(str(load(draft+'/source-verification.json')['pages'])+' 页闭环阅读稿及附录',draft+'/manuscript.pdf')+' · '+link('匿名源码和独立逐页核验',draft+'/source-verification.json')+' · '+link('当前 A/B 及推理入口',package+'/README.md')+' · '+link('HUGSIM 配对原始回执','runtime/edge-target-explore/ensemble-hug-exploratory-full/paired-sensitivity-and-quality.json')+' · '+link('前一版同稿两份独立盲审',archive+'/acceptance.json')+'</p>'
    report+='<details><summary>真实偏移恢复机会能否转成 NavHard 成绩</summary><p>我们用日志重建偏移时刻的真实路线、灯、车辆与交通状态。把第四条恢复轨迹加入现有三条候选后，256 个源确认观察的事后最优提高 14.109 个单场反应分 [10.056,18.362]。相同四轨与相同容量下，用正确原生收益训练的选择器比固定普通动作提高 4.729 [1.741,7.682]；用记录路径和终点误差训练的对照提高 7.683 [3.022,12.576]。</p><p>两条已冻结策略各自重发完整目标命令，v1 分别 94.506 和 94.526，但完整 NavHard 只有 37.781 和 36.416。后者在 5,912 个 NavHard 请求中选恢复轨 4,129 次，在 12,146 场 NAVTEST 中仅 120 次。收益标签、场景识别和原生两阶段驾驶的效果可以相差很大。'+link('源确认机会与学习结果','runtime/edge-target-explore/navhard-offset-recovery-four/source-four-accepted.json')+' · '+link('真实双目标与全组配对','runtime/edge-target-explore/navhard-offset-recovery-four/target-exploratory/fixed-paired.json')+'</p></details>'
    if reviewed.is_file():
        report+='<p>'+link('本版正式盲审稿','delivery/ab-closed-reviewed/manuscript.pdf')+' · '+link('本版正式审稿回执','delivery/ab-closed-reviewed/acceptance.json')+'</p>'
    from edge_closed_paper.human_report import headline
    return headline(link)+'<details><summary>统一参考修订前的 49 页稿及其完整历史对照</summary>'+report+'</details>'
