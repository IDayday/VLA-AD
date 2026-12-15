"""Render development and geometric evidence from the registered native scoring receipts."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads((ROOT / path).read_text())

def table(headers, rows):
    head = ''.join(f'<th>{val}</th>' for val in headers)
    body = ''.join('<tr>'+''.join(f'<td>{val}</td>' for val in row)+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def decimal(val):
    return f'{val:.2f}'

def phase_section(link):
    path='records/phase-close.json'
    if not (ROOT/path).is_file():
        return ''
    s=read(path)
    e=s['quota']['event']
    count=s['task_counts']
    quota=e.get('weekly_remaining_percent')
    when=e.get('reported_at_beijing','')
    queued=s['second_node']['jobs'][0]['status']
    return (f'<h3>按周额度保存的阶段快照</h3><p>公共脚本于北京时间 {when} 报告剩余 {quota}%。快照保存于 {s["snapshot_beijing"]}。'
            f'此时 NavSafe-∞ 已提交 {s["navsafe_complete_paired_scenes"]}/280 份三臂配对回执，AlpaSim 完整分片已覆盖 {s["alpasim_complete_paired_scenes"]}/875 场两臂配对。'
            f'第一台 16 卡 DLC 保留。第二台当时的云端状态为 {queued}。队列有 {count.get("RUNNING",0)} 个运行中任务和 {count.get("PENDING",0)} 个待运行或等依赖任务。'
            '正式独立盲审通过数为 0/2。第一骨干 24 头补充确认已完成两项单阶段原生评分，三个种子中等秩减困难对回归的 ePDMS 为 −0.089，95% 录制区间 [−0.296,+0.108]。更强的几何证书尚未转化为相对这个训练对照的实际优势。'
            +link('带时间戳的队列、阈值事件与证据散列',path)+' · '+link('阶段交接与后续结果入口','research/phase-handoff.md')+'</p>')

def auxiliary_section(link):
    receipt = 'results/aux-preference-tune/paired.json'
    protocols = read(receipt)['protocols']
    arms = [('high_only','仅高分集合'),('physical','低分比较直接作用于物理距离'),
            ('residual_stop','辅助残差，截断到轨迹的梯度'),('residual_joint','辅助残差，两路都可导'),
            ('residual_detached','辅助残差，两路均截断'),('free_critic','独立标量辅助头'),
            ('shuffled_stop','置乱低分顺序，截断到轨迹的梯度'),('shuffled_joint','置乱低分顺序，两路都可导'),
            ('component_bce','14 个分项的普通辅助监督')]
    rows = []
    for arm, label in arms:
        scores = [protocols[v]['scores'][arm] for v in ('v1','v2')]
        if any(len(s['seeds']) != 3 for s in scores):
            raise ValueError('The low-return experiment requires three matched seeds per arm')
        rows.append([label, *(decimal(s['mean']) for s in scores)])
    text = '<h3>低分动作之间的真实次序对策略有多大用处？</h3><p>每个动作头都用相同的示范、教师、训练样本和高分集合。再从同场两个低分动作之间选至多 16 个有明显分差的比较，让比较信息直接影响预测的物理轨迹，或者只经观测特征影响策略。每个变体用相同的三个起点和 7,200 次更新，部署仍只输出一条轨迹。</p>'
    text += table(['完整开发集，17,475 场','三种子平均 PDMS','三种子平均 ePDMS'], rows)
    text += '<p>让低分监督只经观测特征传递时，真实标签相对相同边上的置乱标签增加 0.091 PDMS 和 0.099 ePDMS，按 32 个录制重采样的 95% 区间分别为 [0.019, 0.153] 和 [0.034, 0.159]。但保留两条梯度路径的绝对分数略高。只经特征的方案相对普通标量辅助头的 ePDMS 差为 +0.017，区间 [−0.040, +0.082]。这次实验支持真实低分标签有小幅作用。数据没有给出单独推广这种梯度截断方法的依据。'
    return text + link('九臂配对统计',receipt) + ' · ' + link('可复现配方与梯度对照','research/aux-preference-controls.md') + '</p>'

def smooth_and_local_section(link):
    path = 'runtime/smooth-choice-full2048/summary-verified.json'
    source = read(path)
    executable_path = 'runtime/executable-witness/panel-2048/summary-verified.json'
    realized = read(executable_path)
    if (realized['status'],realized['panel'],realized['bitwise_poses']) != ('COMPLETE_INDEPENDENT_EXECUTABLE_WITNESS_AUDIT',2048,160750):
        raise ValueError('Expected all signed scene-specific model replays')
    if (source['scenes'], source['proofs'], source['status']) != (2048, 12288, 'SMOOTH_TRAJECTORY_BOUND_AUDIT_COMPLETE'):
        raise ValueError('Incomplete smooth-loss decision study')
    rows = []
    for proto in ('v1','v2'):
        for key, label in [('all_edge_softplus','全部显著比较的 softplus'),
                           ('hard16_softplus','最困难 16 对的 softplus'),
                           ('hard16_regression','实际使用的困难对回归项')]:
            estimates = source['protocols'][proto][key]['1e-05']['all']['estimands']
            counts = [estimates['continuous'][s]['n'] for s in ('excluded','compatible','unresolved')]
            physical = estimates['physical_inside_box']['excluded']['n']
            if sum(counts) != 2048:
                raise ValueError('Unresolved physical decisions were dropped')
            verified = realized['protocols'][proto][key]['1e-05']
            if verified['R']['count'] != 2048:
                raise ValueError('The reachable high-command count has changed')
            rows.append([proto, label, *counts, physical, verified['E_and_R']['count']])
    text = ('<h3>用实际训练的光滑损失，也会把好决策排除吗？</h3><p>每次只看一场，允许一个连续点在 32 维物理外盒内自由移动。每条命令都有一块由“离它最近”定义的区域。对所有高分命令的区域逐一算损失下界，再与一个真实可达到的上界比较。下表中，高分指距同场最高分不超过 5 个百分制点；损失近优容差为 0.00001。每行均有 2,048 场。</p>')
    text += table(['协议','比较损失','宽盒排除','宽盒相容','宽盒未决','32 个头证实排除','高分可达且物理近优排除'], rows)
    text += ('<p>七个冻结头和 25 个常控制读出提供了 32 条实际可执行命令。它们在 v1 的困难对回归上证明了 34 场排除，v2 为 21 场；余下场景的真实执行器最优解仍未定。此处低分属于最近的已测命令，模型连续输出的真实分另须仿真。'
             + link('12,288 份独立复验及敏感性',path) + ' · ' + link('物理见证与误差界登记','research/smooth-decision-contract.md') + '</p>')
    text += ('<p>进一步固定同一个驾驶模型，逐场只更换末端线性层的权重，然后让完整动作头从该场真实观测重新前向。一套独立程序逐位复现了 160,750 条轨迹。两个版本的 2,048 场各自都能找到离某个高分命令最近的实际输出。对真实困难对回归项，v1 有 126 场、v2 有 78 场证明近优时反而只能选到低分邻居；即使将容差放宽到 0.01，仍有 117 和 72 场。每场可以用不同权重，这是判断几何训练目标的试验。'
             +link('逐场可执行见证、区间和全部未决项',executable_path)+' · '+link('登记与输入','research/executable-witness-contract.md')+'</p>')
    small = 'runtime/high-low-witness-full/groups-04/summary.json'
    witness = read(small)
    small_rows = []
    for v in ('v1','v2'):
        data = witness['versions'][v]
        cat = data['minimum_category']
        small_rows.append([v, data['current_full_top']['numerator'], *[cat[k]['all']['numerator'] for k in
                           ('two_same_low','three_or_more_same_low','multiple_lows','unresolved')]])
    text += '<h3>排序矛盾通常涉及几个动作？</h3><p>只保留近优命令胜过明显低分命令的比较。一次比较始终可满足。把同一个低分命令的比较放在一起，只有少部分整体矛盾可以由两个好动作和这一个低分动作解释。</p>'
    text += table(['协议','全部近优比较有矛盾','两条边、同一低项','至少三个高项、同一低项','必须涉及多个低项','未决'],small_rows)
    return text + ('<figure><img src="high-low-real-example.svg" alt="19 个 v1 两边阳性场景按证书强度的中位数，含真实前视摄像头和三条实际行驶命令"><figcaption>取实际 v1 阳性中位数。两个高分命令的 PDMS 均为 100，低分命令为 0。三个命令的 v2 无 EC 分分别为 50、0、0。图中平面位置只展示八步命令的一部分信息。'
                   + link('原图、轨迹与证书','records/high-low-witness-illustration.json') + ' · ' + link('全量分类与录制区间',small) + '</figcaption></figure>')

def conditional_section(link):
    path = 'results/conditional-supervision/statistics.json'
    data = read(path)
    if data['gate']['status'] != 'STOP_CONDITIONAL_BRANCH':
        raise ValueError('Expected the original conditional-supervision decision')
    rows = []
    for k, label in [('native48','自建库逐轨原生分'),('public48','公开训练格式分项'),
                     ('public48_independent16963','扣除重合场景的公开分项')]:
        d = data['cohorts'][k]['v2']
        g = d['group_analysis']
        diff = g['privileged_uplift_pp']['vs_stronger_pure']
        lo,hi = diff['ci95']
        rows.append([label,d['scenes'],g['g1']['scenes'],f"{g['interaction_g1_minus_g0_pp']['mean']:+.2f}",
                     f"{diff['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"])
    html = '<h3>几何诊断能否告诉我们，某一场应采用哪种监督？</h3><p>用 48 个已评分命令检查，困难对回归的最佳库内选择是否比同场最佳动作低超过 5 分，再测两组中真实动作头的分差。将三组训练种子逐场配对，统计源录制重采样区间。</p>'
    html += table(['开发标签来源','场景数','库内损失超过 5 分的场景','高损失组减低损失组的策略差','特权选择相对较强纯策略的条件分差'],rows)
    html += ('<p>同一批 512 场用两套库得到的分组只在 66.2% 的场景一致。全量公开面板上，知道分组后按场挑选冻结策略，条件 ePDMS 相对较强的纯策略仅高 0.023 分，低于登记的 0.25 分。这里按原策略各自的跨帧舒适度计算。该分支按约定停止。'
                   +link('逐场特征与检验',path)+' · '+link('判定与适用范围','research/conditional-supervision-contract.md')+'</p>')
    graph = 'runtime/high-return-graph-public/revealed/complete.json'
    stat = read(graph)
    if stat['decision'] != 'STOP' or stat['scene_directions'] != 1024:
        raise ValueError('The action grouping report has not passed its completeness checks')
    return html + ('<details><summary>高分轨迹是否形成可重复的独立组？</summary><p>将公开 8,192 个动作分成两个不相交的词表，交换测量和核验角色。在 512 个训练场景的 1,024 个有向比较中，86 个方向在第一半词表找到两个有低分间隔的高分组。换到另一半，两个组都有高分支持的剩 28 个，连通性与低分间隔也复现的剩 12 个，仅涉及 8 个录制。保持两组的动作和实际分不变，交换两组的出现权重，83/86 个方向的核密度峰会换组。这个诊断没有通过训练分组教师的预定条件。</p>'
                   +link('独立揭分与置乱区间',graph)+' · '+link('图与重复权公式','research/high-return-graph-contract.md')+'</details>')

def full_first_section(link):
    proof = 'results/first-objective-confirmation/complete.json'
    if not (ROOT/proof).is_file():
        return ''
    packet = read(proof)
    if packet['status']!='COMPLETE_LATER_24_HEAD_CONFIRMATION' or packet['models']!=24:
        raise ValueError('Incomplete first-backbone secondary confirmation')
    labels = [('rank-levels','等秩分层'),('single-level','单层'),('hard-regression','困难动作对回归'),
              ('structured','结构化代价'),('levels','按收益跳幅分层'),('levels-strength2','双倍收益层系数'),
              ('all-high','约束全部高分项'),('soft-reward','核平滑收益')]
    versions = packet['protocols']
    rows = [[name,*[decimal(versions[v]['means'][key]) for v in ('v1','v2','navhard')]] for key,name in labels]
    q = versions['v2']['paired']['rank-levels_minus_hard-regression']['by_recording']
    lo,hi=q['ci95_bootstrap']
    return ('<h3>第一骨干八种监督的完整后续比较</h3><p>完整纳入原有的 24 个末步头，八种训练配方各三个起点。每种配方的正式三种子均分如下。此项在第一套主结果已知后登记，原六个冻结头的两套正式预测已逐值复现。</p>'
            +table(['训练目标','NAVTEST PDMS','NAVTEST ePDMS','NavHard 两阶段'],rows)
            +f'<p>事先指定的等秩减困难对回归在完整 v2 上为 {q["point_difference_pp"]:+.3f} 分，95% 录制区间 [{lo:+.3f}, {hi:+.3f}]。'
            +link('全部种子和配对差',proof)+' · '+link('后续确认登记','research/first-backbone-objective-confirmation.md')+'</p>')

def policy_section(link):
    raw = read('results/raw-mechanism-tune/summary.json')
    native = read('results/native-il-tune/summary.json')
    rows = [['公开 ReCogDrive 原生 IL','发行权重',*[decimal(native[v]['value']) for v in ('v1','v2')]]]
    for arm, name in [('ordinary','相同曝光的场内偏好'),('reversal','跨场排序反转'),('sham','同难度、同向的场景对'),('reliable','跨方向可靠性加权')]:
        scores = [[raw[v][f'{arm}-s{s}']['value'] for s in (1,2,3)] for v in ('v1','v2')]
        rows.append([name,'3',*[decimal(mean(s)) for s in scores]])
    header = ['策略','独立训练种子','v1 PDMS','v2 单阶段 ePDMS']
    main = '<p>完整 TUNE 有 32 个未参与训练的行程、17,475 个场景。所有模型各自提交一条实际轨迹，v2 在完整相邻场景上计算跨帧舒适度。表中多种子方法报均值。</p>'+table(header,rows)
    main += '<p>全部新头单次运行最高为 v1 90.47（场内偏好，种子 1）和 v2 90.42（同向对照，种子 3）。跨场反转相对于同向对照的三种子配对差为 −0.12 PDMS（按行程重采样 95% 区间 −0.38 至 +0.12）、−0.08 ePDMS（−0.30 至 +0.14）。公开 IL 未在本轮重新训练。'+link('逐场官方结果','results/raw-mechanism-tune/summary.json')+' · '+link('行程区间','results/raw-mechanism-paired.json')+' · '+link('原生 IL 复算','results/native-il-tune/summary.json')+'</p>'
    small = read('results/pilot-native/summary.json')
    full = read('results/pilot-full-tune/summary.json')
    a = []
    for label, arm in [('优选动作蒸馏','distill'),('场内偏好','within'),('跨场投影','matched')]:
        vals = [mean(pack[v][f'{arm}-s{i}']['value'] for i in (1,2,3)) for pack in (small,full) for v in ('v1','v2')]
        a.append([label,*map(decimal,vals)])
    main += '<details><summary>首轮 14 行程结果为何下调</summary><p>早期模型只用 12,288 TRAIN 场景、37 个行程和已有 IL 的 384 维投影。把相同冻结头从 2,048 场的 14 行程面板移到全量 TUNE，补齐其余 18 个行程后得分明显下降。表内都是同三个种子。该轮提示小面板有明显选择偏差，后续所有选模均使用完整 TUNE。</p>'+table(['早期头','面板 v1','面板 v2','全量 v1','全量 v2'],a)+link('完整开发重放','results/pilot-full-tune/summary.json')+'</details>'
    return main

def geometry_section(link):
    feasibility=read('results/physical-preference-feasibility/summary.json')
    n=feasibility['scenes']; results=feasibility['summary']
    rows=[]
    for key,label in [('all','全部显著偏好'),('top','高分集合对低分动作'),('count_matched_all','相同边数的普通偏好')]:
        row=[label]
        for version in ('v1','v2'):
            num=results[f'{version}_{key}_K64']['certified_count']
            row.append(f'{num:,} / {n:,}（{num/n*100:.2f}%）')
        rows.append(row)
    proof=read('records/offgrid-certificate/summary.json')
    panel=read('records/offgrid-tune/summary.json')
    honest=[]
    for model in ('ordinary-s1','reversal-s1','sham-s1'):
        tv1,tv2=(panel['protocols'][v]['models'][model]['projections'] for v in ('v1','v2'))
        for bank,label in [('clean64','自建每场 64'),('public8192','发布库 8,192')]:
            a,b=tv1[bank],tv2[bank]
            honest.append([model,label,decimal(100*a['absolute_score_error']['mean']),decimal(100*b['absolute_score_error']['mean']),f"{a['catastrophic_nc_dac_gate']['any_flip']} / {panel['scenes']}"])
    return ('<h3>一条物理轨迹能解释多少动作偏好</h3><p>对 130 个训练行程的 2,048 个场景，每场逐条执行 64 个独立 TRAIN 库动作。若一条轨迹要在固定的位姿度量下更接近每个优胜动作，所有显著比较都给出一个半空间。我们在容纳时速至 38 m/s 轨迹的宽盒中检验可行性，每个不可行结论都有可复算的加权不等式。表中分母包括全部场景，收益分差门槛为 0.15。</p>'+table(['偏好来源','v1 有证书','v2 有证书'],rows)+
        f'<p>独立程序直接读取 v1 的原生分数和动作坐标，重算 {proof["positive_certificates_recomputed"]:,} 份证书均为正，最小下界 {proof["recomputed_lower"]["min"]:.6f}。将每场最高分的一个真实赢家代回约束，2,048 场全部可行。这说明训练要求可相互冲突，但单条命令仍有可能取得高分。'+link('两版完整证书与对照','results/physical-preference-feasibility/summary.json')+' · '+link('独立复核','records/offgrid-certificate/summary.json')+'</p>'+
        '<h3>用几何最近邻代替策略命令会损失多少评分精度</h3><p>在另取的 512 个 TUNE 场景（32 个行程），用两版官方评分器分别执行三种策略自己的命令和各自最近的库内命令。4,166 个独立场景—动作实例全部由原生单轨计分复核。绝对误差以百分制的点数报告。最后一列表示置换动作使无责任碰撞或可行驶区通行状态发生变化的场景数。</p>'+table(['冻结策略','近邻动作集','v1 平均绝对误差','v2 无 EC 平均绝对误差','安全门翻转'],honest)+
        '<p>有限动作库训练的损失须和直接执行模型的结果分别测量。每个场景的库密度、投影分差、严格反号、真平局及逐行程统计均可复算。'+link('4 个动作集的逐场比较','records/offgrid-tune/summary.json')+' · '+link('统计定义','research/offgrid.md')+'</p>')

def refinement_section(link):
    d=read('results/level-screen-tune/summary.json')
    pairs=read('results/level-screen-paired.json')
    rows=[]
    for name,title in [('levels','按收益分差累加阈值'),('single-level','单阈值'),('hard-regression','困难动作对回归'),('structured','代价增广结构化损失'),('soft-reward','软近邻预期收益')]:
        vals=[[d[v][f'{name}-s{i}']['value'] for i in (1,2)] for v in ('v1','v2')]
        rows.append([title,*[decimal(mean(g)) for g in vals]])
    summary=table(['完整开发集，两个续训种子','PDMS','单阶段 ePDMS'],rows)
    content='<h3>只学习产生一个高分决策需要的偏好</h3><p>选定输出与上下两个收益集合的最近动作，只要求至少有一个好动作排在低分集合之前。每次从 8,192 条可用动作中给同一场景对抽 120 个槽位，按收益跳幅累加。所有方法从相同基础头开始，各续训 4,200 步。下表给出对照的两个优化种子均值；基座只有一个独立训练起点。</p>'+summary
    for protocol,name in [('v1','PDMS'),('v2','ePDMS')]:
        pr=pairs[protocol]['paired']['single-level'];lo,hi=pr['ci95_session_points']
        content+=f'<p>相对于同曝光的单阈值，{name} 配对差 {pr["mean_points"]:+.2f} 点，按行程重采样 95% 区间 [{lo:+.2f}, {hi:+.2f}]。'
        if protocol=='v1':content+='来自相同初始权重，三组独立基础头已另作确认。'
        content+='</p>'
    content+='<p>32 个试验中，v1 最高为两倍损失权重下的 91.40；v2 最高为等秩阈值的 91.00。首轮共用起点、多次筛选，最高分和同预算固定配置的均值分别报告。层集积分只约束训练动作库的几何代理，实际分数取部署轨迹的原生仿真。'+link('32 个完整运行','results/level-screen-tune/summary.json')+' · '+link('配对区间','results/level-screen-paired.json')+' · '+link('先例与预注册','research/level-contract.md')+'</p>'
    root=ROOT/'runtime/lora_vlm_eval_full_tune'
    if all((root/f'score-{v}/complete.json').exists() for v in ('v1','v2')):
        scores=[json.loads((root/f'score-{v}/complete.json').read_text())['models'] for v in ('v1','v2')]
        rows=[[label,*[decimal(w[arm]['value']) for w in scores]] for arm,label in [('head','零学习率 LoRA + 同步学习动作头'),('adapted','末层 Q/V LoRA + 同步学习动作头')]]
        content+='<details><summary>原图在线微调和自身基线</summary><p>4,096 张 TRAIN 图像、两轮相同曝光。秩为 8 的投影有 38,912 个可训练参数。实际两臂分别在全部 17,475 张开发图像上前向；逐场像素、输入 token、位置和自车状态摘要配对相同。单种子仍不足以区分这组微小差异。</p>'+table(['原生输入和单轨输出','PDMS','单阶段 ePDMS'],rows)+link('冻结配方和权重核验','research/lora_vlm_eval.md')+'</details>'
    return content

def native_certificates(link):
    data=read("results/proxy-certificate/summary.json")
    rows=[]
    for v,title in (("v1","PDMS"),("v2","单场 ePDMS（无 EC）")):
        for k in ("64","256"):
            a=data["protocols"][v]["sets"][k]["0.85/all_bad_witnesses/center_pass"]
            rows.append([title,k,a["effective_covered_scenes"],f'{a["scenes_with_native_violation"]} ({100*a["fraction_of_eligible_scenes_ever_violating"]:.1f}%)',f'{a["violating_native_actions"]:,} / {a["eligible_certified_actions"]:,}',a["finite_proxy_violations"]])
    html='<h3>在有几何保证的区域内，真实连续动作也会跌线吗</h3><p>从同一状态出发，以当前策略输出为中心，用原生控制器实际执行一组不同幅度的连续命令。固定 0.85 为收益阈值，先用每个坏原型对应的好原型给出一个半径，在该半径内最近邻分数必定达标。1,282 个 TRAIN 场景全部来自预先登记的两个面板交集。下表只统计原生中心也达标，且证书内部有非零实测改动的场景。</p>'
    html+=table(['原生协议','库内动作数','有效场景','至少一次真实跌线','真实跌线 / 实测命令','库内证书违例'],rows)
    html+='<p>扩大到 256 条独立实测动作后，两版均有约一成有可测邻域的场景至少出现一个真实跌线，绝大多数单条改动仍达标。这个阈值是综合驾驶分，跌线原因包括进度和约束项。'+link('原生组件与分母','results/proxy-certificate/summary.json')+' · '+link('固定状态试验','research/proxy-certificate-contract.md')+'</p>'
    html+='<p class="meta">为与并行课题保持区分，正式方法只使用静态动作库监督直接头，此处的库外命令提供独立的收益测量。'+link('选题边界与冻结前修订','research/independence.md')+'</p>'
    return html

def formal_section(link):
    d=read("records/frozen-navsim-paired.json")
    h=read("records/frozen-hug-strict.json")
    sel=read("weights/frozen-primary-v1/selection.json")
    rows=[];labels=[('v1','NAVSIM v1 PDMS','93.0'),('v2','NAVSIM v2 单阶段 ePDMS','90.7'),('navhard','NavHard 双阶段 ePDMS','45.0')]
    for k,title,threshold in labels:
        w=d['protocols'][k];n=f'{w["scenes"]:,} 场' if k!='navhard' else f'{w["groups"]} 组 / {w["scenes"]:,} 场'
        rows.append([title,n,decimal(w['all_scores'][w['primary']]),decimal(w['all_scores'][w['control']]),decimal(w['all_scores']['public-il']),threshold,'未达到'])
    scores=h['mean_hd']
    rows.append(['HUGSIM HD-Score（严格控制器）','436 场 / 81 个重建',f'{scores["primary"]:.4f}',f'{scores["control"]:.4f}',f'{scores["native"]:.4f}','0.45 以上且提升≥0.02','未达到'])
    nav_file = 'runtime/navsafe_senior_ppu/runs/formal-s0-v1/complete.json'
    alpa_file = 'results/alpasim-frozen-paired/complete.json'
    navsafe = read(nav_file) if (ROOT/nav_file).is_file() else None
    alpasim = read(alpa_file) if (ROOT/alpa_file).is_file() else None
    if navsafe is None:
        rows.append(['NavSafe-∞ 驾驶分（团队 PPU）','280 场 × 3 策略','待汇总','待汇总','待汇总','>50 且提升≥3','运行中'])
    else:
        if navsafe['status'] != 'COMPLETE_280_840_PAIRED_S0_EXPERIMENTAL_PPU':
            raise ValueError('NavSafe table requires the complete 280-scene event audit')
        arms = navsafe['scoring']['arms']
        rows.append(['NavSafe-∞ 驾驶分（团队 PPU）','280 场 × 3 策略',
                     *[decimal(arms[k]['mean_driving_score']) for k in ('primary','control','il-base')],
                     '>50 且提升≥3','达到' if navsafe['target']['il-base']['meets_both'] else '未达到'])
    if alpasim is None:
        rows.append(['AlpaSim 场景分','875 场 × 2 策略','待汇总','—','待汇总','≥0.60（普通指标）','运行中'])
    else:
        if alpasim['status'] != 'verified_875_paired_official_scores':
            raise ValueError('AlpaSim table requires all 875 paired native score rows')
        rows.append(['AlpaSim 场景分','875 场 × 2 策略',f'{alpasim["direct"]:.4f}','—',
                     f'{alpasim["native"]:.4f}','≥0.60（普通指标）','达到' if alpasim['threshold_met'] else '未达到'])
    cap=table(['冻结终评','覆盖','等秩分层主头','单阈值对照','发布 IL','委托门槛','结果'],rows)
    txt='<h3>冻结代表在正式终评中的表现</h3><p>2026-12-02 14:10 UTC 在完整开发集上冻结。主头与同预算强对照都选中独立训练的第 2 个种子。第一组与第二组官方单阶段测试是同一批 12,146 个场景的两版评分；其中 367 个场景也出现在 NavHard，因此各套结果的样本并非完全独立。所有数字均重新运行实际策略得到。</p>'+cap
    if navsafe is not None:
        x = navsafe['scoring']
        parts = []
        for key, label in [('il-base','原生 IL'),('control','同预算单层头')]:
            pair = x['primary_paired_vs'][key]
            low,high = pair['recording_ci95']
            parts.append(f'对{label}，{pair["unit_count"]} 个共同可计分场，相差 {pair["point_difference"]:+.2f} [{low:+.2f}, {high:+.2f}]')
        counts = [f'{x["arms"][k]["valid"]}/280' for k in ('primary','control','il-base')]
        txt += '<p>NavSafe 三臂有效分母依次为 '+ '、'.join(counts)+'。'+'；'.join(parts)+'。'+link('逐事件分母、配对差及分层统计',nav_file)+'</p>'
    if alpasim is not None:
        low,high = alpasim['direct_minus_native_ci95']
        txt += ('<p>AlpaSim 使用种子 20261122，875 个场景的首个真实观测逐项相同。'
                f'直接头与原生 IL 的平均场景分差为 {alpasim["direct_minus_native"]:+.4f}，按场景配对重采样的 95% 区间为 [{low:+.4f}, {high:+.4f}]。'
                +link('官方场景分与逐对回执',alpa_file)+'</p>')
    ref=d['protocols']
    intervals=[]
    for k,title,_ in labels:
        w=ref[k]['paired']['point_minus_control']['recording'];lo,hi=w['ci95']
        intervals.append(f'{title} {w["mean"]:+.2f} [{lo:+.2f}, {hi:+.2f}]')
    hg=h['primary_minus_control'];ci=hg['cluster_CI95']
    txt+='<p>相对于单阈值头，按源录制重采样的配对差和 95% 区间为 '+'，'.join(intervals)+f'。HUGSIM 相对同一消融头为 {hg["mean"]:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]，按重建重采样，S0 单次协议。'+link('全部种子及配对区间','records/frozen-navsim-paired.json')+' · '+link('HUGSIM 两种基线','records/frozen-hug-strict.json')+'</p>'
    txt+='<details><summary>独立复核、随机性与评分口径</summary><p>NavHard 需要 5,462 个 17 位的第二阶段场景标识。第一轮推理后从冻结的完整输入清单逐条恢复了被缓存截短的键，验证七个头的每个数值轨迹在恢复前后相同，正式报分的 225 组均完整。'+link('身份恢复回执','runtime/corpus-lossless/NAVHARD/complete.json')+' · '+link('两阶段官方汇总','results/frozen-primary-v1/navhard/complete.json')+'</p><p>HUGSIM 两次重复运行原生 IL 的平均 HD 为 '+f'{scores["native"]:.4f} 和 {scores["repeat_native"]:.4f}。两次起始观测与种子逐项一致，但单场闭环结果仍有波动，正文单列该不确定性。'+link('冻结配置与模型来源','weights/frozen-primary-v1/selection.json')+'</p></details>'
    corrected=read('runtime/transfer_raw1536_final_primary_corrected_heading_v1_s0/summary.json')
    cp={x['arm']:x['hdscore'] for x in corrected['per_seed_summaries']}
    txt+=f'<details><summary>另一种 HUGSIM 控制器的灵敏度检查</summary><p>使用预先登记的航向修正控制器，两臂仍覆盖相同 436 个场景。等秩分层主头 HD 为 {cp["learned"]:.4f}，原生 IL 为 {cp["native-il"]:.4f}。换控制器会改变两个模型的绝对分，两者差为 {cp["learned"]-cp["native-il"]:+.4f}。委托门槛继续按表内原生控制器判断。'+link('修正控制器单独回执','runtime/transfer_raw1536_final_primary_corrected_heading_v1_s0/summary.json')+'</p></details>'
    first=read('records/navsafe-ppu-first-pair.json')
    arms=first['arms']
    txt+='<details><summary>NavSafe-∞ 与 AlpaSim 的零样本闭环配置</summary><p>团队此前用 PPU 跑完 280 场 NavSafe-∞，四个策略共 1,120 个回合，其中 1,119 个有合法分数。其原生 IL 的 S0 驾驶分为 47.683。在同一未编辑场景上，本项目重跑原生 IL 得到 '+f'{arms["original_il"]["score"]:.3f}，新头 {arms["frozen_direct"]["score"]:.3f}。'+'二者的最初三个决策观测逐项一致。此场只用于核查接口。正式评估已冻结 280 场、三种策略，共 840 回合，并沿用团队的替代渲染、交通配置和原作者的事件评分。公开榜单使用另一套 NRE 渲染器。</p><p>AlpaSim 沿用固定 875 个场景、相同主种子和控制器，各跑新头与原生 IL，共 1,750 回合。团队已确认有书面披露授权。每个场景经首帧配对和原生分母复核，完整成绩见上表。'+link('NavSafe 闭环冻结与分母','research/navsafe-team-ppu.md')+' · '+link('真实首场配对','records/navsafe-ppu-first-pair.json')+' · '+link('AlpaSim 评测口径','research/alpasim.md')+' · '+link('披露授权','research/alpasim-publication.md')+'</p></details>'
    sensitivity = read('results/hugsim-controller-sensitivity/complete.json')
    correction = sensitivity['paired']['primary_minus_control']
    corrected = correction['corrected_heading_v1']
    txt += ('<p>在同一 436 场、八组逐场匹配的初始化下，航向修正控制器的等秩与单层 HD 分别为 0.2249 和 0.2307。'
            f'配对差 {corrected["mean"]:+.4f}，按 81 个重建场景重采样的区间 [{corrected["ci95"][0]:+.4f},{corrected["ci95"][1]:+.4f}]。'
            '把同一对模型从原版控制器换到这一控制器，等秩相对单层的差值变化 +0.0198，区间 [+0.0035,+0.0354]。'
            +link('两套控制器 3,488 个回合的配对回执','results/hugsim-controller-sensitivity/complete.json')+'</p>')
    txt += ('<details><summary>为何 NavSafe 使用双流，而 AlpaSim 保留单流</summary><p>NavSafe 在同一台 16 卡 DLC 上以双流执行 32 个场景副本的 96 个技术回合，每一份都与单流配对参考逐步相同，单位时间吞吐达到 2.044 倍。正式 280 场采用验收过的布局。AlpaSim 用两场、两臂、三次单流来源和一次同卡双流作对照。三个单流来源的实际画面、动作与 EGO 轨迹逐值相同。双流的四个终点偏离 2.02–10.20 米，首个用到不同 RGB 的决策就产生了不同应用轨迹，故 875 场保持原冻结单流设置。</p>'
            +link('NavSafe 16 卡并发门','runtime/navsafe_senior_ppu/runs/engineering-concurrency-dlc-v1/gate/complete.json')+' · '
            +link('AlpaSim 完整物理转录复验','records/alpasim-parallel-numeric.json')+'</details>')
    gate_file = ROOT/'runtime/navsafe_senior_ppu/runs/formal-s0-v1/gate/complete.json'
    duty_file = ROOT/'records/cloud-closed-loop-engineering/summary.json'
    if gate_file.exists() and duty_file.exists():
        gate = read(gate_file)
        usage = read(duty_file)['tasks']
        if gate['state'] == 'ALL_TRIOS_ACCEPTED' and len(gate['accepted_tokens']) == 16:
            nav = usage['c4-1202-navsafe-s0-gate']
            alpa = usage['c4-1202-alpasim875-part0']
            txt += ('<p class="meta">首批 16 个 NavSafe 场景的 48 个回合已通过真机验收，逐场三臂初始观测相同，计入 280 场正式分母。'
                    f'该阶段 16 卡在 {nav["observed_minutes"]} 个完整分钟的平均算力利用率为 {nav["mean_percent"]:.1f}%。'
                    f'AlpaSim 首批已完成 219 场双臂闭环，{alpa["observed_minutes"]} 个完整分钟的平均利用率为 {alpa["mean_percent"]:.1f}%。'
                    + link('NavSafe 首批回执', str(gate_file.relative_to(ROOT))) + ' · '
                    + link('逐分钟云监控', 'records/cloud-closed-loop-engineering/summary.json') + '</p>')
    accounting = 'results/frozen-execution-accounting/complete.json'
    if (ROOT/accounting).is_file():
        recap = read(accounting)
        changes = []
        for v in ('v1', 'v2'):
            cells = recap['NAVTEST'][v]['primary_minus']['control']['cells']
            for k, name in [('positive_vs_zero','单层零分，等秩正分'),('zero_vs_positive','单层正分，等秩零分'),
                            ('positive_vs_positive','两臂均为正分'),('zero_vs_zero','两臂均为零分')]:
                changes.append([v, name, f'{cells[k]["scenes"]:,}',
                                f'{cells[k]["full_denominator_contribution_pp"]["mean"]:+.3f}'])
        hcomp = recap['HUGSIM']['primary_minus']['control']
        txt += ('<details><summary>为什么同预算比较在 NAVTEST 与 HUGSIM 上方向不同</summary>'
                '<p>NAVTEST 总差可按两臂实际是否得零分拆开。每行贡献都除以全部 12,146 个场景，列内可直接相加。两版总差为正，主要来自等秩头把更多零分变成正分。两臂都为正分的场景合计略偏向单层头。复合分为零可能来自不同原因。</p>'
                + table(['正式协议','原生执行结果','场景数','对整集差的贡献（点）'],changes)
                + '<p>HUGSIM 的 436 场严格 S0 中，逐回合验得 HD 等于事件内 PDMS 乘以路线完成率。'
                + f'等秩减单层的 −0.0256 HD 中，按两臂均值作对称分解，PDMS 差贡献 {hcomp["pdms_contribution"]["mean"]:+.4f}，路线完成率差贡献 {hcomp["route_completion_contribution"]["mean"]:+.4f}。'
                + '两项均随实际闭环轨迹变化。'+link('逐项重算与重建区间',accounting)+'</p></details>')
    return txt


def qwen_section(link):
    methods = {
        'distill': '示范和固定教师',
        'hard_regression': '困难动作对距离回归',
        'single_level': '单阈值',
        'levels': '按实际收益跳幅分层',
        'rank_levels': '按收益秩等距分层',
    }
    by_group = {}
    for group, seeds in [('scratch', 2), ('grid', 3)]:
        trials = read(f'config/qwen-backbone-{group}.json')['trials']
        scores = read(f'results/qwen-{group}-tune/summary.json')
        freeze = read(f'runtime/qwen_final_v1/freeze/{group}/complete.json')
        if freeze['status'] != 'frozen_full_tune':
            raise ValueError(f'Incomplete Qwen study group {group}')
        values = {}
        for method in methods:
            names = [t['name'] for t in trials if t['objective'] == method]
            if method == 'distill' and group == 'grid':
                continue
            if len(names) != seeds:
                raise ValueError(f'Missing matched seeds in {group} {method}')
            values[method] = [decimal(mean(scores[v][n]['value'] for n in names)) for v in ('v1', 'v2')]
        by_group[group] = values
    rows = [[label, *by_group['scratch'][m], *by_group['grid'].get(m, ['—', '—'])] for m, label in methods.items()]
    html = ('<h3>同样的动作监督能否迁移到 Qwen-Drive</h3><p>第二个公开驾驶 VLM 接收同一张前视图、四个可见自车状态和导航，使用发行的单图处理器。52 个视觉槽和显式自车状态驱动自建动作头。原版完整规划器的标准输入是三相机四时刻。本组各损失共享相同的前视条件。</p>'
            + table(['完整开发集，17,475 场', '从头 v1', '从头 v2', '热启动 v1', '热启动 v2'], rows)
            + '<p>从头训练采用两个种子、26,000 步。另有三个独立起点，各经 14,000 步基础训练和 7,200 步比较训练。两种配方下，等秩分层相对单阈值的开发 ePDMS 分别提高 0.15 和 0.11 点。首骨干单阶段终评已知后才登记此次复现，第二骨干的 22 个最终头均已在其终评前冻结。'
            + link('从头训练逐种子成绩', 'results/qwen-scratch-tune/summary.json') + ' · '
            + link('热启动逐种子成绩', 'results/qwen-grid-tune/summary.json') + ' · '
            + link('冻结与原生评分口径', 'research/qwen-final-evaluation.md') + '</p>')
    full_path = 'results/qwen-final-v1/complete.json'
    if (ROOT/full_path).is_file():
        full = read(full_path)
        if full['status'] != 'accepted_qwen_front_only_separate_confirmations':
            raise ValueError('Expected accepted Qwen native scores from both frozen training schedules')
        official = []
        for name, group in [('从头训练，2 种子', 'scratch'), ('热启动，3 种子', 'grid')]:
            for version, label in [('v1','NAVTEST PDMS'), ('v2','NAVTEST ePDMS'), ('navhard','NavHard 两阶段')]:
                protocol = full['protocols'][version]['separate_families'][group]
                point = protocol['objectives']
                effect = protocol['primary_paired_statistics']['matched_training_seed_mean']['by_recording']
                lo, hi = effect['ci95_bootstrap']
                official.append([name, label, decimal(point['rank_levels']['point']['value_pp']),
                                 decimal(point['single_level']['point']['value_pp']),
                                 f'{effect["point_difference_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}]'])
        html += ('<p>每个方案都实际运行 12,146 场 NAVTEST 和 225 组 NavHard。前两列数值是提前冻结的代表种子，最后一列先在训练种子内逐场配对，再对种子取均值，区间按源录制重采样。</p>'
                 + table(['训练方案','正式协议','等秩代表','单层代表','全部种子差 [95% 区间]'], official)
                 + '<figure><img src="backbone-contrasts.svg" alt="两个驾驶 VLM 在单阶段与双阶段数据上的等秩减单阈得分差与区间"><figcaption>横线表示按相同行程重采样的 95% 区间，每个点都先配对相同训练种子。NavHard 的横轴跨度较大。括号内是训练种子数。</figcaption></figure>'
                 + '<p class="meta">'+link('22 个新头的完整原生终评、分母与全种子结果',full_path)+'</p>')
    return html

def ranking_cost_section(link):
    full=read('runtime/ranking_decision_full/summary.json')
    checked=read('runtime/ranking_decision_full/verified.json')
    if checked['profiles']!=786432 or not checked['status'].startswith('PASS'):
        raise ValueError('Missing independent decision audit')
    rows=[]
    for mode,name in [('fixed','固定几何'),('group3','每场三组可调权重'),('diag32','每场 32 个独立权重')]:
        row=[name]
        for version in ('v1','v2'):
            section=full['results'][version][mode]['groups']['all'];rate=section['strict_high_excluded'];lo,hi=rate['ci95_resampled_sessions']
            row.extend([f'{rate["count"]:,} / {rate["denominator"]:,}',f'{100*rate["fraction"]:.1f}% [{100*lo:.1f}, {100*hi:.1f}]',f'{100*section["tie_and_near_opt"]["0.0"]["fields"]["best_regret_lower"]["mean"]:.2f}'])
        rows.append(row)
    text='<h3>拟合排序，真的会选错吗？</h3><p>每个训练场景有 64 条已经逐条执行并知道真实分数的命令。轮流把每条命令当作唯一输出，找出能让最严重的排序错误最小的命令。只要这个目标的全部最优解都比同场最高分低超过 5 分，就算该场排除了高回报选择。若多个命令在目标上并列，后悔值取其中真实驾驶分最好的一个。两版训练分均按百分制展示，v2 单场分省去跨帧舒适度。</p>'
    text+=table(['度量','v1 排除场景','v1 比例与 95% 区间','v1 平均后悔','v2 排除场景','v2 比例与 95% 区间','v2 平均后悔'],rows)
    text+='<p>即使允许每个场景、每条候选利用真实标签分别选最优距离权重，仍有约三分之二的场景会排除所有高回报命令。另一套程序从实际命令和稀疏证明权重重新计算 786,432 个候选上下界，最大有符号差为 4.45×10⁻¹⁶。'+link('逐候选复验','runtime/ranking_decision_full/verified.json')+' · '+link('协议、原始命令与并列处理','research/decision-cost-of-ranking.md')+'</p>'
    continuous=read('runtime/continuous-ranking-cell-full/summary.json')
    if continuous['verified_proofs']!=12288 or not continuous['closed_ties_allow_favorable_assignment']:raise ValueError('Incomplete continuous choice audit')
    cv=[]
    for k,lab in [('fixed','固定'),('group3','三组权重'),('diag32','32 个权重')]:
        entry=[lab]
        for v in ('v1','v2'):
            stat=continuous['protocols'][v][k]['all']['metrics'];high=stat['high_excluded'];lo,hi=high['95_percent']
            entry.extend([f'{high["n"]:,} / 2,048',f'{100*high["fraction"]:.2f}% [{100*lo:.2f}, {100*hi:.2f}]',f'{100*stat["both_compatible"]["fraction"]:.2f}%'])
        cv.append(entry)
    text+='<h3>允许输出任意连续点后，能否同时拟合排序和选到好命令？</h3><p>在一个宽于真实运动学可达范围的连续坐标盒中，分别求无约束的最佳排序拟合，以及强制最近邻属于任一高收益动作时的最佳拟合。低收益动作也做同样的检查。即使把所有与高分动作并列的边界点都算作成功，仍有场景无法同时做到两件事。下表的“高低均可达”允许使用两个不同的近最优连续点，容差为 10⁻⁵。</p>'
    text+=table(['几何度量','v1 排除所有高分动作','v1 比例与区间','v1 高低均可达','v2 排除所有高分动作','v2 比例与区间','v2 高低均可达'],cv)
    text+='<p>固定几何时，两种协议分别有 61.57% 和 56.84% 的场景严格排除全部高分近邻。宽盒的最优值比一个有额外物理约束的头更自由，结论不能直接给出该头的实际驾驶分。12,288 份场景、协议与度量组合的证书均已独立复核。'+link('完整结果与各录制区间','runtime/continuous-ranking-cell-full/summary.json')+' · '+link('Voronoi 格证书与复算','research/continuous-ranking-cell.md')+'</p>'
    oracle=[]
    for key,name in [('all_edge_softplus','全部显著偏好的软损失'),('hard_regression','16 个困难偏好的回归'),('structured','结构化间隔'),('single_level_train_band','单一上层，宽度 0.10'),('levels','按原生分差积分'),('rank_levels','等秩收益层'),('winner_level','只保留同场赢家')]:
        oracle.append([name,*[f'{100*full["results"][v]["fixed"]["groups"]["all"]["finite_surrogate_oracles"][key]["exact_best_regret"]["mean"]:.2f}' for v in ('v1','v2')]])
    text+='<details><summary>同一菜单上知晓真分时，各种实际训练损失会选什么？</summary>'+table(['选择标准','v1 平均后悔','v2 平均后悔'],oracle)+'<p>评价这张表时，同一场景的真实分数既给了各个目标，又用于测量选中命令的后悔。因此可以直接识别真实赢家，低后悔也不能代替未见动作或未见行程的驾驶成绩。独立动作留出试验先封存预测，再连接原生真分。'+link('全量每场及录制区间','runtime/ranking_decision_full/summary.json')+' · '+link('动作留出合同','research/heldout-action-contract.md')+'</p></details>'
    return text


def heldout_action_section(link):
    x=read('results/heldout-action-full/equal32.json')
    y=read('results/heldout-action-full/summary.json')
    if (x['scenes'],y['test_or_tune_reads'],y['verified_D_endpoint_edges'])!=(2048,0,0):
        raise ValueError('Unexpected held-out action cohort')
    rows=[]
    for group,label in [('random_id','随机留出动作'),('geometry_block','整块留出末端位置与速度')]:
        for proto,title in [('v1','v1'),('v2','v2 单场，无 EC')]:
            a=x['methods'][group+'-'+proto]
            rows.append([label,title,decimal(a['return_levels']['seen_points']),decimal(a['return_levels']['unseen_points']),
                         decimal(a['minimax']['unseen_points']),decimal(a['nearest_E_score']['unseen_points']),decimal(a['uniform_D']['unseen_points'])])
    txt='<h3>从 32 条已知动作，能否选出另一组里的好动作？</h3><p>每场把 64 条命令一分为二。评价器只交出第一半的真实分和第二半的坐标，待所有方法选定并保存命令后，再读取第二半真分。两半交换角色，每场得两个配对结果。为核实动作数的影响，又用同样 32 条监督命令在其自身 32 条命令上做对照。后悔等于该组最优真实分减去选中命令的真实分，越小越好。</p>'
    txt+=table(['划分','协议','收益分层，已知动作','收益分层，未见动作','最坏排序违约，未见动作','最近已知分，未见动作','均匀选，未见动作'],rows)
    txt+='<figure><img src="measured-and-unseen.svg" alt="两种动作划分下三种方法从已知命令移到未见命令的真实后悔"><figcaption>随机留出时，收益分层能较好利用已知动作。整片不同几何动作留出时，直接沿用最近已知动作的分数，反而比拟合分层目标选得更好。两个半集都含 32 条命令，各法的输入信息与评价分母相同。</figcaption></figure>'
    txt+='<p>'+link('解封前的合同','research/heldout-action-contract.md')+' · '+link('八组盲预测封存','runtime/heldout_action_full_blind/complete.json')+' · '+link('完整原生后悔及区间','results/heldout-action-full/summary.json')+' · '+link('相同动作数量的对照','results/heldout-action-full/equal32.json')+'</p>'
    return txt


def cross_menu_section(link):
    path = 'runtime/cross-menu-expand2048/revealed/summary.json'
    if not (ROOT/path).is_file():
        return ''
    report = read(path)
    if (report['status'],report['scenes_full'],report['scenes_excluding_prefix']) != (
            'NATIVE_D_WIDE_BOX_FULL_AND_EXCLUDING_PREFIX_COMPLETE',2048,1792):
        raise ValueError('Expected the full independently sealed cross-menu study')
    rows = []
    for split, name in [('random_id','随机留出'),('geometry_block','方向整块留出')]:
        for v in ('v1','v2'):
            q = report['reported']['all_2048'][f'{split}-crossfit-{v}']['definitions']['two_groups']
            intervals = q['regret_interval_endpoints']
            rows.append([name,v,decimal(q['upper']['n']['mean']),q['scene_folds_empty_upper'],
                         decimal(100*intervals['best_regret_upper']['mean']),
                         decimal(100*intervals['worst_regret_lower']['mean']),
                         q['scene_folds_certified_nonempty_with_all_reachable_near_optimal']])
    return ('<h3>两组已知动作能排除多少个未见选择</h3>'
            '<p>每个场景有两组各 16 个已测命令。要求同一个连续位置在每组都能把一个近优命令放在最近处。'
            '在另 32 个动作中，逐一检验它是否能成为某个合格位置的最近动作。每个动作都可以由不同的位置作证。'
            '先封存兼容集合，再用另一进程读未见动作的原生分。两种留出方式均交换两半，因此每行覆盖 2,048 个场景、4,096 个场景与划分方向组合。</p>'
            + table(['未见动作划分','原生分','平均兼容数 / 32','空集','最好兼容后悔','最坏兼容后悔','所有兼容项均近优'],rows)
            + '<p>后悔按百分制显示，两个极值均对非空集合取平均。随机 v1 只出现 23 个已证非空且全部兼容行动都近优的组合。'
            '两组已知高分条件容许接近满分的选择，也容许损失接近百分制满分的选择。'
            '去掉早期 256 场后，随机 v1 仍平均容许 24.89 个动作，最坏兼容后悔为 97.33 分。'
            '整个项目此前已揭示该小面板和有限中心的分数，本次扩展复用了预先封存的算法、仅含证据动作分数的输入和独立验证。'
            + link('全量与去掉首批后的统计',path)+' · '+link('几何证书和分母','research/cross-menu-contract.md')+'</p>')


def tail_section(link):
    results=read('results/tail-confirm-tune/paired.json')
    if not results['training']['trials']==30:raise ValueError('Incomplete low-identity comparison')
    names=[('rank_true','保留全部原始低分身份'),('rank_orbit','精确平均低分身份的全部置换'),('rank_sample','每步抽取一种低分置换'),('rank_mean','把各低动作的秩效用填成低组均值'),('single','单一 0.10 高分层'),('minimax','缩小最严重的排序违约'),('distill','只训练记录示范与原优选教师')]
    rows=[[label,*[decimal(results['protocols'][v]['scores'][k]['mean_points']) for v in ('v1','v2')]] for k,label in names]
    txt='<h3>如果只打乱低分动作，连续头会失去什么？</h3><p>每场保留距最高分 10 分以内的所有动作与真分，仅改变低分值由哪条命令承担。三组独立起点、训练数据以及未置乱的模仿教师逐项相同。解析平均会消除低分动作的身份信息，完整 TUNE ePDMS 比保留全部真标签低 0.17 分，配对 95% 区间为 [−0.26, −0.09]。仅知道高分动作有哪些，并没有给出全部有用的训练信息。</p>'
    txt+=table(['低分处理或常规对照','三种子 PDMS','三种子单阶段 ePDMS'],rows)
    txt+='<p>均值填充对照在每个最近动作上都具有与精确置换平均相同的期望库内后悔，两者的执行 ePDMS 差为 −0.04 分 [−0.10, 0.02]。新方法的实质增益条件没有通过。'+link('事前判定与公平对照','research/tail-orbit-contract.md')+' · '+link('穷举与梯度复验','research/tail-orbit-math.md')+' · '+link('十种训练及全部区间','results/tail-confirm-tune/paired.json')+'</p>'
    return txt
