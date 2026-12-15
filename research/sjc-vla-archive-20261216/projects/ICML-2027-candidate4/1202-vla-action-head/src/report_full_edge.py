"""Full Edge controls, native score transport and independent-review follow-up evidence."""
from statistics import mean

from report_results import ROOT, read, table


def interval_row(delta, bounds):
    return f'{delta:+.3f} [{bounds[0]:+.3f}, {bounds[1]:+.3f}]'


def world_external_section(link):
    directory = 'runtime/edge-proposal-transfer/full/evaluation-v1'
    lock = f'{directory}/confirmation-lock.json'
    if not (ROOT / lock).is_file():
        return ''
    nomination = read(lock)['nomination']
    bone = nomination['bone']
    test = f'{directory}/TEST/{bone}/paired-controls.json'
    hard = f'{directory}/NAVHARD/{bone}/paired-controls.json'
    confirm = f'{directory}/confirm/{bone}/complete.json'
    if not (ROOT / test).is_file():
        return ''
    baseline = f'runtime/edge-full-controls/benchmark-v1/TEST/{bone}/complete.json'
    control = read(baseline)['protocols']
    comparison = read(test)
    rows = []
    for protocol, label in (('v1', 'NAVTEST PDMS v1'), ('v2', 'NAVTEST ePDMS v2 含 EC')):
        units = comparison['protocols'][protocol]['by_resampling_unit']
        sources = units['source_recordings']
        original = mean(row['value'] for name, row in control[protocol]['models'].items()
                        if name.rsplit('-', 1)[0] == 'drivor-v1')
        main = sources['drivor-v1']
        segments = units['log_segments']['drivor-v1']
        rows.append([label, '12,146 场', f'{original:.3f}', f'{sources["mean_points"]:.3f}',
                     interval_row(main['delta_points'], main['recording_bootstrap95']),
                     '136 短日志 '+interval_row(segments['delta_points'], segments['recording_bootstrap95'])])
    if (ROOT / hard).is_file():
        group_result = read(hard)
        original = group_result['controls']['drivor-v1']
        alternate = original.get('source_recording_bootstrap95', {}).get('value')
        rows.append(['NavHard 原生两阶段', '5,912 场 / 225 组', f'{original["points"]["value"]:.3f}',
                     f'{group_result["world_points"]["value"]:.3f}',
                     interval_row(original['delta_points']['value'], original['mapping_group_bootstrap95']['value']),
                     '34 源录制 '+interval_row(original['delta_points']['value'], alternate) if alternate else '—'])
    html = ['<h4 id="edge-world-external">冻结的 G2 多候选头与同骨干 DrivoR</h4>',
            '<p>两种头都在相同的 72,075 个 A 场景上拟合。连续对照用 80% DrivoR 轨迹与 20% 日志轨迹。'
            'G2 多候选头用内部 B 提名。其运动回归追随教师赢家，64 槽的评分和排序继续使用教师软分。'
            '部署用两协议预测概率的均值选择一条轨迹。B、C 与学生拟合录制隔离，公开教师曾训练于其中一部分录制。'
            '各行按该方法固定的两个或三个种子均匀平均。</p>',
            table(['正式协议', '覆盖', 'DrivoR 轨迹＋日志', 'World4Scorer 赢家回归',
                   '配对差与 95% 区间（44 源录制或 225 NavHard 组）', '更换分组的敏感性'], rows),
            '<p>正式 NAVTEST 的两种配对区间均包含零。源录制和短日志片段给出相同判断。'
            '内部 B、C 的 v2 为单场无 EC，正式 NAVTEST v2 包含跨帧舒适度。'
            + link('B 提名与权重', lock) + ' · ' + link('两种录制分组的正式配对回执', test)
            + ' · ' + link('原生 DrivoR 与同骨干对照', baseline) + '</p>']
    if (ROOT / hard).is_file():
        html.append('<p>' + link('225 个原生 NavHard 组的配对回执与逐种子成绩', hard) + '</p>')
    if (ROOT / confirm).is_file():
        result = read(confirm)['protocols']
        method = nomination['method']
        gains = [result[v]['scores'][method]['drivor-v1'] for v in ('v1', 'v2')]
        intervals = [interval_row(gain['delta_points'], gain['recording_bootstrap95']) for gain in gains]
        html.append('<p>独立 C 中，相对同骨干 DrivoR，PDMS 与单场无 EC ePDMS 的配对差分别为 '
                    + ' 和 '.join(intervals) + '。'+ link('C 的 6,895 场与 23 源录制', confirm) + '</p>')
    return ''.join(html)


def same_teacher_point_section(link):
    root = 'runtime/edge-proposal-transfer/full/point-external-followup-v1'
    test, hard = (f'{root}/{split}/paired-controls.json' for split in ('TEST', 'NAVHARD'))
    if not ((ROOT / test).is_file() and (ROOT / hard).is_file()):
        return ''
    test_protocols = read(test)['protocols']
    datasets = [('NAVTEST PDMS v1', test_protocols['v1'], 'source_recordings'),
                ('NAVTEST ePDMS v2 含 EC', test_protocols['v2'], 'source_recordings'),
                ('NavHard 原生两阶段', read(hard)['protocols']['navhard'], 'mapping_groups')]
    rows = []
    for name, result, unit in datasets:
        winner = result['comparators']['winner']
        ci = winner['grouped_bootstrap'][unit]['intervals95']['value']
        rows.append([name, f'{result["point_points"]["value"]:.3f}', f'{winner["points"]["value"]:.3f}',
                     interval_row(winner['point_minus_reference']['value'], ci)])
    return ('<h4>同一 World4Scorer 教师的连续单轨追补</h4><p>看到原多候选头外测后追加此对照。'
            '只按已有 G2 DESIGN 从三个连续头监督配方中封存 v2 教师赢家单轨，沿用全 A 的三个训练种子。'
            '两种头使用同一教师来源和骨干。连续单轨与候选头的运动损失、评分监督和读出仍有差异。'
            '下表区间分别按 44 源录制与 225 原生映射组配对重采样。</p>'
            + table(['正式协议', '同教师连续单轨', '同教师多候选', '单轨减多候选与 95% 区间'], rows)
            + '<p>' + link('追加登记', 'research/edge-world-point-external-followup.md') + ' · '
            + link('NAVTEST 逐协议配对回执', test) + ' · ' + link('NavHard 含 34 源录制敏感性', hard) + '</p>')


def edge_hugsim_section(link):
    root = 'runtime/edge-hugsim/formal-v1'
    native, paired = f'{root}/complete.json', f'{root}/paired-heads.json'
    if not ((ROOT / native).is_file() and (ROOT / paired).is_file()):
        return ''
    result = read(native)
    analysis = read(paired)['comparisons']
    rows = []
    for key, label in (('expert', '原生 G2 专家'), ('bc', 'G2 日志模仿'), ('main', '冻结 G2 DrivoR 轨迹＋日志')):
        values = result['metrics'][key]
        delta = analysis.get(f'{key}_minus_expert', {}).get('hdscore')
        rows.append([label, f'{100*values["hdscore"]:.3f}', f'{100*values["pdms"]:.3f}',
                     interval_row(delta['difference_points'], delta['reconstruction_bootstrap95']) if delta else '参照'])
    body = ('<h4 id="edge-hugsim-strict">G2 连续动作头的严格 HUGSIM 闭环</h4><p>三条策略各在 16 张物理卡上'
            '覆盖相同的 436 场与 81 个重建。种子 20261122，使用实时五路渲染加前长焦、过去自车状态和原版严格控制器。'
            '每场的首个真实控制请求在所有策略间逐项配对。</p>'
            + table(['闭环策略', 'HD-score（百分点）', 'PDMS（百分点）', 'HD-score 相对原生专家与 95% 区间'], rows)
            + '<p>' + link('正式原生回执', native) + ' · ' + link('81 重建的配对区间', paired) + '</p>')
    followup = 'runtime/edge-hugsim/proposals-v1'
    sources = [(f'{followup}/{stage}-native-paired.json', label) for stage, label in (
        ('all', '三条多候选正式配对'), ('native-soft-mix', '自身提案校准正式配对'), ('winner', '原始多候选正式配对'))
        if (ROOT / f'{followup}/{stage}-native-paired.json').is_file()]
    if not sources:
        return body
    activated = read(sources[0][0])
    winner = f'{followup}/winner-native-paired.json'
    rows = []
    for arm, label in (('winner', '全 A 多候选原始读出'), ('native-soft-mix', '学生自身提案值校准'),
                       ('teacher-native-soft-mix', '教师提案值校准')):
        values = activated['mean_points'].get(arm)
        if values is None:
            continue
        comparison = f'{arm}_minus_expert'
        contrasts = activated['paired'] if comparison in activated['paired'] else read(winner)['paired']
        delta = contrasts[comparison]['hdscore']
        rows.append([label, f'{values["hdscore"]:.3f}', f'{values["pdms"]:.3f}',
                     interval_row(delta['delta_points'], delta['reconstruction_bootstrap95'])])
    mix = activated['paired'].get('native-soft-mix_minus_winner')
    comparison = ''
    if mix:
        hd, pdms = (interval_row(mix[metric]['delta_points'], mix[metric]['reconstruction_bootstrap95'])
                    for metric in ('hdscore', 'pdms'))
        comparison = f'<p>自身提案值校准相对初始多候选读出的配对差，HD-score 为 {hd} 点，PDMS 为 {pdms} 点。</p>'
    return (body + '<h4>全 A 多候选生成器的零样本闭环</h4><p>固定种子 271011 的完整生成器。'
            '两种校准共享生成器并只替换价值读出。复用上表专家与日志模仿的正式回合，逐场绑定同一初始真实观测。</p>'
            + table(['闭环策略', 'HD-score（百分点）', 'PDMS（百分点）', 'HD-score 相对原生专家与 95% 区间'], rows)
            + comparison
            + '<p>' + ' · '.join(link(label, path) for path, label in sources) + ' · '
            + link('固定权重与物理卡验收', 'records/edge-cluster/hugsim-proposals-handoff.md') + '</p>')


def same_budget_refit_section(link):
    root = 'runtime/edge-full-support'
    test = f'{root}/navtest-refit-followup-v1/complete.json'
    hard = f'{root}/navhard-refit-followup-v1/complete.json'
    if not ((ROOT / test).is_file() and (ROOT / hard).is_file()):
        return ''
    methods = ('original', 'soft-teacher', 'native-student', 'native-soft-mix')
    rows = []
    for version, label in (('v1', 'NAVTEST PDMS v1'), ('v2', 'NAVTEST ePDMS v2 含 EC')):
        result = read(test)['protocols'][version]
        scores = [mean(v for key, v in result['by_seed_points'].items() if key.rsplit('-', 1)[0] == m) for m in methods]
        contrast = result['comparisons']['native-soft-mix_minus_soft-teacher']
        low, high = contrast['bootstrap']['source_recordings']['interval95']
        rows.append([label, *[f'{score:.3f}' for score in scores], f'{contrast["delta_points"]:+.4f} [{low:+.4f}, {high:+.4f}]'])
    result = read(hard)
    values = result['per_seed_points']
    scores = [mean(v['value'] for key, v in values.items() if key.rsplit('-', 1)[0] == m) for m in methods]
    contrast = result['paired']['soft-teacher_minus_native-soft-mix']
    low, high = contrast['bootstrap']['mapping_groups']['intervals95']['value']
    rows.append(['NavHard 原生两阶段', *[f'{score:.3f}' for score in scores], interval_row(-contrast['points']['value'], (-high, -low))])
    return ('<h4>相同 5,120 场预算下的值重训对照</h4><p>审稿后追加。每个头使用同一完整生成器和两种子。'
            '纯软分重训的正式成绩接近原始读出。学生原生值与软分混合在 NAVTEST v1 高于纯软分，v2 区间微跨零，'
            'NavHard 原生两阶段低于纯软分。配对按 NAVTEST 的 44 个源录制和 NavHard 的 225 个原生映射组重采样。</p>'
            + table(['正式协议', '原始读出', '纯教师软分', '纯学生原生值', '学生原生值＋软分', '混合减纯软分与 95% 区间'], rows)
            + '<p>' + link('NAVTEST 原生回执与双分组', test) + ' · ' + link('NavHard 含 34 源录制敏感性', hard) + '</p>')


def full_edge_section(link):
    fragments=['<h3 id="large-edge">72,075 场拟合后的共享动作头</h3>']
    rows=[]
    for family,title in [('release','发布版'),('sft-g2','G2')]:
        name=f'runtime/edge-full-controls/native-v1/design/{family}/complete.json'
        if not (ROOT/name).exists():continue
        protocols=read(name)['protocols']
        for method,label in [('bc','日志模仿'),('drivor-v1','DrivoR 轨迹＋日志'),('static-components','静态候选分项打分'),('static-total','静态候选总分打分')]:
            v1=protocols['v1']['scores'][method];v2=protocols['v2']['scores'][method]
            rows.append([link(title,name),label,f'{v1["mean_points"]:.2f}',f'{v2["mean_points"]:.2f}',f'{v2["paired_delta_bc_points"]:+.2f}'])
    if rows:
        fragments+=['<p>此处每个动作头在 A 的 85 段录制拟合。每臂都训练 12 轮，保留 72,075 个实际输入，随后在 B 的 6,843 场、22 个录制上执行三个固定种子。这是项目内部设计集，完整基准另由正式原生评价器出分。</p>',table(['骨干','监督或读出','设计集 PDMS','设计集单场 ePDMS','ePDMS 相对日志模仿'],rows)]
    lock='runtime/edge-full-controls/native-v1/confirmation-lock.json'
    if (ROOT/lock).is_file():fragments+=['<p>'+link('B 冻结的策略和全部 24 个权重摘要',lock)+'</p>']
    results=[]
    for bone in ('release','sft-g2'):
        for split in ('TEST','NAVHARD'):
            file=f'runtime/edge-full-controls/benchmark-v1/{split}/{bone}/complete.json'
            if not (ROOT/file).is_file():continue
            doc=read(file)
            for v,block in doc['protocols'].items():
                for method in ('bc','drivor-v1','static-components','static-total'):
                    values=[block['models'][f'{method}-{s}']['value'] for s in (270991,270992,270993)]
                    results += [[link(bone,file),split,v,method,f'{values[0]:.2f}',f'{sum(values)/3:.2f}']]
    if results:
        fragments+=['<h4>现有全量原生成绩</h4>',table(['骨干','测试集','协议','方法','固定首种子','三种子均值'],results)]
    fragments.append(world_external_section(link))
    fragments.append(same_teacher_point_section(link))
    fragments.append(edge_hugsim_section(link))
    fragments.append(same_budget_refit_section(link))
    factorial='runtime/edge-own-support/factorial/confirm.json'
    if (ROOT/factorial).is_file():
        rows=[]
        for b,by_version in read(factorial)['by_backbone'].items():
            for v,x in by_version.items():
                sc=x['pdms_or_epdms'];diff=x['interaction_native_minus_soft_action_effect'];ci=diff['ci95'];rows.append([b,v,*[f'{sc[m]:.2f}' for m in ('native-teacher','native-student','soft-teacher','soft-student')],f'{diff["mean_pp"]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]'])
        fragments+=['<h3 id="four-actions">同一批轨迹上的四个对照</h3><p>每行的 64 个学生动作、观测、打分器结构、初始化和优化预算都一样。给教师轨迹标的分数通过同号槽传给学生；另外两臂直接给学生实际输出的 8 个位姿评分。每个读出都对两协议执行相同的唯一动作。末列比较“换到学生动作”的增益在原生分下比在软教师下大几分。</p>',table(['骨干','协议','原生标教师动作','原生标学生动作','软分标教师动作','软分标学生动作','两种动作效应之差与区间'],rows),'<p>'+link('23 组录制的全部四格回执',factorial)+' · '+link('给外部动作的真实 World4Scorer 前向','research/edge-world-foreign-actions.md')+'</p>']
    paired='runtime/edge-own-support/evaluation/teacher-native-soft-mix/confirm/matched-contrast.json'
    if (ROOT/paired).is_file():
        rr=read(paired)['own_minus_teacher_native_in_same_soft_mix']['v2'];fragments += [f'<p>固定同一半的教师软分，只将另一半原生分从教师动作移到学生动作，发布版和 G2 的确认 ePDMS 分别提高 {rr["release"]["mean_pp"]:.2f} 和 {rr["sft-g2"]["mean_pp"]:.2f} 分。该匹配控制在看到设计集提名后增补。'+link('匹配混合与原实现逐参数复核',paired)+'</p>']
    p='runtime/trained-cell-operating-point/full/complete.json'
    if (ROOT/p).is_file():
        d=read(p);rows=[]
        for v,roles in d['protocols'].items():
            for method in ('hard-regression','rank-levels','single-level'):
                m=[roles['certified'][f'{method}-s{s}'] for s in (1,2,3)];rows.append([v,method,m[0]['n'],' / '.join(str(i['interval_verified_below_high_bound']) for i in m),' / '.join(str(i['actual_nearest_is_high']) for i in m),f'{sum(i["native_pp"] for i in m)/3:.2f}'])
        fragments+=['<details><summary>盲审后追加复核 · 证书何时约束真正训练的共享策略</summary><p>在原有物理证书覆盖的同一批训练场景上，重新执行八种训练目标、每种三个共享模型。只有当实际输出的比较损失严格低于所有高分候选区域的已证下界，才能据此解释该次选轨。计数只收录用真实控制 logits 做高精度区间复核的命中。该追加分析不在已盲审的 PDF 内。</p>',table(['协议','共享模型','已认证场景','损失确实低于下界（三种子）','实际最近邻属于高分带（三种子）','训练场景原生分均值'],rows),'<p>'+link('24 个头的逐场比较与数值复核',p)+'</p></details>']
    verified='delivery/reviewed-20261204/source-verification.json'
    if (ROOT/verified).is_file():fragments+=['<p>'+link('双盲审通过的正文与附录 PDF','delivery/reviewed-20261204/manuscript.pdf')+' · '+link('LaTeX 完整源文件','delivery/reviewed-20261204/manuscript-source.zip')+' · '+link('22 页独立重编译逐页校验',verified)+' · '+link('两次全新直接盲审验收','delivery/reviewed-20261204/acceptance.json')+'</p>']
    return ''.join(fragments)
