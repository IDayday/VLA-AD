"""Recent replications, revised manuscript and zero-shot benchmark assessments."""
from report_results import ROOT,read,table
from report_evening_checks import check_tables


def local_readout(link):
    from edge_evening.local_readout_tables import ALTERNATE_RULES,ALTERNATE_SEEDS,CONTROLS,NOMINEE,TRANSFER,WAYMO,evidence,interval

    d=evidence()
    title={NOMINEE:'B 冻结行为近邻插值',TRANSFER:'局部簇均值再插值',
           'same-epsilon-hard':'相同 ε，直接执行行为近邻','same-gate-winner-pull':'六分项赢家加相同门限插值',
           'same-epsilon-ungated':'相同 ε，无门插值'}
    def value(a, key):
        return f'{d[key][a]:.3f}' if a in d[key] else '待原生验收'
    rows=[[title[a],value(a,'pdms'),value(a,'epdms'),value(a,'navhard')] for a in (NOMINEE,TRANSFER)]
    for a in CONTROLS:
        scores=[d['controls'].get(('TEST',v),{}).get(a) for v in ('v1','v2')]
        rows.append([title[a],*[f'{s["value"]:.3f}' if s else '待原生验收' for s in scores],value(a,'navhard')])
    out=['<h3 id="local-readout">固定同一生成器和评分头后的实轨改动</h3>',
         f'<p>B 冻结的同一策略在完整 12,146 场以同一份预测取得 <strong>{value(NOMINEE,"pdms")} PDMS / {value(NOMINEE,"epdms")} ePDMS</strong>。'
         '它在两列评分都接近固定赢家的候选中取离独立 DrivoR 参考最近的一条，在最大距离与航向差门内向参考插值三分之一。'
         '全源下改原生标签所对应的轨迹与改变部署动作是两个独立对照。'+
         link('双协议轨迹与原生回执','delivery/edge-g2-94-92/verification.json')+' · '+
         link('可运行权重和实际观察重放','delivery/edge-g2-94-92/README.md')+'</p>',
         table(['冻结输出','NAVTEST PDMS','NAVTEST ePDMS','NavHard'],rows)]
    package='delivery/edge-g2-ungated/verification.json'
    if (ROOT/package).is_file():
        proof=read(package); test=proof['offline']['TEST']['protocols']; live=proof['hugsim']['score']
        if proof['status']!='VERIFIED_FIXED_UNGATED_READOUT_AND_NATIVE_RECEIPTS':
            raise ValueError('Expected the verified portable ungated readout')
        out.append(f'<p>同一无门读出得到 <strong>{test["v1"]["value"]:.3f} PDMS / {test["v2"]["value"]:.3f} ePDMS / HUGSIM {live:.4f} HD</strong>。'
                   '无门在首轮 NAVTEST v2 后登记，完整 TUNE 复验后冻结用于 HUGSIM。其 HUGSIM 达到先前的 0.400，距离当前 0.450 目标约 0.037。'+
                   link('无门读出运行入口、权重与签名','delivery/edge-g2-ungated/README.md')+' · '+link('统一原生验证',package)+'</p>')
    pairs=[]
    dual=('confirm','v1') in d['controls'] and ('TEST','v1') in d['controls']
    for a in CONTROLS:
        columns=(('confirm','v1'),('confirm','v2'),('TEST','v1'),('TEST','v2')) if dual else (('confirm','v2'),('TEST','v2'))
        pairs.append([title[a],*[interval(d['controls'][key][a]) for key in columns]])
    pair_names=['独立 C PDMS','独立 C ePDMS','正式 NAVTEST PDMS','正式 NAVTEST ePDMS'] if dual else ['独立 C ePDMS','正式 NAVTEST ePDMS']
    out+=['<details open><summary>同阈值与同插值的公平对照</summary><p>这些对照在初次看到正式 v2 后登记。'
          '独立 C 含 6,895 场和 23 个源录制，5,750 场有效计算跨帧舒适度。表中差值方向为总体提名减追加对照。'
          '插值及行为近邻选择的增益在两组 ePDMS 中均可复核。无门插值的 ePDMS 更高，局部簇均值的正式 NAVTEST 点估计略低于简单双轨插值。</p>',
          table(['机制对照',*[v+' 差，95%区间' for v in pair_names]],pairs),
          '<p>原 B 提名在 '+d['chronology_utc'][0]+' 验收，首份目标 v2 完成于 '+d['chronology_utc'][1]+
          '。无门对照登记于 '+d['chronology_utc'][2]+'。</p>',
          '<p>'+link('固定阈值与完整复验','research/edge-local-controls-evidence.md')+'</p></details>']
    if d['tune']:
        tune=d['tune']['results']
        order=(('b-nominee',title[NOMINEE]),('same-epsilon-ungated',title['same-epsilon-ungated']),
               ('same-epsilon-hard',title['same-epsilon-hard']),('six-components','固定六分项赢家'))
        out+=['<details><summary>四个冻结读出的完整 TUNE 确认</summary><p>TUNE 的 17,475 场来自 32 个独立录制，本轮原 B/C/TEST 没有重叠。'
              '更早的研究和 G2 骨干选择曾使用这一标准划分。</p>',
              table(['固定输出','PDMS','完整 ePDMS','有效跨帧舒适度'],[[label,f'{tune["v1"]["scores"][k]:.3f}',
                  f'{tune["v2"]["scores"][k]:.3f}',f'{tune["v2"]["ec_valid"][k]:,}'] for k,label in order]),
              '<p>无门减有门的 PDMS 为 '+interval(tune['v1']['paired']['same-epsilon-ungated minus b-nominee'])+
              '，ePDMS 为 '+interval(tune['v2']['paired']['same-epsilon-ungated minus b-nominee'])+'。'+
              link('事前锁定','research/edge-local-tune-confirmation.md')+' · '+
              link('正式配对回执','runtime/edge-local-consensus/tune-confirmation/official/TUNE/paired.json')+'</p></details>']
    if d['seeds']:
        out+=['<details><summary>固定动作读出跨生成器复核</summary><p>271012 使用自己的原生和软混合评分器。'
              '271071–271074 分别使用各自训练的软评分器。三个读出只改变如何执行同一个行为近邻。'
              '三个规则均使用事前冻结的 0.008 两列分差、三分之一插值权重以及适用的 4 米和 0.35 弧度门限。</p>']
        for split,label in (('confirm','源 C'),('TEST','NAVTEST')):
            data=d['seeds'][split]
            rows=[]
            for seed in ALTERNATE_SEEDS:
                for n,rule in enumerate(ALTERNATE_RULES):
                    method=('同阈值硬近邻','门内插值','无门插值')[n]
                    scores=[f'{data["results"][v]["scores"][f"s{seed}-{rule}"]:.3f}' for v in ('v1','v2')]
                    diffs=[interval(data['results'][v]['paired'][str(seed)][rule+' minus hard']) if rule!='hard' else '—' for v in ('v1','v2')]
                    rows.append([str(seed),method,*scores,*diffs])
            out+=[f'<p>{label} 的共同预测覆盖 {data["rows"]:,} 场和 {data["recordings"]} 个录制。</p>',
                  table(['生成器','政策','PDMS','完整 ePDMS','PDMS 减硬轨，95%区间','ePDMS 减硬轨，95%区间'],rows),
                  '<p>'+link('正式配对原始回执',f'runtime/edge-local-consensus/seed-robustness/{split}/paired.json')+'</p>']
        out.append('<p>'+link('事前规则与配对边界','research/edge-local-seed-robustness.md')+'</p></details>')
    if ('NAVHARD','navhard') in d['controls']:
        nh=d['controls'][('NAVHARD','navhard')]
        out+=['<details><summary>NavHard 全量双阶段</summary><p>覆盖 5,912 个请求、225 个官方组与 34 个源录制。'
              f'总体提名得 {d["navhard"][NOMINEE]:.3f}，固定六分项 {d["navhard"]["six-components"]:.3f}。'
              '三个同阈值和几何门对照的配对区间均跨零。</p>',
              table(['固定对照','原生 NavHard','总体减去对照，95%区间'],[[title[a],f'{nh[a]["value"]:.3f}',interval(nh[a])] for a in CONTROLS]),
              '<p>'+link('逐录制配对及第一、第二阶段','runtime/edge-local-consensus/control-audit/official/NAVHARD/paired.json')+'</p></details>']
    labels=('B 冻结行为近邻插值','局部簇均值再插值','旧硬行为近邻','三次 DrivoR 整轨均值','同阈值无门插值')
    wy=d['waymo']['scores']
    out+=['<details><summary>该读出的零样本 Waymo 与 HUGSIM</summary><p>同一 Waymo 人评清单有 479 帧、478 个序列。四秒动作使用已固定的末速方式补至官方五秒协议。</p>',
          table(['冻结输出','Waymo RFS Overall','共同四秒 ADE，米'],[[n,f'{wy[a]["rfs"]:.3f}',f'{wy[a]["ade4"]:.3f}'] for a,n in zip(WAYMO,labels,strict=True)])]
    wp=d['waymo']['comparisons']; prefix='local-same-epsilon-ungated minus '
    out.append('<p>无门相对原 B 头、三头 DrivoR 均值以及共同时间口径的 G2 原生专家，RFS 配对差依次为 '+
               '、'.join(interval(wp[prefix+k]) for k in ('local-nominee','local-drivor-mean','expert'))+'。'+
               link('统一原生分数和逐录制配对','results/evening-scorecard/waymo.json')+'</p>')
    h=d['hug'].get('scores',{})
    hug_names=(('local-nominee','总体提名'),('local-hard-behavior','旧同菜单硬行为，ε=.0025'),('winner','原始64候选'),
               ('world-point-v2','同教师单轨'),('local-same-epsilon-ungated','同阈值无门插值'),('compact-nominee','源 B 选定的直接头'),
               ('native-soft-mix','前版校准提议头'),('expert','原生 G2 专家参考'),('local-same-epsilon-hard','同阈值硬轨，ε=.008'))
    completed=[[n,f'{h[a]["hdscore"]:.4f}'] for a,n in hug_names if a in h]
    if completed:
        out.append(table(['航向修正版 HUGSIM，436场','HD-Score'],completed))
    effect=d['hug'].get('comparisons',{}).get('compact-nominee minus local-nominee')
    if effect:
        def against_direct(k):
            v=effect[k]; lo,hi=v['ci95']
            return interval({'diff':-v['difference'],'ci95':[-hi,-lo]})
        out.append('<p>总体提名相对源 B 直接头的 HD-Score 差为 '+against_direct('hdscore')+'。舒适得分 '+against_direct('c')+
                   '，路线完成 '+against_direct('rc')+'，可行驶合规 '+against_direct('dac')+'。其碰撞规避与 TTC 得分较高。 '
                   '这些差值按81个重建配对，描述两种策略各自走出的实际回合。'+
                   link('逐场配对与分项回执','results/evening-scorecard/hugsim/paired.json')+'</p>')
    if d['hug_motion']:
        m=d['hug_motion']['metrics']
        rows=[]
        for label,k,factor in (('低于0.5米每秒，%','stopped_steps',100),('实际倒退，%','backward_ego_steps',100),
                               ('首路点位于车后，%','rearward_command_steps',100),('0.5秒跟踪误差，米','tracking_error_m',1)):
            v=m[k]
            rows.append([label,*[f'{factor*p:.3f}' for p in v['means']],interval({'difference':factor*v['difference'], 'ci95':[factor*x for x in v['ci95']]})])
        out.append(table(['实际回合观察','总体提名','源 B 直接头','总体减直接，95%区间'],rows))
        out.append('<p>'+link('436对初态、首个动作分歧与逐回合运动','runtime/edge-evening/hug-control-diagnostic/paired-compact-nominee.json')+'</p>')
    if d['hug_hard_motion']:
        vs=d['hug_hard_motion']['metrics']; rates=[100*x for x in vs['backward_ego_steps']['means']]
        out.append(f'<p>同菜单硬轨的 HD-Score 为 {h["local-hard-behavior"]["hdscore"]:.4f}，总体提名减硬轨 {interval(vs["hdscore"])}。'
                   f'总体与硬轨的实际倒退步比例为 {rates[0]:.2f}% 和 {rates[1]:.2f}%。'+
                   link('全量同菜单回合运动配对','runtime/edge-evening/hug-control-diagnostic/paired-local-hard-behavior.json')+'</p>')
    if d['hug_ungated_motion']:
        m=d['hug_ungated_motion']['metrics']; ungated='local-same-epsilon-ungated'
        v=d['hug']['comparisons'][ungated+' minus local-nominee']['hdscore']
        direct=d['hug']['comparisons']['compact-nominee minus '+ungated]['hdscore']
        against_direct={'difference':-direct['difference'],'ci95':[-x for x in reversed(direct['ci95'])]}
        reverse=[100*x for x in m['backward_ego_steps']['means']]; low=[100*x for x in m['stopped_steps']['means']]
        out.append(f'<p>同阈值无门臂在 HUGSIM 取得 <strong>{h[ungated]["hdscore"]:.4f}</strong>，提高 {interval(v)}。'
                   f'相对源 B 直接头差 {interval(against_direct)}。去门后实际倒退步由 {reverse[0]:.2f}% 降至 {reverse[1]:.2f}%，'
                   f'低速步由 {low[0]:.2f}% 降至 {low[1]:.2f}%。该无门臂在本次闭环前已冻结。'+
                   link('无门与原头的全量运动配对','runtime/edge-evening/hug-control-diagnostic/paired-local-same-epsilon-ungated.json')+'</p>')
        matching=d['hug']['comparisons'].get(ungated+' minus local-same-epsilon-hard')
        if matching:
            out.append('<p>后登记的两臂共用 ε=.008。无门插值减同一硬行为候选的实际配对 HD 差 '
                       +interval(matching['hdscore'])+'。'+link('原生436场配对','results/evening-scorecard/hugsim/paired.json')+'</p>')
    if d['hug_late_reversal']:
        rows=[]
        for e in d['hug_late_reversal']['episodes']:
            scores=e['forced_scores']; hard=scores['same-epsilon-hard']; direct=scores['drivor-mean']
            motion=d['hug_late_reversal']['motion'][e['case']['scenario']]
            rows.append([e['case']['source'],str(e['prefix_steps']),f'{hard["hdscore"]:.4f}',f'{direct["hdscore"]:.4f}',
                         str(motion['same-epsilon-hard']['negative_speed_count']),str(motion['drivor-mean']['negative_speed_count'])])
        out.append(table(['共同前缀中的场景来源','分支步','硬轨 HD','DrivoR HD','硬轨随后8步倒退','DrivoR随后8步倒退'],rows))
        out.append('<p>两个分支只替换一次实际发令，随后均恢复原总体头。Waymo 的两个分支都发生碰撞。历史 KITTI-360 回合的首个控制与重跑硬轨相同，但随后分离。表内只比较两次重跑的共同前缀分支，样本专门选择真实失败。'+
                   link('原生分支回执','runtime/edge-evening/hug-control-diagnostic/late-reversal/probe/accepted-reversal-diagnostic.json')+' '+
                   link('逐步速度与历史观测复核','runtime/edge-evening/hug-control-diagnostic/late-reversal/probe/motion-audit.json')+'</p>')
    waiting=[n for a,n in hug_names[:5] if a not in h]
    if waiting:
        out.append('<p>同控制器正式配对正在等待'+ '、'.join(waiting)+'的全量回执。</p>')
    out.append('<p>'+link('外域冻结条件、逐场配对与进度','research/edge-local-consensus-transfer.md')+'</p></details>')
    if d['navsafe_paired_old']:
        navsafe=d['navsafe_paired_old']; scores=navsafe['scores']
        out.append(f'<p>团队 PPU 闭环版 NavSafe-∞ 的完整 {navsafe["scenes"]} 场已配对，包含 {navsafe["recordings"]} 个原录制。'
                   f'旧校准提议头与同生成器原赢家分别为 {scores["native-soft-mix"]:.3f} 和 {scores["winner"]:.3f}，差 {interval(navsafe["paired"])}。'
                   '该结果对应之前冻结的动作头。'+link('正式逐场配对回执','runtime/edge-external/navsafe/paired-aggregate-v1/complete.json')+'</p>')
    if d['navsafe_paired_new']:
        navsafe=d['navsafe_paired_new']; scores=navsafe['scores']
        provenance='独立 CPU 汇总' if navsafe['independent_aggregation'] else '公共正式汇总'
        out.append(f'<p>同一 NavSafe-∞ 场景中，新 B 总体提名与源选硬轨分别为 {scores[NOMINEE]:.3f} 和 {scores["hard-behavior"]:.3f}。'
                   f'差 {interval(navsafe["paired"])}，{navsafe["scenes"]} 场均有原生回执。源选硬轨使用自身冻结的分差门。'+
                   link(provenance,navsafe['receipt'])+'</p>')
    if d['navsafe_expert']:
        expert=d['navsafe_expert']
        hard=('源选硬轨相对专家 '+interval(expert['hard_minus'])+'。'+link('源硬轨与专家回执',expert['hard_minus']['receipt'])) if expert['hard_minus'] else ''
        out.append(f'<p>原生同骨干 G2 专家在相同 280 场得到 {expert["score"]:.3f}，新总体提名减专家的逐录制配对差 '
                   f'{interval(expert["nominee_minus"])}。'+hard+link('原生专家同场配对',expert['receipt'])+'</p>')
    if d['intermediate_native']:
        source=d['intermediate_native']; rows=[]
        for protocol,label in (('v1','v1 PDMS'),('v2','场内 v2')):
            r=source['results'][protocol]
            rows.append([label,interval(r['four_minus_fixed_one_third_pp']),interval(r['four_minus_endpoint_oracle_pp']),
                         str(r['endpoints_beaten_gt2_scenes']),str(r['endpoints_beaten_gt2_recordings'])])
        out+=['<details><summary>端点标签与实际中间动作</summary><p>1,024 个源 A 场景来自 85 个录制，每场双协议原生重放固定四条动作。'
              '两条中间命令在两协议的行驶合规项都各有一次低于两端，真实中间动作的额外收益范围没有达到登记的跨录制门，因此停止训练新策略。</p>',
              table(['协议','四轨逐场最佳减固定1/3','四轨逐场最佳减最佳端点','内点高于两端2分的场','涉及录制'],rows),
              '<p>'+link('源域真重放证据和分项','research/edge-intermediate-native-evidence.md')+'</p></details>']
    if d['locomotion']:
        motion=d['locomotion']; a=motion['A']; panels=motion['panels']['cohorts']; b=panels['design']; c=panels['confirm']
        rows=[[label,*[f'{panels[role]["results"][v]["means"][arm]:.4f}' for role,v in (('design','v1'),('design','v2'),('confirm','v1'),('confirm','v2'))]]
              for arm,label in (('base','原动作'),('signed','有符号速重建'),('nonnegative','非负速重建'))]
        out+=['<details><summary>按纵向位移触发的条件修正</summary><p>在看到 HUGSIM 轨迹晚段的停车与倒退后登记。'
              f'全 A {a["rows"]:,} 条实际动作中，{a["original_negative_scenes"]:,} 条含真实负纵向段，满足直出参考前进门的有 {a["triggered"]:,} 条。'
              f'B 与 C 只改 {b["geometry"]["base"]["active"]:,} 和 {c["geometry"]["base"]["active"]:,} 条，门外逐位保留。'
              '两种重建来自同一个有符号逆解，变化只有积分时的速度下界。非负速臂消除了 B/C 触发命令中的负段，原生双协议保留通过事前门。</p>',
              table(['条件发令','B PDMS','B 完整 ePDMS','C PDMS','C 完整 ePDMS'],rows),
              '<p>'+link('规则与来源','research/edge-local-locomotion-gate.md')+' · '+
              link('全A动作审计','runtime/edge-local-locomotion/full-A.json')+' · '+
              link('原生B/C逐录制配对','runtime/edge-local-locomotion/paired.json')+'</p>']
        if motion['closed']:
            o=motion['closed']; out.append(f'<p>同控制器436场修正后的HD-Score为 {o["scores"]["hdscore"]:.4f}，相对原动作 '+interval(o['relative_to_original']['hdscore'])+
                                          f'。门在 {o["triggered_episodes"]} 场触发。'+link('动作与配对回执','runtime/edge-local-locomotion/hugsim-native-paired.json')+'</p>')
        stop_path='runtime/edge-local-forward-replacement/source-stop.json'
        if (ROOT/stop_path).is_file():
            stop=read(stop_path)
            if stop['status'] != 'STOP_RECORDING_PROTECTION_IN_B_AND_C' or stop['new_native_scores']:
                raise ValueError('Forward-replacement source stop receipt changed')
            rows=[]
            for role,label in (('design','B'),('confirm','C')):
                support=stop['coverage'][role]; geometry=support['geometry']
                rows.append([label,f'{support["recorded_reverse"]}',f'{geometry["whole-drivor"]["recorded_reverse_changed"]}',
                             *[f'{geometry[arm]["recorded_forward_ade_gain_m"]:.3f}' for arm in ('whole-drivor','forward-candidate')]])
            out.append(table(['源域','实际倒车记录','两种替换实际更改倒车命令数','整条 DrivoR 前进 ADE 改善，米',
                              '候选前进 ADE 改善，米'],rows))
            out.append('<p>相同触发条件下，整条 DrivoR 与前进候选都违反源域倒车保护。两个替换止于录制轨迹对照，未生成新增原生驾驶分数。'+
                       link('分组与停止依据','research/edge-local-forward-replacement-evidence.md')+' · '+link('停止回执',stop_path)+'</p>')
        out.append('</details>')
    if d['teacher_reference']:
        teacher=d['teacher_reference']; rows=[]
        for role,name in (('design','全 B'),('confirm','独立 C')):
            p=teacher['panels'][role]
            for key,title in (('hard','同阈值硬近邻'),('pull','门内三分之一插值')):
                arm=key+'-drivor'
                rows.append([name+' '+title,*[interval(r) for r in (p['recorded_ADE']['g2_improvement'][arm],
                   p['native']['v1']['g2_minus'][arm],p['native']['v2']['g2_minus'][arm])]])
        out+=['<details><summary>同容量蒸馏专家作行为参考</summary><p>两组直接参考使用相同5,120个源A输入、模型和训练量，只改变教师。'
              'G2 参考提高日志轨迹一致性，硬选择的原生结果未过预先登记的非劣门，插值的原生 PDMS 损失更大。'
              '该分支止于源域。</p>',table(['G2参考减同容量DrivoR','记录 ADE 改善，米','PDMS 差','完整 ePDMS 差'],rows),
              '<p>'+link('完整A/B/C与偏移配对的真实结果','research/edge-matched-teacher-reference-evidence.md')+'</p></details>']
    return ''.join(out)


def recovery_readout(link):
    base='runtime/edge-source-recovery/official/'
    native={split:base+split+'/complete.json' for split in ('TEST','NAVHARD')}
    pairs=base+'matched-exposure-pairs.json'
    if not all((ROOT/path).is_file() for path in (*native.values(),pairs)):
        return ''
    test=read(native['TEST'])['protocols']
    hard=read(native['NAVHARD'])['protocols']['navhard']['means']
    names=(('baseline-mean','普通直出'),('repeat-clean-mean','重复原图，同曝光'),('copy-clean-label-mean','偏移观测配原图动作'),
           ('live-expert-recovery-mean','偏移观测重新问专家'),('recorded-recovery-mean','记录恢复示范'))
    rows=[[label,*[f'{test[v]["means"][key]["score"]:.3f}' for v in ('v1','v2')],
           *[f'{hard[key][m]:.3f}' for m in ('value','stage1','stage2')]] for key,label in names]
    match=read(pairs)['results']['navhard']['paired']
    pp=match['recorded-recovery-mean minus repeat-clean-mean']['value']
    stage=match['recorded-recovery-mean minus baseline-mean']['stage2']
    return ''.join(['<details><summary>源偏移恢复头的正式配对</summary>',
           '<p>记录恢复示范对普通直出的 NavHard 第二阶段差为 '+f'{stage["diff"]:+.3f} '
           f'[{stage["ci95"][0]:.3f}, {stage["ci95"][1]:.3f}]。相对重复原图同曝光控制，总分差为 '
           f'{pp["diff"]:+.3f} [{pp["ci95"][0]:.3f}, {pp["ci95"][1]:.3f}]。同一示范头在干净 NAVTEST 两版均低于普通直出。</p>',
           table(['冻结动作','PDMS','完整 ePDMS','NavHard','一级','二级'],rows),
           '<p>'+link('原生结果、共同录制配对与后续源门','research/edge-source-recovery-evidence.md')+' · '+
           link('匹配曝光的逐指标回执',pairs)+'</p></details>'])


def evening(link):
    if not (ROOT/"delivery/reading-draft-v2/version.json").is_file():
        return ""
    out=['<section id="evening"><h2>此前的论文版本和独立复验</h2><p>'+
         link('上一轮 41 页稿 · 正文和附录','delivery/reading-draft-v2/manuscript.pdf')+' · '+
         link('初稿 LaTeX 源文件','delivery/reading-draft-v2/manuscript-source.zip')+' · '+
         link('原来两位盲审人首读的 PDF','delivery/two-primary-reviewed/manuscript.pdf')+' · '+
         link('原版本的独立审稿回执','delivery/two-primary-reviewed/acceptance.json')+'</p>']
    out.append('<p>四个新生成器种子的实验证实，大的分差来自整套候选生成与选择方法。固定候选后，给软评分加入实际回报的增益主要出现在单阶段 PDMS，双阶段分数可以下降。下表各差值均在相同录制上配对。</p>')
    rows=[]
    for bone,title in (("release","原始 Edge"),("sft-g2","G2 Edge")):
        row=[title]
        for scope,protocol in (("TEST","v1"),("TEST","v2"),("NAVHARD","navhard")):
            p=f"runtime/edge-generator-seed-replication/{bone}/{scope}/paired-summary.json";j=read(p)["protocols"][protocol];a,b=j["paired_recording_ci95"]
            row.append(link(f'{j["winner_minus_point"]:+.2f} [{a:.2f}, {b:.2f}]',p))
        rows.append(row)
    out+=[table(['相同教师，四种子，多轨减单轨','PDMS 差','单阶段 ePDMS 差','双阶段 ePDMS 差'],rows)]
    p="runtime/edge-evening/full-source-matched-native.json";j=read(p)["protocols"];rows=[]
    for v,n in (("v1","PDMS"),("v2","单阶段 ePDMS"),("navhard","NavHard")):
        d=j[v];a,b=d["recording_ci95"];rows.append([n,*[f'{y:.3f}' for y in d["means"]],f'{d["student_minus_teacher"]:+.3f} [{a:.3f}, {b:.3f}]'])
    out+=['<h3>增加到全部 72,075 个源场景后，对齐哪条动作还有多大影响</h3><p>原生回报的一半在学生动作或教师动作上求得。两臂共用教师软分、生成器、评分层优化种子和相同均值读出。三项区间均包含零。'+link('逐场复算与原始提交签名',p)+'</p>',table(['协议','学生动作原生分','教师动作原生分','学生减教师与95%区间'],rows)]
    if read('delivery/reading-draft-v2/version.json').get('headline_prediction_sha256'):
        out.append(local_readout(link))
    out.append(recovery_readout(link))
    w="runtime/edge-waymo/dlc/accepted.json"
    if (ROOT/w).is_file():
        d=read(w);s=d["results"]["paired"];rows=[]
        for k,n in (("native-soft-mix","论文主头"),("original","原64候选"),("teacher-native-soft-mix","同容量教师动作回报"),("six-components","全源六分项"),("expert","原生G2，共同四秒起算"),("expert-native-5s","原生G2，自身五秒输出")):
            x=s["arms"][k];short=x.get("common_4s",{});rows.append([n,f'{x["rfs_overall"]:.3f}',f'{short["ade_4s_m"]:.3f}' if "ade_4s_m" in short else '—'])
        out+=['<h3>Waymo E2E 验证集上的人类评分</h3>'+
              '<p>共 479 个有评分的帧，覆盖 478 个有效序列。每个四秒动作头都用末端速度延长一秒，再由官方五秒 RFS 程序评价。四秒位移误差用最高人评分的参考轨迹计算。验证集没有 Spotlight 标注。</p>',
              table(['G2策略','RFS Overall，满分10','共同四秒 ADE，米'],rows),'<p>主头相对原候选头 −0.019 [−0.125, 0.085]，相对同容量教师动作头 −0.042 [−0.117,0.028]，相对同样延长到五秒的原生专家 −1.700 [−1.981,−1.409]。'+
              link('479帧及共同完整历史子集',w)+' · '+link('相机、坐标、评分、补齐和样本说明','research/edge-waymo-run.md')+'</p>']
    lock="runtime/edge-evening/frozen-policy.json"
    if (ROOT/lock).is_file():
        d=read(lock);keys=[d["nominees"][k] for k in ("fixed","absolute","paired")]+[d["transfer_nomination"]]
        rows=[[k,f'{d["design_scores"][k]["v1"]:.3f}',f'{d["design_scores"][k]["v2"]:.3f}'] for k in keys]
        out+=['<h3>强单轨与多轨同时可用时，何时换轨</h3><p>六组已有生成器在同一 G2 观察上产生不同的整轨；新的学习器还可直接执行三次 DrivoR 单轨训练的平均。12,288个源场景提供每个场景17条候选的真实回报。在按录制均衡的3,072场开发面板选模，表中 v2 尚无跨帧舒适项。固定六分项读出取得最高的双目标较差裕量。</p>',
              table(['开发集冻结模型','开发 PDMS','开发单场 ePDMS'],rows),'<p>'+
              link('源域注册与公平对照','research/edge-current-advantage.md')+' · '+link('冻结回执',lock)+'</p>']
    path="runtime/edge-evening/official/TEST/complete.json"
    if (ROOT/path).is_file():
        d=read(path)["protocols"];nh="runtime/edge-evening/official/NAVHARD/complete.json";h=read(nh)["protocols"]["navhard"]["means"] if (ROOT/nh).is_file() else {}
        keys=list(dict.fromkeys(["winner","main","drivor-mean",*keys]));rows=[[k,f'{d["v1"]["means"][k]["score"]:.3f}',f'{d["v2"]["means"][k]["score"]:.3f}',f'{h[k]["value"]:.3f}' if k in h else '等待原生回执'] for k in keys]
        out+=['<h4>同一冻结策略正式复验</h4>',table(['策略','NAVTEST PDMS','NAVTEST 完整 ePDMS','NavHard'],rows),'<p>'+link('完整两版逐场配对',path)+'</p>']
    out.append(check_tables(link))
    duty_receipt = sorted((ROOT/"records/edge-cluster").glob("duty-*/summary.json"))[-1]
    duty = read(str(duty_receipt.relative_to(ROOT)))
    duty_rows = []
    for node, measured in duty["nodes"].items():
        total, recent = measured["scientific_full_minutes"], measured["same_last_15min"]
        duty_rows.append([node, str(total["minutes_with_cloud_value"]), f'{total["average_percent"]:.1f}%',
                          f'{recent["average_percent"]:.1f}%'])
    out += ['<details><summary>两台指定节点的实际占用和闭环耗时</summary>'
            f'<p>云端取样时间为 {duty["utc"][:16].replace("T", " ")} UTC。累计口径汇总该节点已绑定的本项目真实 16 卡实验完整分钟，覆盖先前窗口；短窗取两台节点相同的 15 个自然分钟。</p>',
            table(["DLC JobId", "累计有读数的分钟", "累计平均 duty", "同 15 分钟平均 duty"], duty_rows),
            '<p>NavSafe 一个正式 66 场分片用时 83 分 18 秒。全 16 张设备都有场景时平均 duty 为 38.42%，'
            '最后一场派出后还有 33 分 14 秒，平均仅 2.79 张卡仍有回合。短门逐步计时显示，五个相机的原生渲染耗时最长。</p>'
            + link("云端两节点完整读数", str(duty_receipt.relative_to(ROOT)))+' · '
            + link("分片时序与物理占用", "runtime/edge-external/navsafe/duty-audit/production-duty-decomposition.json")
            + '</details>']
    out+=['<p>'+link('本轮研究计划','research/edge-evening-plan.md')+' · '+link('行为接近性与双协议可行集的直接动作头','research/edge-feasible-imitation.md')+' · '+link('NavSafe 与 AlpaSim 冻结条件','research/edge-external-protocol.md')+'</p></section>']
    return ''.join(out)
