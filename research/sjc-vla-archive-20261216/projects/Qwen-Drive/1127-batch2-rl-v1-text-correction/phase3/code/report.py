"""Prepare the phase-three chapter after certified complete cohort coverage."""
from base import *
from collections import Counter
from statistics import mean,median
from html import escape
from os.path import relpath
from publish import link,table,REPORT
from summary import summarize

def supplemental_section(pairs):
    folder=WORK3/'followup'
    if not (folder/'summary.json').exists():return ''
    supplement=read(folder/'summary.json')
    original=read(folder/'before/results.json')
    passed=[r for r in supplement['rows'] if r['chosen']]
    assert len(pairs)==original['accepted']+len(passed)
    cohorts=supplement['samples']
    counts=table(('补测组','入组选例','实测场景','新文本','新增通过场景'),[
        (name,v['scenes'],v['attempted_scenes'],v['new_texts'],v['passed_scenes'])
        for name,v in [('临界及较少探索等定向样本',cohorts['first']),('独立的风险对象定位样本',cohorts['object'])]])
    new_pairs=[]
    for r in passed:
        t=r['token'];opt=pairs[t]['chosen'];before=case(t)['scores']
        source=Path(opt['path']);assert str(source)==r['chosen']
        new_pairs.append((link(folder/'final'/f'{t}.json',t),
                          f'{100*mean(s["score"] for s in before.values()):.2f}',
                          ' / '.join(f'{100*opt["scores"][str(s)]["score"]:.1f}' for s in SEEDS),
                          escape(opt['style']['corrected']),f'{opt["style"]["token_delta"]:+}'))
    table_pairs=table(('新入选场景','原均分','校正三种子分数，21 / 22 / 23','最终校正文','token 变化'),new_pairs)
    curves=read(folder/'response-magnitudes.json')['groups']['unresolved']
    return f"""<section id="followup"><h3>定向补测 · 继续改文能否挽救场景</h3>
<p>冻结此前 {original['accepted']}/{original['target_population']} 的配对和归因。先选 48 个尚未获救的正分 A 类场景，核对差的种子在风险发生前的轨迹；再从其他日志片段选 16 个可将 TTC 对象投影到当时相机的场景，核查此前改文针对的是否是同一个对象。两组场景互斥，均沿用三种子门槛及每场景最多九个版本的约束。追加 {supplement['trials']} 稿，逐稿评分三个原始种子，新增 <strong>{len(passed)} 个有效场景</strong>。选样倾向临界和可定位场景，这一收益率仅用于描述入选样本。</p>
{counts}
<p>在补测前的 {curves['scenes']} 个未获救场景，将模拟器执行的轨迹在八个共同时刻（0.5–4 秒）对齐。固定种子改文，测到的典型平面位置变化为 {100*curves['median_text_m']:.1f} 厘米；保留原文只换动作噪声，典型变化为 {100*curves['median_noise_m']:.1f} 厘米。两者均先逐场景取中位数，再跨场景取中位数；全文指标能解释跨种子复现为何困难，个别场景是否获救仍看风险位置与正式评分。</p>
<details class="supplement-text"><summary>展开新增通过场景的三个种子得分和实际入选文本</summary>{table_pairs}</details>
<p>{link(folder/'summary.json','补测全部回执索引')} · {link(folder/'response-magnitudes.json','同噪声改文与固定原文换噪声的位置差异')} · {link(folder/'before/results.json','补测前的冻结统计')}</p></section>"""

def make_report():
    from analysis_outcomes import analyze
    history=read(WORK3/'history.json')
    status=summarize(publish=True)
    acceptance=read(WORK3/'acceptance.json')
    pairs=read(WORK3/'accepted-pairs.json')
    rows=acceptance['rows']; labels=acceptance['labels']; total_a=labels.get('A1',0)+labels.get('A2',0)
    observed=analyze(rows)
    write(WORK3/'outcomes.json',observed)
    from final_audit import audit
    qa=audit(rows,pairs)
    references=acceptance['references']
    attempt_counts=[r['new_attempts'] for r in rows if r['label'] in ('A1','A2')]
    half_target=(total_a+1)//2
    matrix=Counter((x['label'],x['old'],x['accepted']) for x in rows)
    count=lambda label,old: sum(matrix[label,old,accepted] for accepted in (True,False))
    overview=table(('归因','旧零分组','新增低分组','全体','通过场景'),[
        (label,count(label,True),count(label,False),labels.get(label,0),
         sum(matrix[label,old,True] for old in (True,False)) if label in ('A1','A2') else '—')
        for label in ('A1','A2','B','C','D')])
    groups={}
    for name,old in [('三种子零分',True),('非零且均分低于 70',False),('全部',None)]:
        cohort=[r for r in rows if old is None or r['old']==old]
        target=[r for r in cohort if r['label'] in ('A1','A2')]
        n=sum(r['accepted'] for r in target)
        groups[name]=(len(cohort),len(target),n,f'{n/len(target):.2%}' if target else '—')
    rates=table(('人群','场景数','A 类','有效配对场景','A 类通过率'),[(k,*v) for k,v in groups.items()])
    selected=[p['chosen'] for p in pairs.values()]
    exact=sum(s['style']['token_delta']==0 for s in selected); anchor=sum(s['style']['same_anchor'] for s in selected)
    sent=sum(s['style']['sentence_delta']==0 for s in selected)
    near=sum(abs(s['style']['token_delta'])<=2 for s in selected)
    matched=sum(x['matched_for_intervention'] for x in pairs.values())
    unanimous=sum(x['three_seeds_70'] for x in pairs.values())
    strict_core=sum(x['three_seeds_70'] and x['matched_for_intervention'] for x in pairs.values())
    gap=max(0,half_target-len(selected))
    observations=[]; counters=Counter(); incomplete=0; best=Counter()
    for r in rows:
        t=r['token']
        if r['label'] not in ('A1','A2'):continue
        touched=list((WORK3/'jobs'/t).glob('*/decision.json'))
        for path in touched:
            d=read(path);counters['versions']+=1
            if path.parent.name in ('36','37'):
                counters['equal_length_trials']+=1
                counters['equal_length_passes']+=d['accepted']
            if d['accepted']:counters['accepted']+=1
            elif not d['safe']:counters['safety_lost']+=1
            elif d['mean']<.7:counters['below70']+=1
            else:counters['insufficient_seeds']+=1
        if not r['accepted']:
            best['mean_rise']+=r['best_safe_mean']>mean(v['score'] for v in case(t)['scores'].values())+1e-12
        best['new_high']+=r['accepted'] and not any(o['accepted'] for o in history.get(t,{}).get('options',[]))
    for r in sorted(rows,key=lambda v:(v['label'],v['token'])):
        t=r['token']; chosen=pairs[t]['chosen'] if t in pairs else None
        baseline=mean(m['score'] for m in case(t)['scores'].values())
        refs=link(Path(r['evidence']),"归因")
        if chosen:
            directory=Path(chosen['path']); name={'v1':'decision.json','v2':'score.json','v3':'decision.json'}[chosen['format']]
            refs+=' · '+link(directory/name,'验收')
        observations.append((t,r['label'],f'{baseline*100:.2f}',f'{chosen["mean"]*100:.2f}' if chosen else '—',r['new_attempts'],refs))
    breakdown=table(('场景 token','归因','原均分','校正均分','新增校正文数','复核入口'),observations)
    strata=[]
    for k,desc in [('nc_and_dac','责任碰撞和越界均有扣分'),('nc','责任碰撞扣分，未扣越界'),('dac','越界扣分，未扣责任碰撞'),('ttc','前两项全满，TTC 有扣分'),('other','前三项全满，其他分项扣分')]:
        values=observed['baseline_strata'].get(k,{}); n=values.get('scenes',0); ok=values.get('accepted',0)
        strata.append((desc,n,ok,f'{ok/n:.1%}' if n else '—'))
    stratified=table(('原始三种子的扣分情况','A 类场景','验收通过','通过率'),strata)
    passage=[]
    for t in ('5a7ffa68b4fe5ef3','41880b9b2b1c5a61','9e21961dbabf5322'):
        if t not in pairs:continue
        q=pairs[t]['chosen'];s=q['style']
        passage.append((link(Path(pairs[t]['review']),t),escape(s['original']),escape(s['corrected']),f'{s["token_delta"]:+}',f'{q["mean"]*100:.1f}'))
    examples=table(('场景与证据','原文','最终入选校正文','token 变化','三种子均分'),passage)
    t='5a7ffa68b4fe5ef3'
    e=read(WORK3/'evidence'/t/'ready.json')
    picture=Path(e['image_dir'])/'camera-3.jpg'
    sample=pairs[t]['chosen']
    before=e['trajectories'][str(MAIN_SEED)]
    after=read(Path(sample['path'])/'scoring.json')[str(MAIN_SEED)]
    caption=(f'前方白车距离很近。把“减速跟随”改为“减速至停车”后，主种子 4 秒末的前进量由 '
             f'{before["simulated_poses"][-1][0]:.2f} m 变为 {after["simulated_poses"][-1][0]:.2f} m，'
             f'原 {before["simulated_events"]["at_fault_collision_s"]:.1f} 秒的责任碰撞解除。')
    case_figure=(f'<figure><img loading="lazy" style="width:100%;height:auto" alt="白色前车场景决策时刻的左、前、右相机" src="{escape(relpath(picture,REPORT.parent),quote=True)}">'
                 f'<figcaption>{escape(caption)}</figcaption></figure>')
    if selected:
        length_text=(f'{sent}/{len(selected)} 对的句数相同，{exact} 对的 assistant 内容 token 数完全一致，'
                     f'{near} 对的差距在 2 个 token 以内。{anchor} 对具有相同的原生 MRoPE anchor。'
                     f'绝对 token 数变化的中位数为 {median(abs(s["style"]["token_delta"]) for s in selected):g}。')
    else:length_text='没有通过稿可用于文本风格比较。'
    extra_matched=sum(Path(s['path']).name in ('36','37') and s['style']['token_delta']==0 for s in selected)
    metric={'population':len(rows),'target_population':total_a,'accepted':len(selected),'groups':groups,
            'funnel':counters,'unrescued_but_rise':best['mean_rise'],'new_to_strict_history':best['new_high'],
            'same_sentence_count':sent,'exact_length':exact,'near_length':near,'same_anchor':anchor,
            'matched_for_intervention':matched,'three_seeds_70':unanimous,'matched_three_seeds_70':strict_core,'new_exact_pairs_in_length_round':extra_matched,
            'half_target':half_target,'gap_to_half':gap,'observed_limits':observed['reasons'],'references':references,
            'all_new_texts':acceptance['counts']['new_scored'],'new_texts_per_a_median':median(attempt_counts),
            'median_abs_token_delta':median(abs(s['style']['token_delta']) for s in selected),
            'min_delta':min(s['style']['token_delta'] for s in selected),'max_delta':max(s['style']['token_delta'] for s in selected)}
    write(WORK3/'results.json',metric)
    supplement=supplemental_section(pairs)
    return f"""<section id="phase3"><h2>第三阶段 · 完整 TRAIN 低分群体</h2>
<p class="lead">RL 在 v1.1 TRAIN 的 85,813 个场景中有 {len(rows)} 个三种子平均 PDMS 严格低于 70。逐场景复核后，{total_a} 个属于 A 类，其中 <strong>{len(selected)} 个</strong>取得校正文，通过率 <strong>{len(selected)/total_a:.2%}</strong>。达到一半需要 {half_target} 个，还差 {gap} 个。</p>
{rates}{supplement}<h3>失败归因与验收规则</h3>{overview}
<p>使用模型当时可见的三路四时刻图像、历史、导航及完整推理，并核对三个种子的提交与实际模拟。A1 为有依据的文字错误，A2 为意图或约束不足，B 为正确意图与提交动作不符，C 为能定位的导航或评测问题，D 为证据不足。对 TTC 场景需考虑原生插值参考的未来速度字段，以位移恢复速度的诊断可辅助判断。</p>
<p>每个文本都按三种子分别核对。接受条件为均分达到 70 且超过该场景原均分，至少两个种子各达到 70，每个种子的责任碰撞规避和可行驶区域均不下降。旧版已验收文本也以这个判据重新评价。未通过样本和训练参考均保留。</p>
<p>新增 490 个中，75 个场景的主种子原本已达到 70，含 24 个满分。每份新稿共用一次模型文本前向，并直接使用各自原动作噪声生成三个单候选。全部 {len(rows)*3} 条原始提交轨迹逐分项重评分与基线一致；另选 3 个场景、共 9 个场景种子组合验证原始 token 强制重放。</p>
<h3>动作参考、候选与长度</h3>
<p>实车记录、规划器参考及少量局部调整均走同一八点提交和 v1 控制器。按优先顺序，{references.get('logged',0)} 个场景使用实车参考，{references.get('pdm',0)} 个使用规划器，{references.get('local_search',0)} 个使用通过评分的局部调整，{references.get('unavailable',0)} 个未找到符合门槛的参考。参考仅辅助确定训练时的动作目标。正式配对均由冻结的 RL 动作头生成。</p>
<p>各场景先检查可见对象、导航和自车历史，在支持的范围内尝试切换动作、提前执行、明确车道或停止位置。后续版本根据已发生的动作变化、原事件前的位置及扣分项调整。对已过关的长稿再试近原长度的自然表达，同样重跑三个动作噪声。新规则下，前两阶段已有 {len(selected)-best['new_high']} 个场景可直接达标，本阶段新增 {best['new_high']} 个独立场景。</p>
<p>最终 A 类共评 {counters['versions']} 份新校正文，每个场景新稿数的中位数为 {median(attempt_counts):g}。按分数，{counters['accepted']} 份达到门槛，{counters['safety_lost']} 份有安全项下降，{counters['below70']} 份安全项持平或改善但均分低于 70，{counters['insufficient_seeds']} 份达标种子数不足。归因或文字事实复核会再排除数值达标稿。按独立场景计，{best['mean_rise']} 个最终未通过场景出现过安全项不下降且均分上升的候选。</p>
{stratified}
<p>对于本轮验收仍未获救的 A 场景，即使允许每个种子在该场景各已测文本中分别选安全项不降的最高分，仍有 {observed['reasons']['per_seed_ceiling_insufficient']} 个场景达不到阈值。另有 {observed['reasons']['per_seed_ceiling_possible_no_single_text']} 个在这种逐种子独立挑选下理论上够分，实际却没有一份合格同文配对。该诊断只覆盖已测候选。</p>
<p>在未通过的场景中，{observed['reasons']['some_seed_never_nonzero']} 个至少有一个种子的安全候选最高分始终为零。即使另外两个种子都达到 100，三个种子的均分也只能到 66.67。这些上限描述目前实际测试过的文本。当前搜索没有证明其他文字在数学上无法修复这些场景。</p>
<h3>用于表征差分的配对质量</h3>
<p>{length_text} 其中 {matched} 对同时满足句数、token 数和 anchor 三项一致，{unanimous} 对在三个种子上均达到 70，两条件交集为 {strict_core} 对。保存了原文和校正整轮的 token、末内容 token（可能为标点）、结束符和换行的原生位置，各种子的输入与动作噪声摘要及轨迹入口。自然等长控制了位置偏移，仍需后续实验检验语义差分的因果作用。</p>
<p>最后针对既有通过稿实测 {counters['equal_length_trials']} 个与原文精确等长的单句改写，新增 {extra_matched} 对长度及动作 anchor 均完全一致的入选配对。全体入选稿相对原文的 token 数变化范围为 {metric['min_delta']:+} 至 {metric['max_delta']:+}。少数稿仍有明显的上下文删减或句子扩展，以下示例展示其具体变化。</p>
{case_figure}<div class="phase3-examples">{examples}</div>
<h3>独立复核</h3>
<p>8 位 GPT-6.2-Sol 初审，另 1 位 Sol 独立深审 {qa['spot_count']} 个样本。GPT-6.2-Astra 专项核对 {qa['specialist_count']} 个场景，覆盖全部 {qa['primary_d']} 个分组收口时的 D 类及另行提出的争议；终审仍有 {qa['final_d']} 个 D。模型和推理强度配置均按用户指定。对 {len(selected)} 份最终选中文本逐一核对原文、视觉依据和风格。正式归因和回执可由下表逐条查阅。</p>
<p>345 个新增 TTC 场景另做提交速度复核。原直接插值会把未来速度填为零。按提交位移估速后，212 个场景至少一个种子出现直接参考评分漏掉的 TTC 风险。对 6 个确认缓存占用错误的场景，风险对象在相邻时刻实拍图像中对应可见的空路面。另有一例的未来日志缺两帧，同一辆车在评分缓存中的位置提前约 11.8 m。疑难案例会标记证据缺口，未来实拍只用于评测复核。{link(WORK3/'audit/specialist-index.json','疑难逐案结论')} · {link(WORK3/'audit/specialist-support/time-aligned-actors.json','缓存物体与实拍时间对齐')}</p>
<details><summary>展开 {len(rows)} 条场景记录</summary><div class="scroll">{breakdown}</div></details>
<p>{link(WORK3/'results.json','统计摘要')} · {link(WORK3/'replay-index.json','配对全文、token 与重放位置')} · {link(WORK3/'accepted-pairs.json','正式文本配对与动作')} · {link(WORK3/'outcomes.json','失败上界诊断')} · {link(WORK3/'acceptance.json','全量验收')} · {link(WORK3/'audit/final.json','独立复核索引')} · {link(WORK3/'audit/style-index.json','逐对风格复核')} · {link(WORK3/'validation.json','一致性验证')} · {link(ROOT/'REVIEW.md','复核与验收方法')} · {link(ROOT/'TTC.md','TTC 诊断方法')}</p></section>"""
if __name__=='__main__':
    with atomic(WORK3/'section.html') as tmp:tmp.write_text(make_report())
