"""Make the campaign chapter for the project's existing batch-two report."""
from html import escape
from pathlib import Path
from statistics import mean,median
from collections import Counter
from datetime import datetime,timezone,timedelta
import os
from state import DATA,STAGE,WORK3,read,atomic
from publish import REPORT,link,table

def publish():
    pairs=read(DATA/'accepted-pairs.json'); prior=read(WORK3/'accepted-pairs.json')
    status=read(DATA/'status.json');new=[t for t,p in pairs.items() if p['chosen']['format']=='v4']
    timestamp=datetime.fromtimestamp((DATA/'status.json').stat().st_mtime,timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    if status['verified']!=len(pairs):raise RuntimeError('Ledger checkpoint is being written; retry')
    same=sum(p['matched_for_intervention'] for p in pairs.values())
    strict=sum(p['matched_for_intervention'] and p['three_seeds_70'] for p in pairs.values())
    selected=list(pairs.values())
    shapes=[p['chosen']['style'] for p in selected]
    alignment=Counter(p['execution_alignment'] for p in selected)
    equal_sentences=sum(v['sentence_delta']==0 for v in shapes)
    close_length=sum(abs(v['token_delta'])<=2 for v in shapes)
    long_changes=sum(v['sentence_delta']>=2 for v in shapes)
    old_mean=mean(mean(m['score'] for m in p['baseline_scores'].values()) for p in selected)*100
    new_mean=mean(p['chosen']['mean'] for p in selected)*100
    zero_or_positive=Counter(all(v['score']==0 for v in p['baseline_scores'].values()) for p in selected)
    rows=[]
    for t in sorted(new):
        p=pairs[t];opt=p['chosen'];s=opt['style']
        rows.append((link(DATA/'audit'/t/(Path(opt['path']).name+'.json'),t),p['label'],f'{mean(m["score"] for m in p["baseline_scores"].values())*100:.1f}',
                     ' / '.join(f'{opt["scores"][str(seed)]["score"]*100:.1f}' for seed in (20261121,20261122,20261123)),
                     link(Path(opt['path'])/'decision.json','动作回执'),
                     '完整可见' if p['execution_alignment']=='aligned' else '部分可见',
                     escape(s['original']),escape(s['corrected']),f'{s["token_delta"]:+d}'))
    goal=read(DATA/'policy.json')['target_unique_scenes']
    if status['verified']>=goal:state='已达到目标'
    else:state='正在开展复验'
    guides=[read(path) for path in (DATA/'reference-tests').glob('*.json')]
    dist=[r['closest_tested_passing']['mean_xy_displacement_m'] for r in guides if r.get('status')=='validated']
    method_detail=''
    diag=DATA/'response-envelope-index.json'
    if diag.exists():
        h=read(diag)
        method_detail+=f"<p>为判断瓶颈，曾对当时尚未入库的 {len(h['rows'])} 个场景核对所有已有完整三种子稿件。即使让每粒各自选回执中安全且分数最高的文本，也仅有 {h['could_pass_only_with_relaxed_same_text_constraint']} 个场景可能跨过分数线。这是当时文本库的诊断结果。正式入库仍要求三粒使用同一篇校正文。{link(diag,'逐场景历史分数范围')}</p>"
    siblings=DATA/'sibling-reference-index.json'
    if siblings.exists():
        h=read(siblings)['counts']
        method_detail+=f"<p>将同一日志邻近帧的已验收驾驶轨迹按实际时刻和位姿对齐，再在目标帧用官方评测器检验。{h['checked_scenes']} 个目标中有 {h['scenes_with_passing_reference']} 个获得可行的参考，其中 {h['passing_only_after_corrected_donor']} 个仅在使用邻帧校正轨迹时得到相应通过结果。作者据此识别可行的过桩、入弯或制动阶段。每份文本仍需在目标帧独立生成正式轨迹。{link(siblings,'相邻帧参考试验')}</p>"
    case_study=''
    token='be5f6f380cea5595'
    if token in pairs and pairs[token]['chosen']['format']=='v4':
        pair=pairs[token];proof=DATA/'window-reopen-audit'/f'{token}-conditional-merge-0004.json'
        if proof.exists() and Path(pair['chosen']['path']).name=='0004':
            case_study=f"<p><strong>一个已验收的变道案例。</strong>三份要求保持当前车道的校正文都拿到高分，但三粒实际都越过虚线进入右侧同向车道。改文保留慢跟前车，明确只有右侧车辆拉开、右后有空间时才并入。真实轨迹在后轴跨线时与右前车相距约 5.9 米，与右后车约 13.9 米。右后车辆在输入时不处于相机视场，校正文保留条件表达。{link(proof,'车辆轨迹、净距与视野复核')}</p>"
    figure=DATA/'execution-window.svg'
    if figure.exists():
        loc=escape(os.path.relpath(figure,REPORT.parent),quote=True)
        case_study+=f'<figure><img src="{loc}" alt="已验收制动稿与数值达标但持续加速稿的四秒实际车速。" style="max-width:100%;height:auto"><figcaption>左图为跟随近乎静止的 SUV 时持续制动的配对，右图为要求在停牌前停车、实际仍加速的数值达标反例。曲线为三个种子的均值，阴影给出各时刻的种子范围。{link(DATA/"audit/b6b0d74d78435064/0021.json","制动稿证据")} · {link(DATA/"audit/a59b61a0ebe55cfa/0005.json","反例证据")}</figcaption></figure>'
    motion=DATA/'paired-motion-summary.json'
    if motion.exists():
        measurement=read(motion)
        if measurement['n']==len(pairs) and set(measurement['entries'])==set(pairs):
            col='executed_max_xy_m_0_to_4s';v=measurement['median_scene_maximum'][col];small=measurement['number_of_scenes_with_all_seeds_at_most_10cm'][col]
            method_detail+=f"<p>统一裁到前四秒，分别比较规划原生点、八个提交点和实际执行轨迹。每个场景取三个种子中最大的执行位置差，再按场景取中位数，结果为 {v:.3f} 米。有 {small} 个有效场景三粒的最大执行位置差都不超过 10 厘米。{link(motion,'同一时域的逐案运动差异')}</p>"
    verification=DATA/'validation.json'
    closed=''
    if verification.is_file():
        v=read(verification)
        if v['stage']=='complete' and v['verified']==len(pairs):
            exclusions=v['withheld_new_numeric_versions']
            closed=f"""<h3>最终复核</h3>
<p>三份官方 TRAIN 基线各包含 {v['source_primary_records_per_seed']:,} 个场景，三种子均分低于 70 的 722 个场景全部完成分类：A1 判断有误 128 个、A2 意图或约束不足 329 个、B 动作执行问题 27 个、C 导航或评测环境问题 208 个、D 疑难 30 个。入选的 {len(pairs)} 个场景来自 {v['unique_driving_logs']} 段驾驶日志。三粒分别达到 70 的有 {v['three_seeds_70']} 对。</p>
<p>独立核对了本阶段 {v['formal_request_decisions_verified']:,} 份正式三种子回执，其中 {v['positive_numerical_versions']} 份达到数值门槛。{sum(exclusions.values())} 份因动作或事实证据未获支持而单列，其余支持稿按场景去重。达到停止点后，有 {v['deferred_before_inference']} 份尚未开始推理的请求保留待办。{link(verification,'最终复核明细')} · {link(DATA/'closeout.json','计算队列收尾记录')} · {link(DATA/'methods.tsv','各方法的正式投入与独立场景收益')}</p>"""
    check=DATA/'rescore-spot.json'
    if check.exists():
        rerun=read(check)['scenes']
        diffs=[w for row in rerun.values() for w in row['seeds'].values()]
        delta=max(r['max_metric_difference'] for r in diffs)
        pose=max(r['max_simulated_pose_component_difference'] for r in diffs)
        closed+=f"<p>抽取 {len(rerun)} 个场景的 {len(diffs)} 条已提交轨迹，再次运行官方 v1 控制器和评分器。与归档相比，各分项的最大绝对差为 {delta:g}，实际位姿分量的最大绝对差为 {pose:g}。{link(check,'独立重评分逐粒记录')}</p>"
    cohort=DATA/'primary-cohort.json' 
    if cohort.exists():
        summary=read(cohort);primary=summary['primary'];extra=summary['additional']
        closed+=f"""<h3>达到停止点时的 {primary['n']} 对</h3>
<p>当时已核实的场景单独冻结。最终按同一场景的合格版本选择最接近原文的一稿。在这 {primary['n']} 对中，A1 有 {primary['labels'].get('A1',0)} 对，A2 有 {primary['labels'].get('A2',0)} 对，来自 {primary['logs']} 段日志。{primary['execution']['aligned']} 对在四秒内完成核心动作，{primary['execution']['partial_aligned']} 对持续执行且未越过约束位置。三种子平均 PDMS 从 {primary['mean_before']:.2f} 升至 {primary['mean_after']:.2f}。{primary['all_three']} 对的三个种子都达到 70。</p>
<p>{primary['same_sentences']} 对保持原句数，文本长度差的中位数为 {primary['median_absolute_token_delta']:g} 个模型 token，{primary['within_two_tokens']} 对相差至多两个 token。句数、token 数和动作锚点完全一致的有 {primary['exact']} 对，其中 {primary['exact_all_three']} 对三粒都过线。不同表达风格及物理余量可沿证据索引复核。例如 84808 的一粒在四秒窗末与地图登记右缘的最近距离约 1.8 毫米，地图及相机配准误差会影响对此余量的解读。{link(DATA/'diagnostics-7/two-seed/84808faecf235a1f-mapped-boundaries.json','地图边缘与车辆轨迹')}</p>
<p>停收之前已提交的稿件中，另有 {extra['n']} 个不同场景在后续复核中通过。{link(DATA/'primary-pairs.tsv','目标组逐对清单')} · {link(DATA/'primary-matched-pairs.tsv','句数、token 数和动作锚点匹配子集')} · {link(DATA/'additional-pairs.tsv','收尾新增场景清单')} · {link(cohort,'分组统计与场景标识')}</p>"""
    goal_line=f'用户将本轮停止目标由 200 对调整为 {goal} 对。'
    if (DATA/'primary-cohort.json').exists():
        gg=read(DATA/'primary-cohort.json')
        goal_line+=f"停止点的 {gg['primary']['n']} 对和在途复核额外通过的 {gg['additional']['n']} 对分别列出。"
    if len(pairs)<goal:goal_line+=f'距目标尚差 {goal-len(pairs)} 对。'
    section=f"""<section id="phase4"><h2>第四阶段 · {goal} 个独立 A 类场景验收</h2>
<p class="lead">{state}。截至北京时间 {timestamp}，在冻结的 457 个 A 类场景中，已有 <strong>{len(pairs)} 个</strong>具备通过三种子动作验收并经独立核图的校正文，占 {100*len(pairs)/457:.1f}%。上一阶段按当时口径通过 91 个，按核心动作和约束位置复核后计入 {status.get('old_core_eligible',91)} 个，对应的原验收回执均已归档。本阶段经确认新增 {len(new)} 个。{goal_line}</p>
<p>当前已评分 {status['scored']} 份新稿。所有入库文本按种子使用原始图像、车辆历史、导航和相同动作噪声，均分至少 70 且提高，至少两个种子达到 70，各粒责任碰撞和可行驶区域分项均不下降。同时核对风险前的实际动作；三种子分数达标但明确反向执行或核心动作缺乏实证的版本单列。重复版本按独立场景合并。当前 {same} 对有相同句数、token 数和动作锚点，其中 {strict} 对的三个种子全部达到 70。</p>
<p>对原本未通过的场景，先校对风险触发对象和可见驾驶条件，再分离沿路径的进度变化、横向位置与航向变化。{len(dist)} 个场景已有经过官方评分的可行参考分量实验。它们用于判断修正方向，随后仍由固定模型根据自然语言独立生成正式提交的动作。逐案作者同时提供经过视觉核对的事实和几种可独立成立的行为，测试这些行为的时机、优先顺序和表达。超过九稿后保留引导重试的证据。</p>
<h3>动作与文本的配对质量</h3>
{closed}
{case_study}
<p>计数单位是唯一场景 token，每个场景保留一份优先稿。累计配对中，原三种子均为零分的有 {zero_or_positive[True]} 个，其余 {zero_or_positive[False]} 个原均分在 0 到 70 之间。选中场景三种子 PDMS 的平均值由 {old_mean:.2f} 提高到 {new_mean:.2f}，这两项仅描述已获救子集。</p>
<p>回放内已观察到核心动作完整实现的有 {alignment['aligned']} 对，其余 {alignment['partial_aligned']} 对有明确同向执行，四秒窗口内的实现程度逐案标注。原文与校正文句数相同的有 {equal_sentences} 对，长度相差至多两个模型 token 的有 {close_length} 对，增加两句及以上的有 {long_changes} 对。逐案索引保存原文与校正文最后自然语言 token、结束符与结束换行的位置，可据此构建等长、等锚点或三种子均过线的子集。</p>
<details class="newpairs"><summary>展开本阶段新增的 {len(new)} 对原文、校正文、动作实现程度与逐种子评分</summary>{table(('场景与复核','分类','原均分','校正 21 / 22 / 23','验收','动作','原文','校正文','token 数变化'),rows)}</details>
<details><summary>查阅校正难点与可行参考的验证</summary>{method_detail}</details>
<p>{link(DATA/'status.json','实时验收计数')} · {link(DATA/'held-out.json','单列回执')} · {link(DATA/'accepted-pairs.json','累计有效配对和轨迹来源')} · {link(DATA/'replay-index.json','完整 token 与三个重放位置')} · {link(DATA/'text-pairs.tsv','可筛选的原文、校正文及逐种子评分表')} · {link(DATA/'text-edits.json','逐对文字编辑范围')} · {link(STAGE/'PLAN.md','试验约定')}</p></section>"""
    with atomic(DATA/'section.html') as tmp:tmp.write_text(section)
    print(len(pairs),len(new),same,strict)
if __name__=='__main__':
    import sys
    publish()
    if '--update-existing' in sys.argv:
        from publish import REPORT
        text=REPORT.read_text(encoding='utf-8')
        opening='<section id="phase4">'
        assert text.count(opening)==1
        start=text.index(opening);end=text.index('</section>',start)+len('</section>')
        chapter=(DATA/'section.html').read_text(encoding='utf-8')
        assert chapter.count(opening)==1 and chapter.count('</section>')==1
        with atomic(REPORT) as tmp:tmp.write_text(text[:start]+chapter+text[end:],encoding='utf-8')
