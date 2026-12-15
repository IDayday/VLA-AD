"""Typeset only formal native and timing releases used in the focused empirical paper."""
from pathlib import Path
from residual_panel import ROOT,read,sha
from pack_labels import atomic_json
import dec04_paper_results as replication

PAPER=ROOT/'paper/replanning'
PROOF={}


def source(rel):
    path=ROOT/rel
    if not path.exists():return None
    record=read(path)
    if record.get('status')!='PASS':raise ValueError(f'Incomplete paper source {path}')
    PROOF[rel]=sha(path)
    return record


def render(name,parts):
    dest=PAPER/name;body='\n\n'.join(parts)+'\n' if parts else ''
    if not dest.exists() or dest.read_text()!=body:
        tmp=dest.with_suffix('.pending');tmp.write_text(body);tmp.replace(dest)


def score(x):return f'{100*x:.3f}'


def effect(x):
    lo,hi=x['ci95']
    return f"{100*x['difference']:.2f} [{100*lo:.2f}, {100*hi:.2f}]"


def official():
    panels=[('TUNE-confirmation','Confirmation'),('TEST','NAVTEST'),('NAVHARD','NavHard two-stage')]
    values=[];notes=[]
    for split,label in panels:
        record=source('evidence/agentinput-inertia-v1/opened-'+split+'.json')
        if not record:record=source('results/independent-request-identity-v1/'+split+'.json')
        if not record:continue
        data=record['native'];s=data['v2.2']['score']
        values.append([label,f"{record['observations']:,}",score(s['IL']),score(s['arm']),effect(s)])
        if 'prediction_identity' in record:
            notes.append("This panel's submitted trajectories were verified pose by pose against the independently released native score of the same control in a larger study.")
        if split=='TEST':
            pd=data['v1.1']['score']
            notes.append(f"On NAVTEST, PDMS moved from {score(pd['IL'])} to {score(pd['arm'])}.")
        if split=='NAVHARD':
            notes.append("NavHard reports the two-stage weighted product over 225 official groups.")
    if not values:return []
    tbl=[r'\begin{table*}[t]\centering\small',r'\caption{Independent requests passed directly to the official \texttt{AgentInput} implementation. The strict previous-image reference uses the same fixed strength as the raw prototype. Scores and paired differences are in points. Intervals resample recordings for single-stage scores and official groups for the two-stage NavHard score.}\label{tab:strict}',
         r'\begin{tabular}{lrrrr}\toprule Panel & Requests & Memory-free ePDMS & Strict ePDMS & Paired difference [95\% CI]\\\midrule']
    tbl+=[' & '.join(row)+r'\\' for row in values]
    tbl+=[r'\bottomrule\end{tabular}\end{table*}']
    return ['\n'.join(tbl),r'\paragraph{Native scores from standard requests.} Table~\ref{tab:strict} uses genuine independently constructed requests. '+' '.join(notes)]


def extras():
    txt=[]
    latency=source('evidence/lazy-latency-128/PASS.json')
    if latency:
        d=latency['timing']
        def num(key,field='median_ms'):return round(d[key][field])
        txt.append(r'\paragraph{Preserving the decision at a lower physical evaluation cost.} '+
            f"In a second, interleaved timing experiment on the same 128 requests, dense and score-ordered evaluation gave identical commands and retained the same winning track to within $10^{{-10}}$. "
            f"For a carried previous track, median time fell from {num('dense-online')} to {num('lazy-online')} ms and the 95th percentile from {num('dense-online','p95_ms')} to {num('lazy-online','p95_ms')} ms. "
            f"The score-ordered version completed {100*d['lazy-online']['within_500ms']:.1f}\\% of requests within 500 ms and simulated {d['lazy-online']['mean_current_tracks']:.2f} current candidates on average. "
            f"For an independently reconstructed previous command, the corresponding medians were {num('dense-request')} and {num('lazy-request')} ms. "
            f"The latter executed {d['lazy-request']['mean_image_passes']:.2f} visual passes per request. "
            "This timing uses a cached plausible previous track in the online arm. The driving scores come from the separate run carrying the command actually issued on each branch.")
    raw=source('results/history-outcome-attribution-v1/raw-TEST.json')
    if raw:
        def parts(n):
            d=raw['results'][n]['effects']
            return ', '.join(f"{100*d[k]['mean']:.2f}" for k in ('current_alone','previous_alone','interaction'))
        txt.append(r'\paragraph{Current and preceding decisions.} '+
            f"On NAVTEST we retained the simulator's original tracked states, recomputed comfort for both ways of pairing the previous and current policies, and reproduced every native score when both commands came from the same policy. "
            f"The changes in ePDMS attributable to substituting the current command alone, the previous command alone, and the additional effect of substituting both were {parts('history-previous-vla')} points for raw-window reconstruction and {parts('online-memory')} for the persistent policy, in that order. "
            "These terms add to the observed aggregate improvement and refer to the logged single-stage evaluation.")
    lines=[]
    for split,label in [('TUNE-confirmation','independent confirmation'),('TEST','NAVTEST')]:
        matched=source('results/matched-history-terms-v1/'+split+'.json')
        if not matched:continue
        d=matched['online_minus_request'];v=d['total'];i=d['interaction']
        lines.append(f"On {label} the persistent policy gains {100*v['mean']:.2f} points [{100*v['recording_ci95'][0]:.2f}, {100*v['recording_ci95'][1]:.2f}]. "
                     f"The current-only difference is {100*d['current_alone']['mean']:.2f}, the previous-only difference {100*d['previous_alone']['mean']:.2f}, and the extra joint difference {100*i['mean']:.2f} [{100*i['recording_ci95'][0]:.2f}, {100*i['recording_ci95'][1]:.2f}] points.")
    if lines:
        txt.append(r'\paragraph{Holding the penalty strength fixed.} The original operating points use different strengths. We therefore also compare the persistent and standard-request policies at the same $\beta=0.01$, with the same menus, current visual scores and native base. '
                    +' '.join(lines)+' The two procedures differ in how a change in one issued command combines with a change at the next tick. This analysis holds the logged observations fixed.')
    legal=source('results/legal-four-v1/TUNE-dev.json')
    if legal:
        a=legal['deployable_scores'];d=legal['choices'];rows=[]
        for k,label in [('reconstruct','Reconstructed histories'),('snapshot','Local snapshot')]:
            one=d[k+'-1']['name'];three=d[k+'-3']['name'];zero=f'four-{k}-d0-b0000'
            rows.append([label,score(a[zero]['epdms']),score(a[one]['epdms']),score(a[three]['epdms']),
                         effect(legal['paired_three_vs_one'][k]['v2.2']['score'])])
        tbl=[r'\begin{table*}[t]\centering\small',
             r"\caption{Driving performance of the four-frame replay policies on 1,577 standard development requests. The operating point for each depth is selected on this panel with matched PDMS and non-EC score guards. These intervals are descriptive after selection.}\label{tab:four}",
             r'\begin{tabular}{lrrrr}\toprule Previous menus and scores & No replay & One transition & Three transitions & Three minus one [95\% CI]\\\midrule']
        tbl+=[' & '.join(row)+r'\\' for row in rows];tbl+=[r'\bottomrule\end{tabular}\end{table*}']
        txt+=['\n'.join(tbl),r'Table~\ref{tab:four} compares driving scores at deployment while varying the depth. '+
              ("The development criterion for full-population expansion was met." if legal['eligible_formal'] else
               "Neither three-transition policy reached the prespecified 0.20-point development margin over its one-transition counterpart.")]
    student=source('results/hidden-plan-dev-v1.json')
    if student:
        d=student['results']['v2.2'];c=student['selected_control']['singles']
        txt.append(r'\paragraph{Single-encoding generalization.} '+
             f"Across the six independent development recordings, three trained student policies averaged {score(d['means']['self_row'])} ePDMS, compared with {score(d['means']['base'])} for the fixed base and {score(d['means'][c])} for the strongest control selected on the disjoint training-domain validation recordings. "
             f"The paired student-minus-control change was {effect(d['pairwise']['self_row__'+c]['score'])} points.")
    confirm_student=source('results/hidden-plan-confirmation-v1.json')
    if confirm_student:
        d=confirm_student;means=d['head_means'];ct=d['paired_contrasts_points']
        base=d['actual_policy_means_points']['student-base']['epdms']
        hp=means['self_row']['three_seed_mean_points']['epdms'];soft=means['soft_row']['three_seed_mean_points']['epdms']
        teacher=means['teacher_row']['three_seed_mean_points']['epdms']
        x=ct['soft_row']['three_seed_mean']['epdms'];b=ct['base']['three_seed_mean']['epdms']
        txt.append(r'\paragraph{Single-encoding students on independent confirmation.} The 26 confirmation recordings were unused for fitting the base or the students. Frozen students conditioned on their own preceding choice scored '
            +f'{hp:.3f} ePDMS averaged over three seeds, compared with {base:.3f} for the visual base, {soft:.3f} for soft-history supervision, and {teacher:.3f} for the hard teacher-reference control. '
            +f"The own-history change relative to the base is {b['mean']:+.2f} [{b['ci95'][0]:.2f}, {b['ci95'][1]:.2f}], and relative to the soft control it is {x['mean']:+.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}] points. Each student selects the current command in one vision pass.")
    w=source('evidence/world4scorer-public/opened-v2.2.json')
    if w:
        pairs=w['paired'];rows=[]
        base=pairs['online_minus_base']['score']['IL']
        vals=[base]+[pairs[n+'_minus_base']['score']['arm'] for n in ('window-1','window-2','window-3','online')]
        txt.append(r'\paragraph{A published planner with genuinely snapshot-local emissions.} We executed the original World4Scorer checkpoint \citep{world4scorer} with its own 64 learned trajectories, scoring weights, four camera views and unmodified history weight. It uses one visual snapshot per emission. The standard four-slot request can therefore reconstruct its earlier score menus without removing historical inputs that this model normally needs. '
        +f'Across 12,146 NAVTEST requests, its native ePDMS was {100*vals[0]:.3f} without history, {100*vals[1]:.3f}, {100*vals[2]:.3f}, and {100*vals[3]:.3f} after one, two, and three within-request transitions, and {100*vals[4]:.3f} with the actually issued preceding plan. '
        +f"The three-minus-one difference is {effect(pairs['window-3_minus_window-1']['score'])} points. This external comparator uses the author’s DINO-based model; it is independent of our driving VLM and action-head training.".replace('author’s',"author's").replace('; it is','. It is'))
    return txt




def three_references():
    rows=[];sentences=[];covered=[]
    for split,label in [('TUNE-confirmation','Confirmation'),('TEST','NAVTEST'),('NAVHARD','NavHard')]:
        d=source('results/three-references-v1/'+split+'/summary.json')
        if not d:continue
        s=d['results']['v2.2'];m=s['individual_scores'];paired=s['pairwise']
        rows.append([label]+[score(m[k]) for k in ('base','reconstructed-common','exact-base','actual-recurrent')])
        a=paired['exact-base__reconstructed-common']['score'];b=paired['actual-recurrent__exact-base']['score']
        if split=="NAVHARD":
            if d["native_edges"]!=2956 or d["root_count"]!=2956 or m["exact-base"]!=m["actual-recurrent"]:
                raise ValueError("NavHard comparison does not match its one-edge branch structure")
            sentences.append(f"On NavHard the first substitution changes the two-stage score by {effect(a)} points. Each of the 2,956 branches has only one edge. The recurrent policy therefore issues the base action at every predecessor and the second substitution leaves the outcome identical.")
        else:
            sentences.append(f"On {label}, supplying the exact preceding base decision changes the score by {effect(a)} points. Supplying the recurrent decision adds {effect(b)}.")
        cmp=d['references'];covered.append(f"{cmp['same_prior_id']:,} of {cmp['prior_comparable']:,} on {label}")
    if not rows:return []
    tab=[r'\begin{table*}[t]\centering\small',r'\caption{Three previous-plan references at $\beta=0.01$. The scheduler supplies its root flag to the reconstructed, exact-base and recurrent arms, which all take the base action there. The base arm ignores this flag. An ordinary independent request does not include the flag. The exact-base arm additionally receives the full preceding observation.}\label{tab:threerefs}',
         r'\begin{tabular}{lrrrr}\toprule Population & No history & Reconstructed base & Exact preceding base & Actual recurrent decision\\\midrule']
    tab+=[' & '.join(x)+r'\\' for x in rows];tab+=[r'\bottomrule\end{tabular}\end{table*}']
    prose=r'\paragraph{Missing observations and missing decisions.} A reconstruction can disagree with the full preceding base policy because one older pose is absent. Even knowing that base action cannot reveal the recurrent decision the planner actually issued. Table~\ref{tab:threerefs} holds the current scores, penalty, eligible edges and root policy fixed. '
    prose+=' '.join(sentences)+' The reconstructed and exact unpenalized preceding command IDs agree on '+', '.join(covered)+'. Each difference uses a paired source-recording interval.'
    test_diff=source('results/three-references-v1/TEST/paired-two-increments.json')
    if test_diff:
        x=test_diff['second_minus_first']
        prose+=f" On NAVTEST the gain from restoring the actual recurrent choice exceeds the gain from restoring the original preceding observation by {100*x['mean']:.3f} points [{100*x['recording_ci95'][0]:.3f}, {100*x['recording_ci95'][1]:.3f}] in joint recording-level resamples."
    fractions=[]
    for split,label in [('TUNE-confirmation','confirmation'),('TEST','NAVTEST')]:
        sd=source('results/three-references-v1/'+split+'/paired-two-increments.json')
        if sd and 'matched_recovery_fraction' in sd:
            f=sd['matched_recovery_fraction']
            fractions.append(f"{100*f['point']:.1f}\\% [{100*f['recording_ci95'][0]:.1f}, {100*f['recording_ci95'][1]:.1f}] on {label}")
    if fractions:prose+=' With identical starts and strength, reconstruction recovers '+ ' and '.join(fractions)+' of the recurrent policy gain over the visual base.'
    branch=source('evidence/resume-1204/navhard-common-starts.json')
    if branch:
        b=branch['recording_fraction']
        gain=100*branch['same_roots_minus_reconstruct_all']['difference']
        prose+=(f" Under the same comparison, the NavHard recovery estimate is {100*b['fraction']:.1f}\\% "
                f"[{100*b['interval'][0]:.1f}\\%, {100*b['interval'][1]:.1f}\\%] across 34 recordings. "
                f"Resetting the independent policy to the base action at branch starts adds {gain:.3f} two-stage points at this common strength. "
                "Branch starts and strength therefore affect the apparent recovery fraction.")
    return ['\n'.join(tab),prose]


def official_performance():
    readings=[]
    for split,label in [('TEST','NAVTEST'),('NAVHARD','NavHard')]:
        z=source('results/metric-first-history-v1/'+split+'/summary.json')
        if not z:continue
        d=z['results']['v2.2']['individual_scores']
        readings.append(f"{label} scores {score(d['request-metric-first'])} for independent reconstruction and {score(d['online-metric-first'])} for persistent memory.")
        if split=='TEST':
            v=z['results']['v1.1']['individual_scores']
            readings.append(f"Their NAVTEST PDMS values are {score(v['request-metric-first'])} and {score(v['online-metric-first'])}.")
    if not readings:return []
    return [r'\paragraph{Operating point.} Selecting purely for development ePDMS chose $\beta=0.01$ for reconstruction and $0.04$ for persistent memory before target access. '+' '.join(readings)]

def abstract():
    test=source('evidence/agentinput-inertia-v1/opened-TEST.json') or source('results/independent-request-identity-v1/TEST.json')
    hard=source('evidence/agentinput-inertia-v1/opened-NAVHARD.json') or source('results/independent-request-identity-v1/NAVHARD.json')
    if test:
        left=100*test['native']['v2.2']['score']['difference']
        which='Reconstructing the preceding decision from one official four-frame request'
    else:
        st=source('evidence/credit_inertia/opened-TEST.json')['primary_policy_minus_beta0']
        left=100*st['history-previous-vla']['ePDMS']['delta']
        which='Reconstructing the preceding decision from a four-frame raw-sensor window'
    if hard:
        lh=100*hard['native']['v2.2']['score']['difference'];hard_protocol='independent reconstruction'
    else:
        sh=source('evidence/credit_inertia/opened-NAVHARD.json')['primary_policy_minus_beta0']
        lh=100*sh['history-previous-vla']['two_stage_ePDMS']['delta'];hard_protocol='a raw-window reconstruction'
    timing=source('evidence/lazy-latency-128/PASS.json')['timing']
    return [
        "A driving planner can favor trajectories compatible with the plan it issued a moment ago. Independent benchmark requests often provide only observations of that moment. "
        "How much of the planning benefit survives when the previous decision must be reconstructed? We train a trajectory-selection head on a frozen driving vision--language model and vary the available history while holding the current proposals and visual scores fixed. "
        f"On 12,146 NAVTEST requests, persistent memory improves single-stage ePDMS by 1.05 points. {which} recovers {left:.2f} points. On a reactive two-stage benchmark, persistent memory gains 3.34 points and {hard_protocol} gains {lh:.2f}. "
        "We verify when several visible frames suffice to recover the exact action of a snapshot-local recurrent planner. On 839 eligible development windows, three transitions recover its actual online action in every case at the independent-request operating point. "
        "At a common penalty strength and identical sequence starts, reconstruction recovers 72.8\\% [66.1\\%, 79.7\\%] of the NAVTEST gain. Restoring the full observation behind the preceding base decision adds 0.054 points on NAVTEST. Restoring the previous decision the recurrent planner actually issued adds a further 0.231 points. "
        f"Testing candidates in visual-score order preserves the issued command and reduces median persistent-planner decision time from {timing['dense-online']['median_ms']:.0f} to {timing['lazy-online']['median_ms']:.0f} ms on 128 real requests. "
        "These results quantify the value of an issued action, the cost of recovering it, and the consequences of using an approximation."
    ]

if __name__=='__main__':
    all_extra=extras()
    lead=[x for x in all_extra if x.startswith(r'\paragraph{Holding the penalty')]
    render('matched-results.tex',lead+three_references())
    render('abstract.tex',replication.abstract(source))
    augmented_main,augmented_appendix=replication.augmented(source)
    render('official-results.tex',official()+official_performance()+[augmented_main])
    render('additional-evidence.tex',[x for x in all_extra if x not in lead])
    render('public-replay.tex',replication.main_external(source))
    render('safety-transitions.tex',replication.safety(source))
    render('request-certificate.tex',replication.request_certificate(source))
    render('external-controls.tex',replication.replication(source)+[augmented_appendix]+replication.deployment(source)+replication.closed_loop(source))
    atomic_json(PAPER/'build/released-numbers.json',{'status':'PASS','sources':PROOF,'official_text':sha(PAPER/'official-results.tex'),
                'additional_text':sha(PAPER/'additional-evidence.tex')})
