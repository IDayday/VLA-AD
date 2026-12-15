"""Typeset the new fixed-human-reference comparisons from their complete native records."""
import json
from pathlib import Path

TASK=Path(__file__).resolve().parents[2]
ROOT=TASK/'runtime/edge-target-explore'
PAPER=TASK/'runtime/edge-closed-paper/source'
SCORES=TASK/'results/evening-scorecard/closed-deployment'


def read(path):
    return json.loads(path.read_bytes())


def interval(value, digits=4):
    lo,hi=value['ci95']
    return f"${value['mean']:+.{digits}f}\\,[{lo:.{digits}f},{hi:.{digits}f}]$"


def replicates():
    signed=read(ROOT/'six-hard-closure/same-hardware/four-runs.json')
    estimate=read(SCORES/'hug-registered-repeat-effects.json')
    assert signed['once_each_no_run_selection'] and len(estimate['runs'])==4
    full=signed['groups']['full']
    subset=signed['groups']['independent_from_32_reconstructions']
    scores=full['actual_HD']
    compare=estimate['B_mean_minus_each_reference']
    two=compare['two_B_mean_minus_two_hard_mean']
    same=compare['same_node_hard']
    assert abs(two['mean'] - (full['B_average_two']-full['hard_average_two']))<1e-12
    assert abs(same['mean'] - (full['B_average_two']-scores['hard_same_node']))<1e-12
    for tag,role in [('original_B','B_original'),('independent_B','B_repeat'),('hard','hard_other_node'),('same_node_hard','hard_same_node')]:
        assert estimate['runs'][tag]==signed['complete_native_executions'][role]
    hardware=signed['native_physical_card_layout']
    cards={k:[row['uuid'] for row in v] for k,v in hardware.items()}
    assert cards['B_original']==cards['B_repeat']==cards['hard_same_node'] and set(cards['hard_other_node']).isdisjoint(cards['B_original'])
    subset_keys=['B_original_minus_hard_same_node','B_repeat_minus_hard_same_node']
    assert subset['n']==253 and all(subset['paired'][k]['reconstructions']==49 for k in subset_keys)
    mean=estimate['mean_B']
    data=rf"""\paragraph{{Full-suite simulator repetitions on matched hardware.}}
We registered one repeat for the joint-score one-third policy and one for its zero-interpolation control. All four executions started afresh. All 436 episodes contributed to every mean. The original and repeated interpolated policy and the repeated hard control used the same ordered 16 physical accelerators. The first hard control used a second node with the same accelerator model and software versions. The two interpolated runs averaged {mean['mean']:.4f} HD, with a reconstruction interval of $[{mean['ci95'][0]:.4f},{mean['ci95'][1]:.4f}]$. The two hard runs averaged {full['hard_average_two']:.4f}.
\begin{{table}}[!htbp]\centering\small
\caption{{All registered full-suite executions on the joint score columns. The settings share every fitted weight and the conditional slot-selection rule. Only the interpolation coefficient changes. The common-node contrasts compare each interpolated run with the hard control on the very same sixteen accelerators.}}\label{{tab:hug_physical_repeat}}
\begin{{tabular}}{{lrrr}}\toprule
Readout & First execution & Registered repeat & Average\\\midrule
$\alpha=0$ & {scores['hard_other_node']:.4f} & {scores['hard_same_node']:.4f} & {full['hard_average_two']:.4f}\\
$\alpha=1/3$ & {scores['B_original']:.4f} & {scores['B_repeat']:.4f} & {full['B_average_two']:.4f}\\
\bottomrule\end{{tabular}}\end{{table}}
The mean of the two interpolated executions minus the mean of both hard executions is {interval(two)}. Against the common-node hard control alone, the mean difference is {interval(same)}. On the subgroup of 253 episodes from 49 reconstructions outside the 32-episode screen, the two common-node differences are {subset['paired'][subset_keys[0]]['difference']:+.4f} and {subset['paired'][subset_keys[1]]['difference']:+.4f}. The interpolated two-run mean exceeds the single-proposer policy with the same references by {interval(compare['anchor-bc-mean-joint-a33'])} and the direct BC references by {interval(compare['anchor-bc-mean-pure-control'])}. Its difference from the original G2 expert is {interval(compare['expert'])}. The intervals resample the 81 reconstructions and condition on the observed executions. Across the two interpolated runs, {estimate['B_repeat_variation']['episodes_differing_by_more_than_0.02']} matching episodes differ by more than 0.02 HD despite fixed scenario seeds.
"""
    (PAPER/'human-hug-repeats.tex').write_text(data)


def navsim():
    columns=read(ROOT/'human-navhard-columns/outcome.json')['official_target']
    fixed=read(ROOT/'human-v2-reactive-transfer/hard-v2-accepted.json')['native_v2']
    crossed=read(ROOT/'human-anchor-alpha/accepted.json')['complete_suites']
    origin=read(ROOT/'human-navhard-columns/paired-34-recordings.json')['paired']
    linked_dir=ROOT/'human-v2-reactive-transfer'
    native_options=[p for p in (linked_dir/'NAVHARD').glob('*/complete.json') if read(p).get('protocol')=='navhard']
    if len(native_options)>1:
        raise ValueError('A single named two-stage evaluation must cover both signed interpolated policies')
    pulls=[]
    if native_options:
        v1,v2,hard=[read(s) for s in (linked_dir/'TEST/v1/complete.json',linked_dir/'TEST/v2/complete.json',native_options[0])]
        assert v1['scenes']==v2['scenes']==12146 and hard['scenes']==5912 and hard['groups']==225
        assert all(x['full_split_covered'] for x in (v1,v2,hard))
        for a,tag in [('1/6','human-v2-e40-a17'),('1/3','human-v2-e40-a33')]:
            assert v1['predictions'][tag]['sha256']==v2['predictions'][tag]['sha256']
            assert v2['models'][tag]['metric_counts']['two_frame_extended_comfort']==10040
            pulls.append(('v2','.004',a,v1['models'][tag]['value'],v2['models'][tag]['value'],hard['models'][tag]))
    rows=[]
    def append(k,e,a,pd,ep,native):
        one=f'{ep:.3f}' if ep is not None else r'\textemdash'
        rows.append(f'{k} & {e} & ${a}$ & {pd:.3f} & {one} & {native["value"]:.3f} & {native["stage1"]:.3f} & {native["stage2"]:.3f}'+r'\\')
    for arm,e in [('joint-e10-a00','.001'),('joint-e25-a00','.0025'),('v2-e10-a00','.001'),('v2-e40-a00','.004'),('v2-e80-a00','.008')]:
        row=columns[arm]
        ep=None
        if arm in fixed:
            assert row['v1']['commands']['sha256']==fixed[arm]['forecast_sha256'] and fixed[arm]['valid_EC']==10040
            ep=fixed[arm]['value']
        append('Both' if arm.startswith('joint') else 'v2',e,'0',row['v1']['value'],ep,row['NavHard'])
    for row in pulls:
        append(*row)
    for a,tag in [('1/12','human-six-joint-a08'),('1/6','human-six-joint-a17')]:
        row=crossed[tag]
        assert row['v1']['forecast_sha256']==row['v2']['forecast_sha256']
        append('Both','.008',a,row['v1']['value'],row['v2']['value'],row['navhard'])
    strong=origin['v2-e40-a00']['six-hard-mean']
    def diff(entry):
        return interval({'mean':entry['value'],'ci95':entry['ci95']},3)
    table='\n'.join(rows)
    data=rf"""\paragraph{{Can a change in score columns transfer to reactive driving?}}
We kept the same three human-supervised references and all six proposer and score weights. We explored single-column and joint-column selection after observing the earlier joint rule's linked-stage score. The three v2-column hard settings were each evaluated on the complete one-stage and linked two-stage populations. Their single-stage scores and linked-stage scores were calculated independently from the corresponding submitted trajectories.
\begin{{table}}[!htbp]\centering\small
\caption{{Exploration of the common human-reference readout. Each row is one fixed executable setting. A dash marks an unmeasured protocol. NAVSIM v1 and full v2 use the same submitted trajectories when both are reported. NavHard aggregates the two stages inside each linked group.}}\label{{tab:human_linked_columns}}
\begin{{tabular}}{{lrrrrrrr}}\toprule
Score columns & $\epsilon$ & $\alpha$ & PDMS & Full ePDMS & NavHard & Stage 1 & Stage 2\\\midrule
{table}
\bottomrule\end{{tabular}}\end{{table}}
Relative to the joint hard readout with $\epsilon=.008$, the v2-only hard readout at $\epsilon=.004$ changes NavHard by {diff(strong['overall'])}. It loses {abs(strong['stage1']['value']):.3f} points in the first stage and gains {strong['stage2']['value']:.3f} in the second ($[{strong['stage2']['ci95'][0]:.3f},{strong['stage2']['ci95'][1]:.3f}]$, across 34 recordings). This comparison changes both score columns and tolerance. Holding the joint columns and $\epsilon=.008$ fixed, intermediate interpolation reaches {crossed['human-six-joint-a17']['v2']['value']:.3f} full ePDMS but only {crossed['human-six-joint-a17']['navhard']['value']:.3f} NavHard at one-sixth. These are target-selected outcomes on linked data.
"""
    effects_file=linked_dir/'paired-three-native-protocols.json'
    wod_file=linked_dir/'WOD-hard-accepted.json'
    if effects_file.is_file() and wod_file.is_file():
        effects=read(effects_file)['paired_differences']['navhard']
        low=effects['human-v2-e40-a17']['v2-e40-a00']
        high=effects['human-v2-e40-a33']['v2-e40-a00']
        wod=read(wod_file)['4s_to_5s_official_RFS']['paired']
        expert=wod['minus_native_G2_with_shared_extension']
        data+=rf'''Within the v2-only column and identical $\epsilon=.004$, changing the output from zero interpolation to one-sixth or one-third changes NavHard by {diff(low['overall'])} and {diff(high['overall'])}. The respective stage-two changes are {diff(low['stage2'])} and {diff(high['stage2'])}. Both interventions increase full single-stage ePDMS. The zero-interpolation rule also scores {wod['RFS']:.3f} Waymo RFS on all 479 rated inputs, with a difference of {interval({'mean':expert['extension_minus_comparator'],'ci95':expert['ci95']},3)} from the original G2 expert under the same horizon convention.
'''
    (PAPER/'human-native-columns.tex').write_text(data)

if __name__=='__main__':
    replicates()
    navsim()
