"""Check actionable source regret and separate tied rankings from actual metric changes."""

from pathlib import Path

import numpy as np

from causal_interpolation_audit import interval
from gtrs_teacher_source import read,verify,write
from offset_native_cache import OUT,bind
from offset_native_action_labels import BANK,BASE


def summary():
    complete=OUT/'source-offset-actual-action-labels.json'
    accepted=read(complete)
    stats={}
    for role,node in accepted['conditions'].items():
        rows=[]
        for item in node['source_chronological_pop']['rows']:
            p=Path(item['path'])
            verify(p,item['sha256'])
            rows.append(read(p))
        if not rows:
            continue
        groups=np.asarray([r['recording'] for r in rows])
        actual=np.asarray([[r['policy_scores']['moved'][k]['source_Diagnostic_noEC'] for k in BANK] for r in rows])
        wrong=np.asarray([[r['wrong_parent_cache_diagnostic'][k]['source_Diagnostic_noEC'] for k in BANK] for r in rows])
        best=actual.max(1)
        baseline=actual[:,BANK.index(BASE)]
        fixed=[actual[:,j]-baseline for j in range(len(BANK))]
        wrong_pick=wrong.argmax(1)
        correct_pick=actual.argmax(1)
        regret=best-actual[np.arange(len(rows)),wrong_pick]
        unequal=actual.max(1)-actual.min(1)
        stats[role]={'count':len(rows),'recordings':len(set(groups)),
            'all_three_Native_IDM_equal_within_0_1pt':int((unequal<=.001+1e-12).sum()),
            'wrong_parent_vs_correct_top_id_changes_same_first_tie_rule':int(np.sum(wrong_pick!=correct_pick)),
            'wrong_parent_selection_actual_offset_regret':interval(100*regret,groups),
            'wrong_parent_selection_regret_over_3_pts':int((regret>.03+1e-12).sum()),
            'best_possible_gain_over_fixed_6BC_hard_pts':interval(100*(best-baseline),groups),
            'gain_over_3_pts_challenging_cases':int(((best-baseline)>.03+1e-12).sum()),
            'each_fixed_policy_gain_vs_6BC_hard_pts':{
                name:interval(100*d,groups) for name,d in zip(BANK,fixed,strict=True)},
            'num_one_way_gains_over_3_pts_by_policy':{name:int((d>.03+1e-12).sum())
                                                     for name,d in zip(BANK,fixed,strict=True)}}
    write(OUT/'source-conditional-opportunity.json',{'named_bench_rows':bind(complete),
      'same_raw_offset_labels':True,'source_reactive_IDM_not_target_navhard_aggregate':True,
      'observations':stats})
    print(stats,flush=True)


if __name__=='__main__':
    summary()
