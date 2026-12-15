"""Audit every true and wrong initial-state label on the entire sealed source population."""

import numpy as np

from gtrs_teacher_source import read,write
from offset_native_expanded import ROOT,ROSTER,BANK,signed,src


def receipt(role,part):
    folder=ROOT/role/part
    outcomes={k:read(folder/k/'complete.json') for k in ('true','wrong')}
    valid={}
    for mode,result in outcomes.items():
        if result['human_penalty_filter_for_this_comparison'] or result['kind']!=mode:
            raise ValueError('Incorrect human penalty rule or observation population')
        with np.load(signed(result['actual_label_array']),allow_pickle=False) as d:
            if d['command_keys'].tolist()!=list(BANK):
                raise ValueError('Changed three-action menu')
            valid[mode]={int(i) for i in d['source_index'][d['available']]}
    matched=valid['true']&valid['wrong']
    right,wrong=outcomes['true'],outcomes['wrong']
    checked=[]
    for token,ss in right['episode_receipts'].items():
        exact=read(signed(ss))
        if exact['source_index'] not in matched:
            continue
        same=read(signed(wrong['episode_receipts'][token]))
        for key in ('source_index','recording','exact_issued_command_sha256','source_forecast','moved_token','other_origin_token'):
            if exact[key]!=same[key]:
                raise ValueError('True and wrong-state cohorts do not share the exact command bank and source token')
        if (not exact['explicit_no_human_filter'] or not same['explicit_no_human_filter']
                or exact['cache_evidence']['source_frame_type']!='SYNTHETIC'
                or same['cache_evidence']['source_frame_type']!='ORIGINAL'):
            raise ValueError('Use the real corresponding shifted/father source and a common human rule')
        checked.append(exact['source_index'])
    if set(checked)!=matched:
        raise ValueError('Coverage mask and the per-episode native cache scores disagree')
    return {'valid_same_indices':[x for x in sorted(matched)],
            'true':src.bind(folder/'true/complete.json'),'wrong':src.bind(folder/'wrong/complete.json'),
            'eligible_counts':{k:len(s) for k,s in valid.items()},'explicit_control':'same numerical shifted action in father cache'}


def main():
    epoch=read(ROSTER)
    labels={}
    for role,selection in epoch['full'].items():
        labels[role]={p:receipt(role,p) for p in selection['stages']}
    counts={role:sum(len(v['valid_same_indices']) for v in partitions.values()) for role,partitions in labels.items()}
    write(ROOT/'full-matched-complete.json',{'whole_physical_source_roster':src.bind(ROSTER),'valid_pair_counts':counts,
          'comparison_per_partition':labels,'only_three_same_source_frozen_actual_commands':True,'human_filter_disabled_both':True,
          'train_sample_must_be_the_intersection_from_both_native_initial_states':True})
    print(counts,flush=True)


if __name__=='__main__':
    main()
