"""Pair the two proposal counts and two output pullbacks on the complete official Waymo population."""

from pathlib import Path

import numpy as np

from bc_g2_teacher_waymo import FREEZE, RUNTIME, bind, inputs, once, read, sha
from score_validation import combine, paired_intervals

TASK=Path(__file__).resolve().parents[2]
WOD=TASK/'runtime/edge-external/proposal-ensemble-exact-cpu/WOD'
BASE=TASK/'runtime/edge-waymo/extensions/heads'
HARD=TASK/'runtime/edge-target-explore/six-hard-closure'
NAME='proposal-ensemble-se2-mean'
ENSEMBLE=TASK/'runtime/edge-external/proposal-ensemble'
ORIGINAL=TASK/'runtime/edge-evening/policies'
IDENTITIES={
    'single_hard':BASE/'anchor-bc-mean-hard-control/dlc/accepted.json',
    'single_one_third':BASE/'anchor-bc-mean-joint-a33/dlc/accepted.json',
    'six_hard':BASE/'six-hard-mean/dlc/accepted.json',
    'six_one_third':WOD/'heads'/NAME/'dlc/accepted.json',
}
FACTORS={
    'pullback_at_single':{'single_one_third':1,'single_hard':-1},
    'pullback_at_six':{'six_one_third':1,'six_hard':-1},
    'six_minus_one_at_hard':{'six_hard':1,'single_hard':-1},
    'six_minus_one_at_one_third':{'six_one_third':1,'single_one_third':-1},
    'interaction':{'six_one_third':1,'six_hard':-1,'single_one_third':-1,'single_hard':1},
}


def signed(item):
    if sha(item['path'])!=item['sha256']:
        raise ValueError('A previously accepted policy row or declared actor changed')
    return read(item['path'])


def main():
    payload,observations=inputs()
    hard,single=(read(ORIGINAL/n/'policy.json') for n in ('anchor-bc-mean-hard-control','anchor-bc-mean-joint-a33'))
    six=read(ENSEMBLE/'frozen-policy.json')
    six_ref=read(TASK/six['reference']['checkpoint'])
    control=read(HARD/'policy.json')
    original=ENSEMBLE/'policies'/NAME/'policy.json'
    if (hard['rule']!={**single['rule'],'alpha':0.} or single['rule']!=six['rule']
            or hard['programs']!=single['programs'] or hard['reference_weights']!=single['reference_weights']
            or six_ref!=single or control['alpha']!=0. or control['original_weights']['sha256']!=sha(original)):
        raise ValueError('The factorial layout changes more than proposal count and final shared pullback')
    exact_b=read(WOD/'complete.json')
    exact_hard=read(HARD/'waymo-accepted.json')
    if (exact_b['native_official']!=bind(IDENTITIES['six_one_third']) or exact_hard['features']!=bind(payload)
            or exact_hard['native']['six-hard-mean']!=bind(IDENTITIES['six_hard'])):
        raise ValueError('Exact service native ensemble proof changed')
    common=read(FREEZE)
    labels=read(RUNTIME/'labels.json')
    ratings={}
    for name,p in IDENTITIES.items():
        record=read(p)
        pred=signed(record['predictions'])
        if pred['paired_feature_manifest']!=bind(payload):
            raise ValueError(f'Unequal actual Waymo observation identity: {name}')
        before=signed(record['row_scores'])['rfs']
        if set(before)!=set(observations['frames']) or set(pred['trajectories'])!=set(before):
            raise ValueError(f'Incomplete same-scene native control: {name}')
        ratings[name]=before
    groups_summary={}
    for population in ('paired','complete_history_only'):
        keys=[t for t in common['targets'] if population=='paired' or t not in common['padding_targets']]
        cats={}
        for key in keys:
            cats.setdefault(labels[key]['category'],[]).append(key)
        means={n:combine(values,cats)['rfs_overall'] for n,values in ratings.items()}
        null={key:{'rfs':0.} for key in keys}
        outcomes={}
        for name,terms in FACTORS.items():
            row={key:{'rfs':sum(weight*ratings[model][key]['rfs'] for model,weight in terms.items())} for key in keys}
            exact=paired_intervals({'native-soft-mix':row,'original':null},cats,True)['original']
            if abs(exact['main_minus_comparator']-sum(w*means[n] for n,w in terms.items()))>1e-9:
                raise ValueError('Official category mean does not match the paired factorial response')
            outcomes[name]={'delta_RFS':exact['main_minus_comparator'],'ci95':exact['ci95']}
        groups_summary[population]={'frames':len(keys),'RFS':means,'paired_effects':outcomes}
    once(WOD/'factorial-479.json',{'same_current_observation':bind(payload),'native_original':{n:bind(p) for n,p in IDENTITIES.items()},
         'native_current_B_waymo':bind(WOD/'complete.json'),'six_hard_closure_waymo':bind(HARD/'waymo-accepted.json'),
         'fixed_common_reference_sha256':[x['sha256'] for x in single['reference_weights']],
         'proposal_seeds':six['seeds'],'official_native_category_results':groups_summary})
    print(groups_summary,flush=True)


if __name__=='__main__':
    main()
