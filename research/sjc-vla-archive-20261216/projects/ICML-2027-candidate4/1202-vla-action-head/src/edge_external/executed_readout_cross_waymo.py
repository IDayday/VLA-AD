"""Official native RFS of each branch combination on the same accepted Waymo causal frames."""

import argparse
from pathlib import Path

import numpy as np

from bc_g2_teacher_waymo import FREEZE, RUNTIME, bind, inputs, native, once, read, sha
from executed_readout_cross_spec import ARMS, CELLS, CONTROLS, CROSS, ENTRY, LABELS, LOCK, PRIOR, TASK, WOD, effects


def signed(signature):
    p=Path(signature['path'])
    if sha(p)!=signature['sha256']:
        raise ValueError(f'Changed exact Waymo evidence in {p}')
    return read(p)


def prior_inputs():
    payload,manifest=inputs()
    old=read(PRIOR/'WOD/complete.json')
    if old['causal_frames']!=bind(payload):
        raise ValueError('Changed original Waymo paired feature population')
    return payload,manifest,{current:old['official'][prior] for current,prior in CONTROLS.items()}


def infer():
    import torch
    from executed_readout_cross import Models
    from executed_readout_cross_actor import load_policy

    torch.set_num_threads(1)
    native.ROOT=WOD
    payload,manifest,prior=prior_inputs()
    menu=read(LOCK)['actors']
    models=Models()
    prior_plans={k:signed(signed(v)['predictions'])['trajectories'] for k,v in prior.items()}
    deployed={k:load_policy(TASK/menu[k]['path']) for k in CROSS}
    exact={k:{} for k in ARMS}
    delta={k:[] for k in CONTROLS}
    ids=list(manifest['frames'])
    proof={}
    probe={ids[x] for x in (0,17,82,142,364,478)}
    for key,row in manifest['frames'].items():
        data=row['feature']
        if sha(data['path'])!=data['sha256']:
            raise ValueError('Changed valid causal Waymo cache input')
        with np.load(data['path'],allow_pickle=False) as f:
            z,q=(torch.from_numpy(f[k]).view(torch.bfloat16)[None] for k in ('z','query'))
            aux=torch.from_numpy(f['aux'])[None]
        x=models(z,q,aux)
        for name in ARMS:
            value=x[name][0][0]
            if not np.isfinite(value).all():
                raise ValueError('Invalid matched shape/issued Waymo values')
            exact[name][key]=value.tolist()
            if name in CONTROLS:
                diff=value-np.asarray(prior_plans[name][key])
                diff[...,2]=np.arctan2(np.sin(diff[...,2]),np.cos(diff[...,2]))
                delta[name].append(float(np.max(np.abs(diff))))
            if name in deployed and key in probe:
                agreement=float(np.abs(deployed[name](z,q,aux)[0].numpy()-value).max())
                if agreement!=0.:
                    raise ValueError('The Waymo live deployment entry changed actual prediction')
                proof.setdefault(name,{})[key]=agreement
    recertify={}
    new=list(CROSS)
    for name,changes in delta.items():
        count=int((np.asarray(changes)>1e-4).sum())
        if count:
            new.append(name)
        recertify[name]={'max_abs_m_or_rad':max(changes),'rows_over_0_1mm_or_mrad':count}
    for name in new:
        source=menu[name]
        native.freeze(name,TASK/source['path'],ENTRY,LOCK,source['sha256'])
        folder=WOD/'heads'/name
        once(folder/'dlc/predicted.json',{'arm':name,'freeze':bind(folder/'freeze.json'),'paired_feature_manifest':bind(payload),
                                         'trajectories':exact[name]})
    once(WOD/'causal-replay.json',{'reference':bind(LOCK),'paired_manifest':bind(payload),'real_input_proof':proof,
          'prior_diagonals':prior,'max_diagonal_difference':recertify,'new_native_scores':new,'causal_rows':len(ids)})


def score():
    from score_validation import combine, paired_intervals

    native.ROOT=WOD
    payload,manifest,prior=prior_inputs()
    replay=read(WOD/'causal-replay.json')
    if replay['reference']!=bind(LOCK) or replay['paired_manifest']!=bind(payload) or replay['causal_rows']!=479:
        raise ValueError('Inconsistent actor or anchor sources in official scoring')
    outcomes={}
    author={}
    for name in ARMS:
        if name in replay['new_native_scores']:
            native.score(name,'dlc')
            accepted=WOD/'heads'/name/'dlc/accepted.json'
            author[name]=bind(accepted)
        else:
            author[name]=prior[name]
        outcomes[name]=signed(signed(author[name])['row_scores'])['rfs']
        if set(outcomes[name])!=set(manifest['frames']):
            raise ValueError('Wrong exact matched Waymo frame set')
    frozen=read(FREEZE)
    labels=read(RUNTIME/'labels.json')
    comparisons={}
    for population in ('paired','complete_history_only'):
        groups={}
        selected=[]
        for key in frozen['targets']:
            if population=='paired' or key not in frozen['padding_targets']:
                groups.setdefault(labels[key]['category'],[]).append(key)
                selected.append(key)
        summaries={}
        for label in LABELS:
            names={cell:f'cross-{label}-{cell.lower()}' for cell in CELLS}
            levels={cell:combine(outcomes[n],groups)['rfs_overall'] for cell,n in names.items()}
            per_frame={cell:np.asarray([outcomes[n][key]['rfs'] for key in selected]) for cell,n in names.items()}
            null={key:{'rfs':0.} for key in selected}
            paired={}
            for key,values in effects(per_frame).items():
                a={note:{'rfs':float(v)} for note,v in zip(selected,values,strict=True)}
                result=paired_intervals({'native-soft-mix':a,'original':null},groups,True)['original']
                if abs(result['main_minus_comparator']-effects(levels)[key])>1e-9:
                    raise ValueError('Category-macro factorial effects do not match Waymo combined scores')
                paired[key]={'RFS_delta':result['main_minus_comparator'],'CI95':result['ci95']}
            summaries[label]={'RFS':levels,'macro_paired_factorial_effects':paired}
        comparisons[population]={'frames':len(selected),'by_label':summaries}
    once(WOD/'complete.json',{'original_native_scorer':True,'models':author,'lock':bind(LOCK),
                              'causal_replay':bind(WOD/'causal-replay.json'),'cohorts':comparisons})
    print(comparisons,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('infer','score'))
    {'infer':infer,'score':score}[cli.parse_args().mode]()
