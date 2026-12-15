"""Replay the same four policies on official Waymo causal frames and rate the actual plans."""

import argparse
from pathlib import Path
import sys

import numpy as np

TASK=Path(__file__).resolve().parents[2]
ROOT=TASK/'runtime/edge-external/executed-readout-training'
WOD=ROOT/'WOD'
POLICY=ROOT/'frozen-policy.json'
BASE='initial-three-bc'
sys.path.insert(0,str(TASK/'src/edge_waymo'))
import extension_heads as native
from bc_g2_teacher_waymo import inputs, PREVIOUS
from common import FREEZE, RUNTIME, bind, once, read, sha


def verify_matches():
    lock=read(POLICY)
    menu=lock['actors']
    for source in menu.values():
        if sha(TASK/source['path'])!=source['sha256']:
            raise ValueError('Changed the NAVSIM-registered Waymo actual actor')
    return lock


def infer():
    import torch
    from executed_readout_evaluation import CPUModels, ENTRY
    payload,frames=inputs()
    lock=verify_matches()
    native.ROOT=WOD
    previous=read(PREVIOUS/'accepted.json')
    item=previous['predictions']
    if sha(item['path'])!=item['sha256']:
        raise ValueError('Original common actual Waymo anchor changed')
    old=read(item['path'])['trajectories']
    actor=CPUModels()
    modes={k:{} for k in lock['actors']}
    worst=0.
    torch.set_num_threads(6)
    with torch.inference_mode():
        for key,row in frames['frames'].items():
            t=row['feature']
            if sha(t['path'])!=t['sha256']:
                raise ValueError('Changed immutable genuine Waymo camera replay')
            with np.load(t['path'],allow_pickle=False) as data:
                z,q=(torch.from_numpy(data[k]).view(torch.bfloat16)[None] for k in ('z','query'))
                state=torch.from_numpy(data['aux'])[None]
            fresh=actor(z,q,state)
            original=fresh[BASE][0][0]
            worst=max(worst,float(np.max(np.abs(original-np.asarray(old[key])))))
            for name in modes:
                poses=fresh[name][0][0]
                if poses.shape!=(8,3) or not np.isfinite(poses).all():
                    raise ValueError(f'Invalid actual Waymo planning output for {key}/{name}')
                modes[name][key]=poses.tolist()
    if worst>7e-5:
        raise ValueError(f'Current same-input original Waymo actor disagrees with the archived reference by {worst}')
    for model,output in modes.items():
        source=lock['actors'][model]
        native.freeze(model,TASK/source['path'],ENTRY,POLICY,source['sha256'])
        folder=WOD/'heads'/model
        once(folder/'dlc/predicted.json',{'arm':model,'freeze':bind(folder/'freeze.json'),
             'paired_feature_manifest':bind(payload),'trajectories':output})
    once(WOD/'causal-replay.json',{'actual_frames':len(old),'causal_exposure':bind(payload),
          'readout_lock':bind(POLICY),'original_replay_max_abs':worst,'matched_prior_score':bind(PREVIOUS/'accepted.json')})


def score():
    from score_validation import combine,paired_intervals

    native.ROOT=WOD
    payload,items=inputs()
    lock=verify_matches()
    replay=read(WOD/'causal-replay.json')
    if replay['readout_lock']!=bind(POLICY) or replay['causal_exposure']!=bind(payload):
        raise ValueError('WOD forecasts are not from the same immutable native actor')
    old=read(PREVIOUS/'accepted.json')
    if sha(old['row_scores']['path'])!=old['row_scores']['sha256']:
        raise ValueError('Original matched RFS data changed')
    scores={BASE:read(old['row_scores']['path'])['rfs']}
    paths={BASE:bind(PREVIOUS/'accepted.json')}
    for name in lock['actors']:
        native.score(name,'dlc')
        folder=WOD/'heads'/name/'dlc'
        scores[name]=read(folder/'row-scores.json')['rfs']
        paths[name]=bind(folder/'accepted.json')
        if set(scores[name])!=set(items['frames']):
            raise ValueError('Incorrect original matched Waymo scenes')
    frozen=read(FREEZE)
    labels=read(RUNTIME/'labels.json')
    results={}
    for split in ('paired','complete_history_only'):
        keys=[x for x in frozen['targets'] if split=='paired' or x not in frozen['padding_targets']]
        by_cat={}
        for key in keys:
            by_cat.setdefault(labels[key]['category'],[]).append(key)
        contrasts={}
        for label in ('teacher','recorded'):
            left,right=(f'executed-loss-{label}-{where}' for where in ('executed','reference'))
            x=paired_intervals({'native-soft-mix':scores[left],'original':scores[right]},by_cat,True)['original']
            contrasts[f'{left} minus {right}']={'DS_RFS_delta':x['main_minus_comparator'],'CI95':x['ci95']}
        results[split]={'frames':len(keys),'RFS':{k:combine(x,by_cat)['rfs_overall'] for k,x in scores.items()},
                        'same_label_training_location_comparison':contrasts}
    once(WOD/'complete.json',{'frozen_policy':bind(POLICY),'official':paths,'causal_frames':bind(payload),
                              'actual_original_rfs':results})
    print(results,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('infer','score'))
    {'infer':infer,'score':score}[cli.parse_args().action]()
