"""Use the official Waymo scorer runtime on the already-qualified exact actor."""

import argparse
from pathlib import Path
import sys

import numpy as np

TASK=Path(__file__).resolve().parents[2]
OUT=TASK/'runtime/edge-external/bc-g2-teacher-continuation'
WOD=OUT/'WOD'
FROZEN=OUT/'frozen-policy.json'
SOURCE=TASK/'runtime/edge-waymo/extensions'
MODES=('bc-g2-teacher-adapted-a33','bc-recorded-adapted-a33')
BASE='initial-three-bc'
PREVIOUS=SOURCE/'heads/anchor-bc-mean-joint-a33/dlc'
sys.path.insert(0,str(TASK/'src/edge_waymo'))
import extension_heads as native
from common import FREEZE,RUNTIME,bind,once,read,sha


def inputs():
    formal=SOURCE/'dlc/features-complete.json'
    manifest=read(formal)
    parity=read(formal.with_name('independent-parity.json'))
    if (manifest['status']!='FEATURE_REPLAY_BITWISE_ACCEPTED' or parity['status']!='WOD_REPLAY_COMPLETE_BINARY_PARITY'
            or manifest['freeze_sha256']!=sha(FREEZE) or parity['manifest_sha256']!=sha(formal)
            or len(manifest['frames'])!=479 or set(manifest['frames'])!=set(read(FREEZE)['targets'])):
        raise ValueError('The original causal Waymo comparison must cover the accepted 479 frames')
    return formal,manifest


def infer():
    import torch
    from bc_g2_teacher_evaluate import ACTOR,BC,Actor
    native.ROOT=WOD
    formal,manifest=inputs()
    frozen=read(FROZEN)
    reference=read(PREVIOUS/'accepted.json')['predictions']
    if sha(reference['path'])!=reference['sha256']:
        raise ValueError('Existing BC Waymo forecasts changed')
    previous=read(reference['path'])['trajectories']
    original=Actor(BC/'policy.json')
    models={key:Actor(TASK/frozen['identities'][key]['path']) for key in MODES}
    outputs={key:{} for key in MODES}
    torch.set_num_threads(6)
    worst=0.
    with torch.inference_mode():
        for key,item in manifest['frames'].items():
            detail=item['feature']
            if sha(detail['path'])!=detail['sha256']:
                raise ValueError(f'Real causal Waymo features changed for {key}')
            with np.load(detail['path'],allow_pickle=False) as data:
                z,q=(torch.from_numpy(data[k]).view(torch.bfloat16)[None] for k in ('z','query'))
                aux=torch.from_numpy(data['aux'])[None]
            old=original(z,q,aux)[0].numpy()
            worst=max(worst,float(np.max(np.abs(old-np.asarray(previous[key])))))
            for mode,model in models.items():
                plan=model(z,q,aux)
                if plan.shape!=(1,8,3) or not torch.isfinite(plan).all():
                    raise ValueError(f'Wrong actual Waymo action for {mode}/{key}')
                outputs[mode][key]=plan[0].tolist()
    if worst>.00007:
        raise ValueError(f'Original actor Waymo replay differs by {worst}')
    for mode,forecasts in outputs.items():
        policy=frozen['identities'][mode]
        native.freeze(mode,TASK/policy['path'],ACTOR,FROZEN,policy['sha256'])
        home=WOD/'heads'/mode
        once(home/'dlc/predicted.json',{'arm':mode,'freeze':bind(home/'freeze.json'),
             'paired_feature_manifest':bind(formal),'trajectories':forecasts})
    once(WOD/'causal-replay.json',{'causal_inputs':bind(formal),'policy':bind(FROZEN),'frames':len(previous),
         'original_actor_max_disagreement_m_or_rad':worst,'accepted_original':reference})


def score():
    from score_validation import combine,paired_intervals
    native.ROOT=WOD
    formal,manifest=inputs()
    causal=read(WOD/'causal-replay.json')
    if causal['causal_inputs']!=bind(formal) or causal['policy']!=bind(FROZEN):
        raise ValueError('Unmatched causal cache or actor')
    original=read(PREVIOUS/'accepted.json')
    base=original['row_scores']
    if sha(base['path'])!=base['sha256']:
        raise ValueError('Original BC official rating rows changed')
    outcomes={BASE:read(base['path'])['rfs']}
    receipts={BASE:bind(PREVIOUS/'accepted.json')}
    for method in MODES:
        native.score(method,'dlc')
        arm=WOD/'heads'/method/'dlc'
        outcomes[method]=read(arm/'row-scores.json')['rfs']
        receipts[method]=bind(arm/'accepted.json')
        if set(outcomes[method])!=set(manifest['frames']):
            raise ValueError('Different original vs matched trained WOD frame coverage')
    labels=read(RUNTIME/'labels.json')
    frozen=read(FREEZE)
    results={}
    for cohort in ('paired','complete_history_only'):
        ids=[k for k in frozen['targets'] if cohort=='paired' or k not in frozen['padding_targets']]
        by_category={}
        for key in ids:
            by_category.setdefault(labels[key]['category'],[]).append(key)
        paired={}
        for left,right in ((MODES[0],MODES[1]),(MODES[0],BASE),(MODES[1],BASE)):
            r=paired_intervals({'native-soft-mix':outcomes[left],'original':outcomes[right]},by_category,True)['original']
            paired[f'{left} minus {right}']={'RFS_delta':r['main_minus_comparator'],'CI95':r['ci95']}
        results[cohort]={'frames':len(ids),'RFS':{k:combine(v,by_category)['rfs_overall'] for k,v in outcomes.items()},
                         'paired':paired}
    once(WOD/'complete.json',{'frozen':bind(FROZEN),'causal_replay':bind(WOD/'causal-replay.json'),
         'evaluation':'official Waymo scorer and protobuf with the unchanged project 4 s/5 s time protocol',
         'native_receipts':receipts,'results':results})
    print(results,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('infer','score'))
    {'infer':infer,'score':score}[parser.parse_args().phase]()
