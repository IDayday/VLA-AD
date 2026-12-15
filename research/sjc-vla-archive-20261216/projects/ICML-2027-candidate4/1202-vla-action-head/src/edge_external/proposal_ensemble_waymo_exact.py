"""Verify the deployed batch-one single-thread actor on the complete official WOD cohort."""

import argparse
from pathlib import Path

import numpy as np

from bc_g2_teacher_waymo import FREEZE, RUNTIME, bind, inputs, native, once, read, sha

TASK=Path(__file__).resolve().parents[2]
NAME='proposal-ensemble-se2-mean'
ORIGINAL=TASK/'runtime/edge-external/proposal-ensemble'
HUG=TASK/'runtime/edge-evening/hugsim/corrected_heading_v1'/NAME/'full'
WOD=TASK/'runtime/edge-external/proposal-ensemble-exact-cpu/WOD'
NAV_AUTHORITY=WOD.parent/'official/TEST/service-exact-complete.json'
ENTRY=ORIGINAL/'policies'/NAME/'hug-entry.json'
POLICY_PROOF=ENTRY.with_name('same-actor-proof.json')
OLD=ORIGINAL/'WOD/heads'/NAME/'dlc/accepted.json'
BASE=TASK/'runtime/edge-waymo/extensions/heads'
COMPARATORS={x:BASE/y/'dlc/accepted.json' for x,y in (
    ('same_three_BC_pure','anchor-bc-mean-pure-control'),
    ('single_proposal_same_three_BC','anchor-bc-mean-joint-a33'),
    ('native_G2_expert_original','expert-original'))}


def signed(item):
    path=Path(item['path'])
    if sha(path)!=item['sha256']:
        raise ValueError(f'Invalid immutable Waymo source: {path}')
    return read(path)


def camera(item):
    feature=item['feature']
    if sha(feature['path'])!=feature['sha256']:
        raise ValueError('Changed genuine Waymo feature cache')
    return feature


def infer():
    import torch
    from proposal_ensemble_exact import load_actor, trace_candidate_ids

    payload,manifest=inputs()
    original=read(ORIGINAL/'WOD/replay.json')
    if original['feature_manifest']!=bind(payload) or original['frames']!=479:
        raise ValueError('Recorded original WOD actor uses a different matched population')
    authority=read(NAV_AUTHORITY)
    config=read(ENTRY)
    if (not authority['B_native_v2_qualified'] or authority['original_policy']['sha256']!=sha(ENTRY)
            or read(HUG/'protocol.json')['models'][NAME]!=config
            or read(HUG/'complete.json')['protocol_sha256']!=sha(HUG/'protocol.json')):
        raise ValueError('WOD must use the same actual qualified HUG B policy')
    old=signed(read(OLD)['predictions'])['trajectories']
    native.ROOT=WOD
    actor,module=load_actor()
    forward={}
    slots={}
    worst=0.
    old_slots={}
    for nthreads in (1,6):
        torch.set_num_threads(nthreads)
        with trace_candidate_ids(module) as trace,torch.inference_mode():
            for key,item in manifest['frames'].items():
                feature=camera(item)
                with np.load(feature['path'],allow_pickle=False) as d:
                    z,q=(torch.from_numpy(d[k]).view(torch.bfloat16)[None] for k in ('z','query'))
                    state=torch.from_numpy(d['aux'])[None]
                trace.clear()
                predicted=actor(z,q,state)[0].numpy()
                if len(trace)!=6 or predicted.shape!=(8,3) or not np.isfinite(predicted).all():
                    raise ValueError('The six-head real actor emitted invalid native command or slots')
                raw=np.asarray(trace).reshape(6).tolist()
                if nthreads==1:
                    forward[key]=predicted.tolist()
                    slots[key]=raw
                else:
                    old_slots[key]=raw
                    worst=max(worst,float(np.abs(predicted-np.asarray(old[key],np.float32)).max()))
    keys=list(manifest['frames'])
    previous=np.asarray([old[t] for t in keys],dtype=np.float32)
    exact=np.asarray([forward[t] for t in keys],dtype=np.float32)
    xy=np.linalg.norm(previous[...,:2]-exact[...,:2],axis=-1).max(1)
    switched=np.asarray([slots[t] for t in keys])!=np.asarray([old_slots[t] for t in keys])
    bitwise=np.array_equal(previous,exact)
    native.freeze(NAME,Path(config['weights']),Path(config['plugin']),POLICY_PROOF,config['weights_sha256'])
    folder=WOD/'heads'/NAME
    once(folder/'dlc/predicted.json',{'arm':NAME,'freeze':bind(folder/'freeze.json'),'paired_feature_manifest':bind(payload),
                                    'trajectories':forward})
    once(WOD/'one-cpu-thread-replay.json',{'frames':len(keys),'actual_NAVTEST_authority':bind(NAV_AUTHORITY),
         'HUG_same_entry':bind(ENTRY),'whole_actual_causal_input':bind(payload),'old_batch':1,'old_cpu_threads':6,'real_cpu_threads':1,
         'old_batch1_six_thread_replay_max_error':worst,'bitwise_same_as_original':bool(bitwise),
         'moves_over_1cm':int((xy>.01).sum()),'xy_maximum_delta_m':float(xy.max()),
         'any_slot_changed_in_same_model_replay':int(switched.any(1).sum()),
         'slot_changes_by_seed':dict(zip(map(str,module.SEEDS),switched.sum(0).tolist(),strict=True)),
         'old_official':bind(OLD),'new_actual_predicted':bind(folder/'dlc/predicted.json'),
         'distinct_frame_trajectories':int(np.any(previous!=exact,axis=(1,2)).sum())})


def score():
    from score_validation import combine, paired_intervals

    native.ROOT=WOD
    payload,manifest=inputs()
    replay=read(WOD/'one-cpu-thread-replay.json')
    if replay['HUG_same_entry']!=bind(ENTRY) or replay['whole_actual_causal_input']!=bind(payload):
        raise ValueError('Changed model or input after native CPU replay')
    exact=WOD/'heads'/NAME/'dlc/accepted.json'
    native.score(NAME,'dlc')
    own=signed(read(exact)['row_scores'])['rfs']
    controls={name:signed(read(p)['row_scores'])['rfs'] for name,p in COMPARATORS.items()}
    controls['original_six_thread_ensemble']=signed(read(OLD)['row_scores'])['rfs']
    if any(set(r)!=set(manifest['frames']) for r in (own,*controls.values())):
        raise ValueError('A matched native Waymo comparator covers a different population')
    labels=read(RUNTIME/'labels.json')
    known=read(FREEZE)
    outcomes={}
    for population in ('paired','complete_history_only'):
        frames=[t for t in known['targets'] if population=='paired' or t not in known['padding_targets']]
        sets={}
        for t in frames:
            sets.setdefault(labels[t]['category'],[]).append(t)
        paired={}
        for name,rows in controls.items():
            value=paired_intervals({'native-soft-mix':own,'original':rows},sets,True)['original']
            paired[name]={'RFS':combine(rows,sets)['rfs_overall'],'paired_delta':value['main_minus_comparator'],'ci95':value['ci95']}
        outcomes[population]={'frames':len(frames),'service_native_RFS':combine(own,sets)['rfs_overall'],
             'ADE4_m':read(exact)['results'][population]['common_4s']['ade_4s_m'],'paired':paired}
    once(WOD/'complete.json',{'native_official':bind(exact),'native_same_frozen_hug_B':bind(ENTRY),
          'full_NAVTEST_single_cpu_thread':bind(NAV_AUTHORITY),'causal_replay':bind(WOD/'one-cpu-thread-replay.json'),
          'comparator_authority':{name:bind(p) for name,p in COMPARATORS.items()},'official_score':outcomes})
    print(outcomes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('infer','score'))
    {'infer':infer,'score':score}[p.parse_args().action]()
