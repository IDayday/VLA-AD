"""Prepare actual source actions and true source response labels for the command selector."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from navhard_six_drivor_source_native import TASK, atomic_file, bind, read, source_one, unchanged


ROOT=TASK/'runtime/edge-target-explore/navhard-command-selector'
PRIOR=TASK/'runtime/edge-target-explore/navhard-six-drivor'
PLAN=TASK/'research/edge-navhard-command-selector.md'
BANK=('joint-e40-a00','six-hard-mean','v1-e25-a17')
MIX='fixed-hard-mean-half'
ROLE=('A','B','C')
LOCK=ROOT/'frozen.json'


def prepare():
    original=read(PRIOR/'source-chosen.json')
    paths={r:PRIOR/'source'/r for r in ROLE}
    source={}
    for role,folder in paths.items():
        native=read(folder/'accepted.json')
        if original['source_receipts'][role]!=bind(folder/'accepted.json') or native['observations']!=256:
            raise ValueError('The complete earlier source-native trajectories changed')
        source[role]={'accept':bind(folder/'accepted.json'),'forecasts':native['predictions'],'reactive':native['reactive'],'logged':native['native_v1']}
        (ROOT/'source'/role).mkdir(parents=True,exist_ok=True)
    unchanged(LOCK,{'plan':bind(PLAN),'source_previous':bind(PRIOR/'source-chosen.json'),'source':source,
                    'choices':list(BANK),'static_mixture_ablation':MIX,'static_mixture_weight':.5,
                    'frozen_committee':read(PRIOR/'frozen.json')['assets'],'ml_shared_seeds':[271831,271832,271833],
                    'train_minibatch':32,'pilot_updates':160,'only_A_fit_B_select_C_confirm':True})
    return read(LOCK)


def mix(left,right):
    yaw=np.stack((left[...,2],right[...,2]),axis=1)
    s=np.sin(yaw).mean(axis=1)
    c=np.cos(yaw).mean(axis=1)
    heading=np.where(np.hypot(s,c)>1e-8,np.arctan2(s,c),left[...,2])
    return np.concatenate(((left[...,:2]+right[...,:2])*.5,heading[...,None]),axis=-1)


def triples(role):
    prior=PRIOR/'source'/role
    old=read(prior/'forecasts.json')
    archived=read(LOCK)['source'][role]
    if any(bind(TASK/item['path'])!=item for item in archived.values()):
        raise ValueError('Source label or actual-action receipts drifted')
    ids=np.asarray(old['population']['tokens'])
    sessions=np.asarray(old['population']['sessions'])
    with np.load(prior/'commands.npz',allow_pickle=False) as storage:
        commands=np.stack([storage[k] for k in BANK],axis=1)
    with np.load(prior/'reactive.npz',allow_pickle=False) as storage:
        if not np.array_equal(storage['tokens'],ids) or storage['names'].tolist()!=old['policy_names']:
            raise ValueError('Actual source action labels order changed')
        values=storage['raw_idm'][:,:,-2]*100
        late=storage['late_position'].copy()
    score=read(prior/'native-v1/complete.json')
    if (not np.array_equal(np.load(prior/'native-v1/tokens.npy',allow_pickle=False),ids) or
            score['files_sha256']['metrics.npy']!=bind(prior/'native-v1/metrics.npy')['sha256']):
        raise ValueError('The frozen training-source labels do not map to these physical actions')
    logged=np.load(prior/'native-v1/metrics.npy',allow_pickle=False)[:,:,score['metric_names'].index('score')]*100
    column=[old['policy_names'].index(k) for k in BANK]
    return ids,sessions,commands,logged[:,column],values[:,column],late[:,column]


def label_mix(role):
    prepare()
    folder=ROOT/'source'/role
    tokens,sessions,modes,v1,idm,late=triples(role)
    combined=mix(modes[:,0],modes[:,1])
    args=folder/'fixed-mix.npz'
    candidate_ids=np.zeros((len(tokens),1),dtype=np.int64)
    atomic_file(args,lambda f:np.savez(f,tokens=tokens,poses=combined[:,None],candidate_ids=candidate_ids))
    native=folder/'native-mix-v1'
    if not native.exists():
        with TemporaryDirectory(dir=folder) as p:
            temp=Path(p)/'result'
            command=[sys.executable,'-Bu','src/score_candidates.py','--protocol','v1','--split','TRAIN','--input',str(args),
                     '--workers','12','--batch-size','1','--verify-per-scene','1','--output',str(temp)]
            subprocess.run(command,cwd=TASK,check=True)
            temp.rename(native)
    real_v1=read(native/'complete.json')
    if (real_v1['input_sha256']!=bind(args)['sha256'] or real_v1['scenes']!=len(tokens)
            or not np.array_equal(np.load(native/'tokens.npy',allow_pickle=False),tokens)):
        raise ValueError('The same global mixture must drive the held and logging comparison')
    mix_v1=np.load(native/'metrics.npy',allow_pickle=False)[:,0,real_v1['metric_names'].index('score')]*100

    import score_policies as evaluator
    from score_navsim import BINDING,load_cohort

    cohort=load_cohort(BINDING.read_bytes(),'TRAIN')
    evaluator.initialize(folder,'navhard')
    with ProcessPoolExecutor(max_workers=14,mp_context=multiprocessing.get_context('fork')) as pool:
        output=list(pool.map(source_one,[(t,cohort[t],p[None]) for t,p in zip(tokens,combined,strict=True)]))
    mix_idm=np.asarray([d[0][0,evaluator.V2_METRICS.index('score_no_ec')] for d in output])*100
    mix_late=np.asarray([d[1][0] for d in output])
    saved=folder/'labels.npz'
    atomic_file(saved,lambda f:np.savez(f,tokens=tokens,sessions=sessions,commands=modes,mixture=combined,
                v1=v1,idm=idm,late=late,mix_v1=mix_v1,mix_idm=mix_idm,mix_late=mix_late))
    unchanged(folder/'accepted.json',{'proof':bind(LOCK),'source_original':read(LOCK)['source'][role],
              'packed':bind(saved),'mixture_v1_native':bind(native/'complete.json'),'physical_rows':len(tokens),
              'recordings':len(set(sessions)),'mix_actual_IDM':float(mix_idm.mean()),'mix_actual_v1':float(mix_v1.mean()),
              'mixture_not_used_as_learned_candidate':True})
    print(role,len(tokens),v1.mean(0),idm.mean(0),mix_v1.mean(),mix_idm.mean(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','mix'))
    p.add_argument('--role',choices=ROLE)
    a=p.parse_args()
    prepare() if a.phase=='prepare' else label_mix(a.role)
