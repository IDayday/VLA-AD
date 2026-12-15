"""Keep source v1 labels and record native IDM route-degeneracy without inventing a result."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np

from navhard_selector_expand_labels import CHUNK,LOCK,N,TASK,atomic_file,bind,read,source,source_one,unchanged


DEGENERATE='Path has to has more than 1 element!'


def one_or_record(job):
    token,case,actions=job
    try:
        score,late,_=source_one(job)
        return score[:,-2]*100,late,{}
    except AssertionError as exc:
        if str(exc)!=DEGENERATE:
            raise
    labels=np.full(len(actions),np.nan,np.float64)
    progress=labels.copy()
    failures={}
    for i,pose in enumerate(actions):
        try:
            score,late,_=source_one((token,case,pose[None]))
            labels[i]=score[0,-2]*100
            progress[i]=late[0]
        except AssertionError as exc:
            if str(exc)!=DEGENERATE:
                raise
            failures[str(i)]=str(exc)
    return labels,progress,failures


def recover(role,index):
    folder,origin=source(role)
    sub=folder/f'{index:02}'
    bank=sub/'actual.npz'
    native=sub/'v1/complete.json'
    receipt=read(native)
    lo,hi=index*CHUNK,(index+1)*CHUNK
    if hi>N[role] or bind(bank)['sha256']!=receipt['input_sha256'] or receipt['scenes']!=CHUNK:
        raise ValueError('Recovery cannot change any original source pose or v1 value')
    with np.load(origin,allow_pickle=False) as data,np.load(bank,allow_pickle=False) as own:
        tokens=own['tokens']
        actions=own['poses']
        if not np.array_equal(data['tokens'][lo:hi],tokens) or not np.array_equal(actions,np.concatenate((data['commands'][lo:hi],data['mixture'][lo:hi,None]),axis=1)):
            raise ValueError('Original source bank differs from the tested command bytes')
    raw=np.load(native.with_name('metrics.npy'),allow_pickle=False)
    v1=raw[:,:,receipt['metric_names'].index('score')]*100
    import score_policies as evaluator
    from score_navsim import BINDING,load_cohort

    scene=load_cohort(BINDING.read_bytes(),'TRAIN')
    evaluator.initialize(sub,'navhard')
    with ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('fork')) as processes:
        results=list(processes.map(one_or_record,[(t,scene[t],p) for t,p in zip(tokens,actions,strict=True)]))
    labels=np.stack([r[0] for r in results]); late=np.stack([r[1] for r in results]); failed={t:r[2] for t,r in zip(tokens.tolist(),results,strict=True) if r[2]}
    physical=sub/'physical.npz'
    atomic_file(physical,lambda f:np.savez(f,tokens=tokens,v1=v1,idm=labels,late=late))
    unchanged(sub/'accepted.json',{'outputs':bind(physical),'native_v1':bind(native),'directives':bind(bank),'root_capture':bind(folder/'capture.json'),
              'rows':len(tokens),'IDM_valid_candidate_cells':int(np.isfinite(labels).sum()),'native_route_degeneracy_misses':failed,
              'missing_labels_are_not_losses_or_dropped_v1_rows':True,'no_native_evaluator_patch_used':True})
    print(role,index,len(tokens),failed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('role',choices=('A','B','C'));p.add_argument('index',type=int)
    a=p.parse_args();recover(a.role,a.index)
