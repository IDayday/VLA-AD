"""Label new independent source subsets under v1 logging and actual IDM response."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from navhard_six_drivor_source_native import TASK, atomic_file, bind, read, source_one, unchanged


ROOT=TASK/'runtime/edge-target-explore/navhard-command-selector/expanded'
ROLE=('A','B','C')
N={'A':2048,'B':512,'C':512}
CHUNK=512
LOCK=ROOT/'frozen.json'


def source(role):
    folder=ROOT/'source'/role
    native=read(folder/'capture.json')
    file=folder/'captured.npz'
    if bind(file)!=native['actual_commands'] or bind(LOCK)!=native['manual_inputs'] or native['frames']!=N[role]:
        raise ValueError('No source coverage of the new actual held commands')
    return folder,file


def label(role,index):
    folder,full=source(role)
    low,high=index*CHUNK,(index+1)*CHUNK
    if not 0<=low<high<=N[role]:raise ValueError('Invalid physical source partition')
    with np.load(full,allow_pickle=False) as info:
        tokens=info['tokens'][low:high]
        labels=info['commands'][low:high]
        mixture=info['mixture'][low:high,None]
        actions=np.concatenate((labels,mixture),axis=1)
    sub=folder/f'{index:02}'
    sub.mkdir(exist_ok=True)
    pack=sub/'actual.npz'
    ids=np.broadcast_to(np.arange(actions.shape[1]),actions.shape[:2]).copy()
    if not pack.exists():atomic_file(pack,lambda f:np.savez(f,tokens=tokens,poses=actions,candidate_ids=ids))
    with np.load(pack,allow_pickle=False) as v:
        if not np.array_equal(v['poses'],actions) or not np.array_equal(v['tokens'],tokens):
            raise ValueError('Previously filed actual source command inputs changed')
    native=sub/'v1'
    if not native.exists():
        with TemporaryDirectory(dir=sub) as temporary:
            target=Path(temporary)/'v1'
            subprocess.run([sys.executable,'-Bu','src/score_candidates.py','--protocol','v1','--split','TRAIN','--input',str(pack),
                            '--workers','14','--batch-size','4','--verify-per-scene','1','--output',str(target)],cwd=TASK,check=True)
            target.rename(native)
    check=read(native/'complete.json')
    if (check['verified']!=len(tokens) or check['input_sha256']!=bind(pack)['sha256'] or
            check['files_sha256']['metrics.npy']!=bind(native/'metrics.npy')['sha256'] or
            not np.array_equal(np.load(native/'candidate_ids.npy',allow_pickle=False),ids)):
        raise ValueError('Same source native v1 candidate bank must be replayed')
    logged=np.load(native/'metrics.npy',allow_pickle=False)[:,:,check['metric_names'].index('score')]*100
    import score_policies as evaluator
    from score_navsim import BINDING,load_cohort

    world=load_cohort(BINDING.read_bytes(),'TRAIN')
    evaluator.initialize(sub,'navhard')
    with ProcessPoolExecutor(max_workers=18,mp_context=multiprocessing.get_context('fork')) as pool:
        results=list(pool.map(source_one,[(t,world[t],p) for t,p in zip(tokens,actions,strict=True)]))
    values=np.stack([r[0][:,evaluator.V2_METRICS.index('score_no_ec')] for r in results])*100
    late=np.stack([r[1] for r in results])
    physical=sub/'physical.npz'
    atomic_file(physical,lambda f:np.savez(f,tokens=tokens,v1=logged,idm=values,late=late))
    unchanged(sub/'accepted.json',{'outputs':bind(physical),'native_v1':bind(native/'complete.json'),'directives':bind(pack),
              'root_capture':bind(folder/'capture.json'),'rows':len(tokens),'distinct_IDM_rollouts':sum(i[2] for i in results)})
    print(role,index,len(tokens),logged.mean(0),values.mean(0),flush=True)


def merge(role):
    folder,original=source(role)
    parts=[]
    states=[]
    for i in range(N[role]//CHUNK):
        receipt=folder/f'{i:02}'/'accepted.json'
        meta=read(receipt)
        f=TASK/meta['outputs']['path']
        if bind(f)!=meta['outputs'] or meta['root_capture']!=bind(folder/'capture.json') or meta['rows']!=CHUNK:
            raise ValueError('A partial source label operation used the wrong command archive')
        with np.load(f,allow_pickle=False) as data:states.append({k:data[k].copy() for k in data.files})
        parts.append(bind(receipt))
    with np.load(original,allow_pickle=False) as raw:
        accept={k:raw[k].copy() for k in ('tokens','sessions','commands','mixture')}
    physical={k:np.concatenate([p[k] for p in states],axis=0) for k in states[0]}
    if not np.array_equal(accept['tokens'],physical.pop('tokens')) or len(set(accept['tokens']))!=N[role]:
        raise ValueError('The expanded source label bank needs all actual rows in order')
    for key,values in physical.items():
        accept[key]=values[:,:3]
        accept['mix_'+key]=values[:,3]
    output=folder/'labels.npz'
    atomic_file(output,lambda f:np.savez(f,**accept))
    unchanged(folder/'accepted.json',{'packed':bind(output),'source_records':len(set(accept['sessions'])),
              'source_frames':N[role],'context':bind(LOCK),'matched_directives':bind(original),'parts':parts})
    print(role,N[role],len(set(accept['sessions'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('label','merge'))
    p.add_argument('--role',choices=ROLE,required=True)
    p.add_argument('--index',type=int)
    a=p.parse_args()
    if a.action=='label': label(a.role,a.index)
    else:merge(a.role)
