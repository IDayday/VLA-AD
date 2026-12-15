"""Isolated native NAVSIM source scoring for the nine committee actions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np


TASK=Path(__file__).resolve().parents[2]
ROOT=TASK/'runtime/edge-target-explore/navhard-six-drivor'
LOCK=ROOT/'frozen.json'
N=256
sys.path.insert(0,str(TASK/'src'))


def bind(path):
    with path.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    return {'path':str(path.relative_to(TASK)),'sha256':sha}


def read(path):
    return json.loads(path.read_bytes())


def atomic_file(path, write):
    with NamedTemporaryFile(mode='w+b',dir=path.parent,delete=False) as f:
        out=Path(f.name)
        write(f)
        f.flush()
        out.replace(path)


def unchanged(path,data):
    if path.exists():
        if read(path)!=data:
            raise ValueError('Native source release changed')
    else:
        atomic_file(path,lambda f:f.write((json.dumps(data,indent=2,sort_keys=True)+'\n').encode()))


def source_one(task):
    import score_policies as evaluator
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
    from score_pack import read as packed

    name,case,poses=task
    groups={}
    gather=[]
    for plan in poses:gather.append(groups.setdefault(plan.tobytes(),len(groups)))
    unique=np.frombuffer(b''.join(groups),dtype=np.float32).reshape(len(groups),8,3)
    value,states,_,cache=evaluator.reactive(lzma.decompress(packed(Path(case['cache_v2']))),unique)
    step=evaluator.settings[0].interval_length
    start,stop=(int(round(time/step)) for time in (2,4))
    if (cache.log_name!=case['log_name'] or states.shape[1]<=stop or not np.isfinite(states).all()
            or not np.isfinite(value).all()):
        raise ValueError(f'No genuine source native reactive states: {name}')
    a,b=states[:,start],states[:,stop]
    yaw=np.arctan2(np.sin(a[:,StateIndex.HEADING])+np.sin(b[:,StateIndex.HEADING]),
                    np.cos(a[:,StateIndex.HEADING])+np.cos(b[:,StateIndex.HEADING]))
    late=(b[:,StateIndex.X]-a[:,StateIndex.X])*np.cos(yaw)+(b[:,StateIndex.Y]-a[:,StateIndex.Y])*np.sin(yaw)
    return value[gather],late[gather],len(unique)


def source_replay(role):
    loc=ROOT/'source'/role
    information=read(loc/'forecasts.json')
    cfg=bind(LOCK)
    paths=information['policy_names']
    if information['settings']!=cfg or information['frames']!=N or information['commands']!=bind(loc/'commands.npz'):
        raise ValueError('Source physical trajectories changed after registration')
    args=[sys.executable,'-Bu','src/score_policies.py','--split','TRAIN','--protocol','v1','--panel',str(loc/'tokens.json'),
          '--workers','16','--verify-scenes','8','--output',str(loc/'native-v1')]
    for name in paths:args+=['--predictions',f'{name}={loc/(name+".json")}']
    if not (loc/'native-v1/complete.json').exists():subprocess.run(args,cwd=TASK,check=True)
    sys.path.insert(0,str(TASK/'src'))
    from score_navsim import BINDING,load_cohort
    import score_policies as evaluator
    world=load_cohort(BINDING.read_bytes(),'TRAIN')
    evaluator.initialize(loc,'navhard')
    tokens=information['population']['tokens']
    with np.load(loc/'commands.npz',allow_pickle=False) as f:
        aligned=np.stack([f[k] for k in paths],axis=1)
    with ProcessPoolExecutor(max_workers=18,mp_context=multiprocessing.get_context('fork')) as pool:
        results=list(pool.map(source_one,[(t,world[t],p) for t,p in zip(tokens,aligned,strict=True)]))
    raw=np.stack([x[0] for x in results]); late=np.stack([x[1] for x in results]); counts=[x[2] for x in results]
    file=loc/'reactive.npz'
    atomic_file(file,lambda f:np.savez(f,tokens=tokens,names=paths,raw_idm=raw,late_position=late,distinct_actions=counts))
    old=read(loc/'native-v1/complete.json')
    stats={a:{'v1':old['models'][a]['value'],'IDM_noEC':float(100*raw[:,i,evaluator.V2_METRICS.index('score_no_ec')].mean()),
              'IDM_NC':float(100*raw[:,i,evaluator.V2_METRICS.index('no_at_fault_collisions')].mean()),
              'IDM_progress':float(100*raw[:,i,evaluator.V2_METRICS.index('ego_progress')].mean()),
              'simulated_late_longitudinal_m':float(late[:,i].mean())} for i,a in enumerate(paths)}
    unchanged(loc/'accepted.json',{'native_v1':bind(loc/'native-v1/complete.json'),'reactive':bind(file),'observations':N,
              'role':role,'unique_reactive_trajectories':sum(counts),'recordings':len(set(information['population']['sessions'])),
              'predictions':bind(loc/'forecasts.json'),'metrics':stats})
    print(role,stats,flush=True)



def smoke():
    import score_policies as evaluator
    from score_navsim import BINDING,load_cohort

    home=ROOT/'engineering-native'
    with np.load(home/'inputs.npz',allow_pickle=False) as file:
        tokens=file['tokens'].tolist()
        paths=file['poses']
    evaluator.initialize(home,'navhard')
    world=load_cohort(BINDING.read_bytes(),'TRAIN')
    values=[]
    for t,p in zip(tokens,paths,strict=True):
        q,progress,n=source_one((t,world[t],p))
        if len(q)!=10 or n<=1 or not np.isfinite(progress).all():
            raise ValueError('Ten actual source action alternatives must simulate to a valid four seconds')
        values.append({'token':t,'unique':n,'least_late_progress_m':float(progress.min()),'highest_late_progress_m':float(progress.max())})
    unchanged(ROOT/'engineering.json',{'frames':values,'navigation':list(evaluator.V2_METRICS),'original_registration':bind(LOCK)})
    print(values,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role',choices=('smoke','A','B','C'))
    role=parser.parse_args().role
    if role=='smoke':smoke()
    else:source_replay(role)
