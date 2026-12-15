"""Use the established TRAIN candidate-native entry for the fixed source panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from navhard_six_drivor_source_native import LOCK, N, ROOT, TASK, atomic_file, bind, read, source_one, unchanged


def replay(role):
    nav=read(ROOT/'condition.json')
    if nav['action']!='source_replay' or nav['plan']!=bind(LOCK):
        raise ValueError('The actual A-family study does not authorize this source replay')
    loc=ROOT/'source'/role
    information=read(loc/'forecasts.json')
    order=information['policy_names']
    tokens=np.asarray(information['population']['tokens'])
    if information['settings']!=bind(LOCK) or information['frames']!=N or information['commands']!=bind(loc/'commands.npz'):
        raise ValueError('Source physical trajectories changed after the scientific registration')
    with np.load(loc/'commands.npz',allow_pickle=False) as f:
        poses=np.stack([f[n] for n in order],axis=1)
    if poses.shape!=(N,len(order),8,3) or len(set(tokens))!=N:
        raise ValueError('Source replay did not cover every native scene command')
    ids=np.broadcast_to(np.arange(len(order)),poses.shape[:2]).copy()
    pack=loc/'logged-candidates.npz'
    if not pack.exists():atomic_file(pack,lambda f:np.savez(f,tokens=tokens,candidate_ids=ids,poses=poses))
    with np.load(pack,allow_pickle=False) as f:
        if not all(np.array_equal(f[k],v) for k,v in {'tokens':tokens,'candidate_ids':ids,'poses':poses}.items()):
            raise ValueError('The packed native source input changed')
    native=loc/'native-v1'
    if not native.exists():
        with TemporaryDirectory(dir=loc) as folder:
            target=Path(folder)/'native'
            subprocess.run([sys.executable,'-Bu','src/score_candidates.py','--protocol','v1','--split','TRAIN',
                            '--input',str(pack),'--workers','16','--batch-size',str(len(order)),
                            '--verify-per-scene','1','--output',str(target)],cwd=TASK,check=True)
            target.rename(native)
    proof=read(native/'complete.json')
    if (proof['input_sha256']!=bind(pack)['sha256'] or proof['scenes']!=N or proof['verified']!=N
            or proof['files_sha256']['metrics.npy']!=bind(native/'metrics.npy')['sha256']
            or not np.array_equal(np.load(native/'tokens.npy',allow_pickle=False),tokens)
            or not np.array_equal(np.load(native/'candidate_ids.npy',allow_pickle=False),ids)):
        raise ValueError('Real TRAIN-native result was not scored on this ordered same action bank')
    real_v1=np.load(native/'metrics.npy',allow_pickle=False)[:,:,proof['metric_names'].index('score')]

    import score_policies as evaluator
    from score_navsim import BINDING,load_cohort

    world=load_cohort(BINDING.read_bytes(),'TRAIN')
    evaluator.initialize(loc,'navhard')
    with ProcessPoolExecutor(max_workers=18,mp_context=multiprocessing.get_context('fork')) as pool:
        result=list(pool.map(source_one,[(t,world[t],p) for t,p in zip(tokens,poses,strict=True)]))
    outcomes=np.stack([r[0] for r in result]); late=np.stack([r[1] for r in result]); counts=[r[2] for r in result]
    file=loc/'reactive.npz'
    atomic_file(file,lambda f:np.savez(f,tokens=tokens,names=order,raw_idm=outcomes,late_position=late,distinct_actions=counts))
    native_pos={k:evaluator.V2_METRICS.index(v) for k,v in [('IDM_noEC','score_no_ec'),('IDM_NC','no_at_fault_collisions'),('IDM_progress','ego_progress')]}
    stats={n:{'v1':float(100*real_v1[:,i].mean()),
              **{k:float(100*outcomes[:,i,j].mean()) for k,j in native_pos.items()},
              'simulated_late_longitudinal_m':float(late[:,i].mean())} for i,n in enumerate(order)}
    unchanged(loc/'accepted.json',{'native_v1':bind(native/'complete.json'),'reactive':bind(file),'observations':N,
              'role':role,'unique_reactive_trajectories':sum(counts),'recordings':len(set(information['population']['sessions'])),
              'predictions':bind(loc/'forecasts.json'),'metrics':stats,'training_candidate_native_entry':bind(Path(__file__))})
    print(role,stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('role',choices=('A','B','C'))
    replay(p.parse_args().role)
