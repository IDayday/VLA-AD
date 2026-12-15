"""Small source-native pilot and conditional target check for six DrivoR anchored proposals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from ab_cpu_exact_replay import COMPLETE as EXACT_AB
from anchor_explore import OLD, TASK, digest, read, unchanged
from bc_expand import array, atomic_file, bind, mapper
from ensemble_hug import ACTOR, ENTRY
from ensemble_navhard_exact import LOCK as B
import navhard_a_search as earlier
from navhard_six_drivor_actor import DrivoRCommittee


ROOT=OLD/'navhard-six-drivor'
PLAN=TASK/'research/edge-navhard-six-drivor.md'
SOURCE=TASK/'runtime/edge-reactive-choice/freeze.json'
LOCK=ROOT/'frozen.json'
SELECT=ROOT/'source-chosen.json'
BASE='six-hard-mean'
ROLES=('A','B','C')
N=256
COMBINATIONS={f'{c}-{a}':{'column':kind,'epsilon':e,'alpha':alpha}
              for c,kind,e in (('v1-e25','v1',.0025),('joint-e40','joint',.004),('joint-e80','joint',.008))
              for a,alpha in (('a00',0.),('a17',1/6),('a33',1/3))}


def prepare():
    policy=Path(read(ENTRY)['weights'])
    code=Path(__file__).with_name('readout.py')
    declared=read(SOURCE)['membership']
    subset={r:{k:declared[r][k][:N] for k in ('tokens','sessions')} for r in ROLES}
    if any(len(set(x['tokens']))!=N for x in subset.values()) or any(
        set(subset[a]['sessions']) & set(subset[b]['sessions']) for i,a in enumerate(ROLES) for b in ROLES[:i]):
        raise ValueError('Invalid original match of independent source pilot recordings')
    assets={'ensemble_config':bind(policy),'ensemble_actor':bind(ACTOR),'readout':bind(code)}
    unchanged(LOCK,{'contract':bind(PLAN),'program':bind(Path(__file__)),'native_source_program':bind(Path(__file__).with_name('navhard_six_drivor_source_native.py')),'original_source':bind(SOURCE),
                   'prior_A_candidates':bind(earlier.LOCK),'original_B':bind(B),'assets':assets,'source_roles':subset,
                   'rules':COMBINATIONS,'unchanged_BC_control':BASE,'target_data_for_source_selection':False,
                   'old_full_navhard':read(earlier.LOCK)['old_full_navhard']})
    for n,r in COMBINATIONS.items():
        unchanged(ROOT/'policies'/f'{n}.json',{'name':n,'source':assets,'rule':r})
    return read(LOCK)


def authorize():
    frozen=prepare()
    prior=read(earlier.ROOT/'accepted.json')
    if prior['frozen']!=frozen['prior_A_candidates']:
        raise ValueError('Prior A family did not complete fresh native v1 and NavHard together')
    proceed=prior['selected_for_A'] is None
    row={'action':'source_replay' if proceed else 'keep_prior_accepted_A','previous':bind(earlier.ROOT/'accepted.json'),
         'prior_A_if_passed':prior['selected_for_A'],'plan':bind(LOCK)}
    unchanged(ROOT/'condition.json',row)
    return proceed


def evaluate_batch(task):
    role,ids,cols=task
    torch.set_num_threads(1)
    frozen=read(LOCK)
    if role in ROLES:
        m=mapper('TRAIN')
        aux=array('TRAIN','aux')
    else:
        m,_,aux=earlier.inputs(role)
    actor=DrivoRCommittee(frozen['assets'])
    rules={n:frozen['rules'][n] for n in cols}
    names=[*cols,*([BASE] if role in ROLES else [])]
    plans={n:np.empty((len(ids),8,3),dtype=np.float32) for n in names}
    for start in range(0,len(ids),32):
        batch=ids[start:start+32]
        observed=m.gather(batch)
        z,q,state=observed['z'],observed['query'],torch.from_numpy(aux[batch])
        for i in range(len(batch)):
            candidate=actor(z[i:i+1],q[i:i+1],state[i:i+1],rules,bc_control=role in ROLES)
            for k,pose in candidate.items():plans[k][start+i]=pose[0]
    return plans


def gathered(role, token_order, rules):
    if role in ROLES:
        model=mapper('TRAIN')
        all_tokens=array('TRAIN','token').astype(str)
    else:
        model,all_tokens,_=earlier.inputs(role)
    lookup={t:i for i,t in enumerate(all_tokens)}
    ids=np.asarray([lookup[t] for t in token_order],dtype=np.int64)
    subgroups=[(role,ids[chunk],rules) for chunk in np.array_split(np.argsort(model.coordinates[ids,0]),10)]
    with ProcessPoolExecutor(max_workers=10,mp_context=multiprocessing.get_context('spawn')) as pool:
        chunks=list(pool.map(evaluate_batch,subgroups))
    order=np.argsort(np.concatenate([np.argsort(model.coordinates[ids,0])[lo] for lo in np.array_split(np.arange(len(ids)),10)]))
    forecasts={n:np.concatenate([p[n] for p in chunks],axis=0)[order] for n in chunks[0]}
    if any(p.shape!=(len(ids),8,3) or not np.isfinite(p).all() for p in forecasts.values()):
        raise ValueError('Missing complete physically executable predictions')
    return forecasts


def source_export(role):
    if not authorize():return
    populations=read(LOCK)['source_roles'][role]
    ids=populations['tokens']
    outcomes=gathered(role,ids,list(COMBINATIONS))
    loc=ROOT/'source'/role
    file=loc/'commands.npz'
    atomic_file(file,lambda fp:np.savez(fp,**outcomes))
    unchanged(loc/'tokens.json',{'tokens':ids})
    for n,p in outcomes.items():
        unchanged(loc/(n+'.json'),dict(zip(ids,p.tolist(),strict=True)))
    unchanged(loc/'forecasts.json',{'commands':bind(file),'frames':len(ids),'tokens':bind(loc/'tokens.json'),
              'population':populations,'settings':bind(LOCK),'policy_names':list(outcomes)})


def source_replay(role):
    if not authorize():
        return
    subprocess.run([sys.executable,'-Bu',str(Path(__file__).with_name('navhard_six_drivor_source_native.py')),
                    role],cwd=TASK,check=True)


def source_choice():
    if not authorize():return
    paths={a:ROOT/'source'/a/'accepted.json' for a in ROLES}
    table={a:read(p) for a,p in paths.items()}
    if any(t['observations']!=N for t in table.values()):raise ValueError('Incomplete A/B/C source evidence')
    def avg(prefix):return float(np.mean([v['IDM_noEC'] for k,v in table['B']['metrics'].items() if k.startswith(prefix)]))
    assessed={p:avg(p) for p in ('joint-e40','joint-e80')}
    take=max(assessed, key=assessed.get)
    commands=[k for k in COMBINATIONS if k.startswith('v1-') or k.startswith(take)]
    unchanged(SELECT,{'source_receipts':{a:bind(z) for a,z in paths.items()},'chosen_by_B_IDM':assessed,'joint_prefix':take,
                      'no_target_scores_used_for_joint_epsilon':True,'target_arms':commands,'source_role_metrics':table})
    print(take,assessed,flush=True)


def target_export(role):
    if not authorize():return
    selected=read(SELECT)['target_arms']
    _,tokens,_=earlier.inputs(role)
    prediction=gathered(role,tokens,selected)
    prior=read(earlier.ROOT/role/'exports.json')['unique'][earlier.LEADER]
    local=ROOT/role
    members={earlier.LEADER:prior}
    for n,x in prediction.items():
        out=local/(n+'.json')
        unchanged(out,dict(zip(tokens.tolist(),x.tolist(),strict=True)))
        members[n]=bind(out)
    unchanged(local/'exports.json',{'registration':bind(LOCK),'source_selected':bind(SELECT),'rows':len(tokens),
                                     'unique':members,'aliases':{k:k for k in members}})


def target(action,role):
    if not authorize():return
    with patch.multiple(earlier,ROOT=ROOT,LOCK=LOCK):
        earlier.evaluate(role) if action=='score' else earlier.report()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','source-export','source-replay','source-choice','target-export','score','report'))
    p.add_argument('--role',choices=(*ROLES,*earlier.KEYS))
    a=p.parse_args()
    if a.phase in ('score','report'):target(a.phase,a.role)
    elif a.phase in ('prepare','source-choice'):{'prepare':prepare,'source-choice':source_choice}[a.phase]()
    else:{'source-export':source_export,'source-replay':source_replay,'target-export':target_export}[a.phase](a.role)
