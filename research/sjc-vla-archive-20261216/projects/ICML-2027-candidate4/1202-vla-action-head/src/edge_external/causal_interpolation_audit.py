"""Test the attainable and predictable scalar action family on actual source observations."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from bc_g2_teacher_source import BASE, COUNTS, EXPERT, OUT as CONTIN, PLAN as SOURCE_LOCK, SHIFT, TASK, digest, raw, read, recording, verify, write
from bc_g2_teacher_source_response import ci as paired_response_ci, held_cache, synchronize, traces, world
from causal_interpolation_actor import BC, Components, MAX_ALPHA, ORIGINAL_ALPHA, blend
from bc_modes_actor import distance

OUT=TASK/'runtime/edge-external/causal-interpolation'
PLAN=TASK/'research/edge-causal-interpolation-pilot.md'
BUNDLE=CONTIN/'observations'
TARGET=CONTIN/'targets.npz'
GRID=np.linspace(0,MAX_ALPHA,97,dtype=np.float32)
BASE_INDEX=48


def roster():
    proof=read(SOURCE_LOCK)
    verify(TARGET,proof['teacher_and_recorded_targets'])
    with np.load(TARGET,allow_pickle=False) as d:
        n=sum(COUNTS.values())
        token=d['tokens'][:n]
    clean=read(EXPERT/'source-roster.json')
    offsets=read(SHIFT/'rosters/fit.json')
    from_tune=raw('TUNE','session').astype(str)
    clean_pair={row['token']:recording(row['raw_path']) for row in clean}
    moved_pair={row['moved']['token']:row['recording'] for row in offsets}
    a,b,c=COUNTS.values()
    origins=np.repeat(list(COUNTS),[a,b,c])
    logs=np.concatenate((from_tune,[clean_pair[t] for t in token[a:a+b]],[moved_pair[t] for t in token[a+b:]]))
    if len(logs)!=n or len(set(logs))!=117:
        raise ValueError('The authorized TUNE and TRAIN original families must be reconciled')
    tune=sorted(set(from_tune))
    train=sorted(set(logs)-set(tune))
    rng=np.random.default_rng(271857)
    confirm=set(rng.permutation(tune)[:8])|set(rng.permutation(train)[:21])
    is_hold=np.isin(logs,list(confirm))
    if len(set(logs[is_hold]))!=29 or set(logs[~is_hold])&set(logs[is_hold]):
        raise ValueError('Source fitting and holdout original recording families overlap')
    return token,logs,origins,is_hold


def pack(images,query,aux):
    z=torch.from_numpy(np.array(images)).view(torch.bfloat16)
    q=torch.from_numpy(np.array(query)).view(torch.bfloat16)
    return z,q,torch.from_numpy(np.array(aux))


def curve(hard,reference,target):
    grid=np.broadcast_to(GRID,(len(hard),len(GRID)))
    a=blend(np.broadcast_to(hard[:,None],(len(hard),len(GRID),8,3)),
            np.broadcast_to(reference[:,None],(len(hard),len(GRID),8,3)),grid)
    return distance(a,target[:,None])


def analyze(hard,direct,features,teacher,recorded):
    t=curve(hard,direct,teacher)
    g=curve(hard,direct,recorded)
    return {'hard':hard,'direct':direct,'features':features,'teacher':teacher,'recorded':recorded,
            'teacher_curve':t,'recorded_curve':g,'teacher_best':t.argmin(1),'recorded_best':g.argmin(1)}


def collect(smoke=False):
    OUT.mkdir(exist_ok=True,parents=True)
    tokens,logs,origin,hold=roster()
    source=read(BUNDLE/'complete.json')
    if source['design']!=digest(SOURCE_LOCK) or source['rows']!=2*len(tokens):
        raise ValueError('Wrong actual source feature materialization')
    if not smoke:
        for field,checksum in source['files'].items():
            verify(BUNDLE/f'{field}.npy',checksum)
    torch.set_num_threads(6)
    model=Components()
    indices=np.arange(len(tokens))
    if smoke:
        rng=np.random.default_rng(271858)
        indices=np.asarray(sorted(np.concatenate([rng.choice(np.flatnonzero(origin==name),32,replace=False)
                                                    for name in COUNTS])))
    with np.load(TARGET,allow_pickle=False) as targets:
        bounds={name:targets[name][indices] for name in ('teacher','recorded')}
    z,q,aux=[np.load(BUNDLE/f'{key}.npy',mmap_mode='r',allow_pickle=False) for key in ('z','query','aux')]
    pieces=[]
    for lo in range(0,len(indices),32):
        batch=indices[lo:lo+32]
        pieces.append(model.endpoints(*pack(z[batch],q[batch],aux[batch])))
    hard,direct,features=(np.concatenate([x[i] for x in pieces]) for i in range(3))
    cases=analyze(hard,direct,features,**bounds)
    path=OUT/('engineering.npz' if smoke else 'source-cases.npz')
    with path.with_suffix('.partial').open('wb') as f:
        np.savez(f,**cases,tokens=tokens[indices],recordings=logs[indices],domains=origin[indices],holdout=hold[indices])
    path.with_suffix('.partial').replace(path)
    write(path.with_suffix('.json'),{'source':digest(SOURCE_LOCK),'data':digest(path),'actor':digest(BC),'registered':digest(PLAN),
          'proposed_scope':len(tokens),'observed_scope':len(indices),'fit_source_recordings':len(set(logs[~hold])),
          'locked_source_holdout_recordings':sorted(set(logs[hold])),'fixed_base_alpha':ORIGINAL_ALPHA,
          'alpha_range':[0.,MAX_ALPHA],'actual_grid':GRID.tolist(),'source_role_shared_G2_pretrained':True})
    print(len(indices),path,flush=True)


def load():
    path=OUT/'source-cases.npz'
    identity=read(path.with_suffix('.json'))
    verify(path,identity['data'])
    if identity['registered']!=digest(PLAN) or identity['actor']!=digest(BC):
        raise ValueError('Original policy or source feasibility protocol changed')
    with np.load(path,allow_pickle=False) as w:
        data={k:w[k] for k in w.files}
    return data


def interval(values,groups):
    unique,slot,n=np.unique(groups,return_inverse=True,return_counts=True)
    draw=np.random.default_rng(271859).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=10000)
    sum_v=np.bincount(slot,weights=values)
    return {'mean':float(np.mean(values)),'recordings':len(unique),
            'ci95':np.quantile((draw@sum_v)/(draw@n),[.025,.975]).tolist()}


def feasibility():
    d=load()
    t=d['teacher_curve'];g=d['recorded_curve']
    fitted=~d['holdout'];held=d['holdout']
    choices={n:int(v[fitted].mean(0).argmin()) for n,v in (('teacher',t),('recorded',g))}
    idx=np.arange(len(t))
    estimates={k:{} for k in ('teacher','recorded')}
    for target,curves in (('teacher',t),('recorded',g)):
        own=d[f'{target}_best']
        other=d['recorded_best' if target=='teacher' else 'teacher_best']
        actions={'current_1_3':curves[:,BASE_INDEX],'source_teacher_constant':curves[:,choices['teacher']],
                 'source_recorded_constant':curves[:,choices['recorded']],
                 'teacher_oracle':t[idx,d['teacher_best']] if target=='teacher' else g[idx,d['teacher_best']],
                 'recorded_oracle':g[idx,d['recorded_best']] if target=='recorded' else t[idx,d['recorded_best']]}
        for phase,rows in (('fit',fitted),('held',held)):
            group=d['recordings'][rows]
            phases={}
            for label in ('all',*COUNTS):
                selected=np.ones(rows.sum(),dtype=bool) if label=='all' else d['domains'][rows]==label
                ids=np.flatnonzero(rows)[selected]
                results={name:float(values[ids].mean()) for name,values in actions.items()}
                gain=actions[f'{target}_oracle'][ids]-curves[ids,choices[target]]
                shift=np.linalg.norm((blend(d['hard'][ids],d['direct'][ids],GRID[own[ids]])-
                      blend(d['hard'][ids],d['direct'][ids],GRID[choices[target]]))[...,:2],axis=-1).max(1)
                phases[label]={'rows':len(ids),'native_distance_m':results,
                     'oracle_minus_matching_best_fit_constant':interval(gain,group[selected]),
                     'oracle_alpha_quantiles':np.quantile(GRID[own[ids]],[0,.25,.5,.75,1]).tolist(),
                     'other_target_oracle_model_error_m':float(curves[ids,other[ids]].mean()),
                     'oracle_route_point_shift_gt_10cm':int((shift>.1).sum())}
            estimates[target][phase]=phases
    write(OUT/'source-feasibility.json',{'source_cases':digest(OUT/'source-cases.npz'),'design':digest(PLAN),
         'fit_best_constants':{k:float(GRID[v]) for k,v in choices.items()},'best_constant_grid_indices':choices,
         'joint_theta_bounds':[0,MAX_ALPHA],'candidate_both_scores_frozen_epsilon':.008,
         'oracle_labels':'post-hoc (not deployed) minimum mean position distance plus 1.5 × absolute wrapped heading in actual alpha grid',
         'by_original_recording_split':estimates})
    print({n:{k:v['native_distance_m'] for k,v in x['held'].items()} for n,x in estimates.items()},flush=True)


def source_pairs(role):
    units,data,ids,excluded,receipt,roster_path,accepted=held_cache(role)
    torch.set_num_threads(6)
    actor=Components()
    origin=[]
    for lo in range(0,len(ids),16):
        p=ids[lo:lo+16]
        elements=pack(*(np.asarray(data[k][p]).reshape((2*len(p),*data[k].shape[2:])) for k in ('z','q','aux')))
        origin.append(actor.endpoints(*elements))
    p,r,x=(np.concatenate([part[i] for part in origin]) for i in range(3))
    teacher=np.asarray(data['expert'][ids]).reshape(-1,8,3)
    recorded=np.asarray(data['gt'][ids]).reshape(-1,8,3)
    modeled=analyze(p,r,x,teacher,recorded)
    t,c=traces(units,ids)
    src=read(OUT/'source-feasibility.json')
    arrays={'current_1_3':blend(p,r,ORIGINAL_ALPHA),
            'source_teacher_constant':blend(p,r,src['fit_best_constants']['teacher']),
            'source_recorded_constant':blend(p,r,src['fit_best_constants']['recorded']),
            'teacher_oracle':blend(p,r,GRID[modeled['teacher_best']]),
            'recorded_oracle':blend(p,r,GRID[modeled['recorded_best']])}
    rows={}
    for name,val in arrays.items():
        values={key:[] for key in ('perturbation_to_teacher_m','perturbation_to_recorded_m',
                                    'clean_teacher_ade_m','moved_teacher_ade_m','clean_recorded_ade_m','moved_recorded_ade_m')}
        paths=val.reshape(len(ids),2,8,3)
        native_teacher=teacher.reshape(len(ids),2,8,3)
        for j,i in enumerate(ids):
            native=(c[j]-c[j].min())/1e6
            cursor=native[:,:1]+np.arange(9)/2
            common=native[:,0].max()+np.arange(1,9)/2
            common[-1]=min(common[-1],native[:,-1].min(),cursor[:,-1].min())
            initial=units[i]['initial_states']
            def forward(v):
                return np.stack([synchronize(world(np.vstack((np.zeros((1,3)),v[h])),initial[h]),cursor[h],common) for h in (0,1)])[...,:2]
            p=forward(paths[j]);g=np.stack([synchronize(t[j,h],native[h],common) for h in (0,1)])[...,:2]
            e=forward(native_teacher[j])
            for label,q in (('teacher',e),('recorded',g)):
                gap=np.linalg.norm(p-q,axis=-1).mean(1)
                values[f'clean_{label}_ade_m'].append(float(gap[0]))
                values[f'moved_{label}_ade_m'].append(float(gap[1]))
                values[f'perturbation_to_{label}_m'].append(float(np.linalg.norm((p[1]-p[0])-(q[1]-q[0]),axis=-1).mean()))
        rows[name]={key:np.asarray(value) for key,value in values.items()}
    parent=np.asarray([units[i]['recording'] for i in ids])
    comparisons={f'{k} minus current_1_3':{m:interval(z-rows['current_1_3'][m],parent) for m,z in v.items()}
                 for k,v in rows.items() if k!='current_1_3'}
    path=OUT/f'paired-{role}-features.npz'
    with path.with_suffix('.partial').open('wb') as s:
        np.savez(s,**modeled,parent=parent,case_ids=ids,baseline_coefficients=np.asarray([ORIGINAL_ALPHA]*len(ids)*2))
    path.with_suffix('.partial').replace(path)
    write(OUT/f'paired-{role}.json',{'scope_pairs':len(ids),'recording_families':len(set(parent)),'features':digest(path),
        'actual_features_receipt':digest(receipt),'zero_overlap_or_exclusions':excluded,'roster':digest(roster_path),
        'source_oracles_not_deployed':True,'state_relation':'shared absolute clock and world-coordinate response, source-only geometric agreement',
        'mean_per_arm':{a:{k:float(v.mean()) for k,v in m.items()} for a,m in rows.items()},'pairwise':comparisons})
    print(role,len(ids),comparisons['teacher_oracle minus current_1_3'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('smoke','collect','feasibility','design','confirm'))
    a=p.parse_args().action
    if a in ('smoke','collect'):
        collect(a=='smoke')
    elif a=='feasibility':
        feasibility()
    else:
        source_pairs(a)
