"""Replay the frozen source sample and count actual same-menu opportunities."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import post_interpolation_enriched as study
from post_interpolation_enriched import ARMS, EPS, K, M, ROLE, ROOT, STRATA
from post_interpolation_enriched import Actor, atomic_file, bind, digest, good_alternative
from post_interpolation_enriched import mapper, ordinary, pooled_inputs, read, reference, shard, unchanged


def homes(smoke):
    return ROOT/('engineering' if smoke else 'A')


def science_lock():
    study.prepare()
    unchanged(ROOT/'replay-frozen.json',{'study':bind(ROOT/'frozen.json'),
             'implementation':bind(Path(__file__)),'same_slot_execution':bind(Path(ordinary.__file__)),
             'native_scorer':bind(ordinary.NATIVE),'fit_minimum':[25,10],'held_minimum':[10,6],
             'source_progress_fraction':.95,'native_metric_absolute_tolerance':1e-6})
    return read(ordinary.BASE),bind(ROOT/'replay-frozen.json')


def source_sample(home,smoke):
    info=read(home/'census.json')
    cache=home/'census.npz'
    if info['npz']!=bind(cache) or info['study']!=bind(ROOT/'frozen.json'):
        raise ValueError('The population census and frozen sample receipt differ')
    with np.load(cache,allow_pickle=False) as raw:
        selected=np.flatnonzero(raw['natural']|raw['stratified'])
        if smoke:
            selected=selected[:4]
        fields={name:raw[name][selected] for name in ('tokens','recordings','source_positions','role','stratum',
                                                     'natural','stratified','weight','source_slot','admitted')}
    return info,selected,fields


def export(smoke):
    base,registration=science_lock()
    home=homes(smoke)
    census,indices,fields=source_sample(home,smoke)
    if len(indices)!=(4 if smoke else census['unique_replay_scenes']):
        raise ValueError('The real replay roster differs from the signed census')
    _,locked,frozen,_,tokens,_=pooled_inputs()
    conf=np.load(study.TASK/locked['prior']['path'],mmap_mode='r',allow_pickle=False)
    torch.set_num_threads(4)
    data,actor=mapper('TRAIN'),Actor(ordinary.BASE)
    anchor=reference(data,actor,fields['source_positions'])
    lookup={k:i for i,k in enumerate(fields['tokens'])}
    poses=np.empty((len(indices),2*K,8,3),np.float32)
    metrics=np.empty((len(indices),K,2,3),np.float64)
    slots=np.empty((len(indices),K),np.int64)
    counts=np.zeros(len(indices),np.int64)
    actions=read(study.TASK/locked['captured_full_actions']['path'])['receipts_sha256']
    pending=set(lookup)
    for no,key in enumerate(sorted(actions)):
        native_tokens=np.load(study.SCALE/key/'native-v1/tokens.npy',allow_pickle=False).astype(str)
        take=np.array([i for i,k in enumerate(native_tokens) if k in pending],dtype=int)
        if not len(take):
            continue
        source,p,q,_=shard(key,no,frozen,locked)
        inside=np.array([lookup[k] for k in source[take]],dtype=int)
        keep,n,raw,original,actual=ordinary.candidates(p[take],conf[indices[inside]],anchor[inside],base['rule'])
        if (not np.array_equal(source[take],tokens[indices[inside]])
                or not np.array_equal(raw,fields['admitted'][inside])
                or np.any((fields['source_slot'][inside]>=0)&(keep[:,0]!=fields['source_slot'][inside]))):
            raise ValueError('Cached proposals, original B selection or frozen source slot order differ')
        poses[inside]=np.concatenate((original,actual[:,::-1]),axis=1)
        metrics[inside]=q[take[:,None],keep]
        slots[inside]=keep
        counts[inside]=n
        pending.difference_update(source[take])
    if pending or np.any(counts<1) or not np.isfinite(poses).all() or not np.isfinite(metrics).all():
        raise ValueError('Some selected scene never received both real actions')
    fields.update(poses=poses,cached_original=metrics,slots=slots,counts=counts,
                  candidate_ids=np.tile(np.arange(2*K),(len(indices),1)))
    path=home/'commands.npz'
    if not path.exists():
        atomic_file(path,lambda f:np.savez_compressed(f,**fields))
    else:
        with np.load(path,allow_pickle=False) as old:
            if set(old.files)!=set(fields) or any(not np.array_equal(old[k],v) for k,v in fields.items()):
                raise ValueError('Existing signed commands differ from the deterministic replay roster')
    valid=np.arange(K)[None]<counts[:,None]
    original,actual=poses[:,:K],poses[:,K:][:,::-1]
    moved=np.linalg.norm((actual-original)[...,:2],axis=-1).max(-1)
    separated=np.linalg.norm((actual-actual[:,:1])[...,:2],axis=-1).max(-1)
    summary={'signed':registration,'commands':bind(path),'census':bind(home/'census.json'),
             'scenes':len(indices),'recordings':len(set(fields['recordings'])),
             'source_roster':data.plan_sha,'baseline_bitwise_equal_to_B':True,
             'valid_same_slot_pairs':int(valid.sum()),'slots_moved_over_half_meter':int((valid&(moved>.5)).sum()),
             'scenes_with_actual_alternative_over_half_meter':int((valid&(separated>.5)).any(1).sum())}
    unchanged(home/'geometry.json',summary)
    print(summary,flush=True)


def replay(protocol,smoke):
    with patch.object(ordinary,'ROOT',ROOT),patch.object(ordinary,'lock',science_lock):
        ordinary.native(protocol,smoke)


def read_scores(home,protocol,commands,smoke):
    folder=home/protocol
    proof=folder/'complete.json'
    official=read(proof)
    scenes=len(commands['tokens'])
    if (official['input_sha256']!=digest(home/'commands.npz') or official['protocol']!=protocol
            or official['scenes']!=scenes or official['verified']!=scenes*(2*K if smoke else 2)
            or any(digest(folder/k)!=h for k,h in official['files_sha256'].items())
            or not np.array_equal(np.load(folder/'tokens.npy',allow_pickle=False),commands['tokens'])
            or not np.array_equal(np.load(folder/'candidate_ids.npy',allow_pickle=False),commands['candidate_ids'])):
        raise ValueError('Native results are incomplete, mismatched or unverified')
    fields=[official['metric_names'].index(k) for k in M]
    values=np.load(folder/'metrics.npy',allow_pickle=False)[...,fields]
    original,actual=values[:,:K],values[:,K:][:,::-1]
    cache=commands['cached_original'][:,:,ARMS.index(protocol)]
    errors=np.abs(original-cache)
    if not np.allclose(original,cache,rtol=0.,atol=1e-6):
        where=np.unravel_index(errors.argmax(),errors.shape)
        raise ValueError(f'Captured original command failed native label parity {protocol}, {M[where[-1]]}: '
                         f'{original[where]} vs {cache[where]}, token {commands["tokens"][where[0]]}')
    return original,actual,{'receipt':bind(proof),'singleton_checks':official['verified'],
                            'singleton_max_abs_error':{m:official['max_error_by_metric'][m] for m in M},
                            'captured_original_max_abs_error':dict(zip(M,errors.max((0,1)).tolist()))}


def outcomes(original,actual,mask):
    safe_orig=(original[...,:2]>=1-EPS).all(-1)
    safe_actual=(actual[...,:2]>=1-EPS).all(-1)
    success=good_alternative(actual,actual[:,:1],mask).any(1)&~safe_actual[:,0]
    false_safe=safe_orig&~safe_actual
    false_reject=~safe_orig&safe_actual
    return {'B_original_failure':(~safe_orig[:,0]),'B_actual_failure':(~safe_actual[:,0]),
            'B_actual_opportunity':success,'B_original_safe_actual_fails':false_safe[:,0],
            'B_original_fails_actual_safe':false_reject[:,0],
            'at_least_one_original_safe_slot_fails_after_execution':(mask&false_safe).any(1),
            'at_least_one_original_unsafe_slot_recovers_after_execution':(mask&false_reject).any(1)}


def report_rows(commands,mask,original,actual,result,rows):
    log=commands['recordings']
    valid=mask&rows[:,None]
    count=int(rows.sum())
    return {'scenes':count,'recordings':len(set(log[rows])),
            'valid_pairs':int(valid.sum()),
            'counts':{key:int((value&rows).sum()) for key,value in result.items()},
            'opportunity_recordings':len(set(log[rows&result['B_actual_opportunity']])),
            'both_safe_original_fails_actual_pairs':int(
                (valid&(original[...,:2]>=1-EPS).all(-1)&(actual[...,:2]<1-EPS).any(-1)).sum()),
            'individual_original_safe_actual_fails_pairs':{metric:int(
                (valid&(original[...,j]>=1-EPS)&(actual[...,j]<1-EPS)).sum()) for j,metric in enumerate(M[:2])},
            'actual_minus_original_B_progress_mean':float(np.mean(actual[rows,0,2]-original[rows,0,2])) if count else None}


def estimate_population(commands,rows,census,results):
    weights=commands['weight']*rows
    population=int(round(weights.sum()))
    if not population:
        return {'original_population':0}
    sampling=commands['stratified']&rows
    if not np.array_equal(weights>0,sampling) or population!=census:
        raise ValueError('The signed stratified sample weights do not cover the full original source population')
    return {'original_population':population,'observed_stratified_scenes':int(sampling.sum()),
            'estimated_counts':{key:float(np.dot(weights,out)) for key,out in results.items()},
            'estimated_rates':{key:float(np.dot(weights,out)/population) for key,out in results.items()}}


def summary(smoke):
    _,reg=science_lock()
    home=homes(smoke)
    geometry=read(home/'geometry.json')
    if geometry['commands']!=bind(home/'commands.npz') or geometry['signed']!=reg:
        raise ValueError('Original before/after scores cannot be joined to unbound commands')
    with np.load(home/'commands.npz',allow_pickle=False) as raw:
        commands={k:raw[k] for k in raw.files if k!='poses'}
    census=read(home/'census.json')
    valid=np.arange(K)[None]<commands['counts'][:,None]
    all_rows=np.ones(len(valid),bool)
    joined,gate_data={},{}
    for protocol in ARMS:
        original,actual,proof=read_scores(home,protocol,commands,smoke)
        result=outcomes(original,actual,valid)
        natural,weighted,by_role,by_stratum={},{},{},{}
        strata_source=census['sampling']
        for i,role in enumerate(ROLE):
            rows=commands['role']==i
            by_role[role]=report_rows(commands,valid,original,actual,result,rows)
            natural[role]=report_rows(commands,valid,original,actual,result,rows&commands['natural'])
            by_stratum[role]={}
            for j,stratum in enumerate(STRATA):
                stats=report_rows(commands,valid,original,actual,result,rows&commands['stratified']&(commands['stratum']==j))
                by_stratum[role][stratum]={**strata_source[role][stratum],**stats}
            if not smoke:
                n=sum(value['original_pool'] for value in strata_source[role].values())
                weighted[role]=estimate_population(commands,rows,n,result)
        observed=report_rows(commands,valid,original,actual,result,all_rows)
        natural['all']=report_rows(commands,valid,original,actual,result,commands['natural'])
        if not smoke:
            weighted['all']=estimate_population(commands,all_rows,census['scenes'],result)
        joined[protocol]={'native':proof,'union_observed':observed,'recording_roles':by_role,
                          'natural_sample':natural,'strata_sample':by_stratum,'design_weighted_population':weighted}
        gate_data[protocol]={key:value.tolist() for key,value in result.items()}
    fit,held=(joined['v2']['recording_roles'][key] for key in ROLE)
    passed=(fit['counts']['B_actual_opportunity']>=25 and fit['opportunity_recordings']>=10
            and held['counts']['B_actual_opportunity']>=10 and held['opportunity_recordings']>=6)
    unchanged(home/'paired-scene-flags.json',{'tokens':commands['tokens'].tolist(),'outcomes':gate_data})
    result={'registered':reg,'census':bind(home/'census.json'),'geometry':bind(home/'geometry.json'),
            'paired_scenes':bind(home/'paired-scene-flags.json'),'replayed_scenes':len(valid),
            'recordings':len(set(commands['recordings'])),'protocols':joined,
            'gate':('ENGINEERING_ONLY' if smoke else 'CONTINUE_MATCHED_LABEL_TRAINING' if passed
                    else 'STOP_INSUFFICIENT_FULL_A_NATIVE_OPPORTUNITY'),
            'weighting':'N_h/n_h by mutually exclusive fit/held stratum; excludes natural-only draws from population estimates'}
    unchanged(home/'enriched-accepted.json',result)
    print(result['gate'],result['replayed_scenes'],{k:v['union_observed'] for k,v in joined.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','export','v1','v2','summarize'))
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    if args.phase in ARMS:
        replay(args.phase,args.smoke)
    elif args.phase=='prepare':
        science_lock()
    else:
        {'export':export,'summarize':summary}[args.phase](args.smoke)
