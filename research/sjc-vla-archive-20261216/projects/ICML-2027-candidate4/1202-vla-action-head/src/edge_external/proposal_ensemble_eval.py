"""Register the seed ensemble and evaluate its same-forecast NAVTEST v1/v2 outputs."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from proposal_ensemble_actor import Ensemble, MODES, RULE, SEEDS
from source_clearance_screen import recording_bootstrap

ROOT = TASK/'runtime/edge-external/proposal-ensemble'
LOCK = ROOT/'frozen-policy.json'
NAV = ROOT/'official/TEST'
ACTOR = Path(__file__).with_name('proposal_ensemble_actor.py')
REFERENCE = TASK/'runtime/edge-evening/policies/anchor-bc-mean-joint-a33/hug-entry.json'
BASE = TASK/'runtime/edge-target-explore/anchor-probe'
ALT = TASK/'runtime/edge-local-consensus/seed-robustness'
ORIGINAL = 'bc-mean-joint-a33'
MODES_AND_BASE = (*MODES,'single-proposal-bc-mean-a33')


def lock():
    ROOT.mkdir(exist_ok=True)
    seed_lock = read(ALT/'frozen-policy.json')
    qualified = read(ALT/'TEST/exports.json')
    given = read(REFERENCE)
    source = read(Path(given['weights']))
    verify(Path(given['weights']),given['weights_sha256'])
    verify(Path(given['plugin']),given['plugin_sha256'])
    if source['rule']!=RULE or len(source['reference_weights'])!=3 or qualified['rows']!=12146 or qualified['bound']!=digest(ALT/'frozen-policy.json'):
        raise ValueError('Changed baseline physical reader, three BC references, or verified alternatives')
    for entry in source['reference_weights']:
        verify(TASK/entry['path'],entry['sha256'])
    trained = TASK/'runtime/edge-scale-support/trained/six-components/complete.json'
    primary = read(trained)
    policy_package = read(TASK/'delivery/edge-g2-94-92/policy.json')
    if ((primary['identity']['seed'],primary['identity']['rows'],primary['identity']['method'])!=(SEEDS[0],72075,'six-components')
            or policy_package['weights']['six-components']['sha256']!=primary['weights_sha256']):
        raise ValueError('The deployed six-component scorer is not the documented primary generator')
    first_generator = TASK/'runtime/edge-proposal-transfer/full/trained/sft-g2/winner-271011/weights.pt'
    verify(first_generator,primary['identity']['base_sha256'])
    deps = {str(p.relative_to(TASK)):digest(p) for p in (ACTOR,REFERENCE,Path(given['plugin']),Path(given['weights']),trained,
            ALT/'frozen-policy.json',ALT/'TEST/exports.json',BASE/'NAVTEST/exports.json',BASE/'hug-full-accepted.json',BASE/'WOD/accepted.json')}
    deps[str(first_generator.relative_to(TASK))] = primary['identity']['base_sha256']
    alternative = seed_lock['generators']
    for seed in SEEDS[1:]:
        row = alternative[str(seed)]
        for entry in (row['generator'], row['scorer']):
            path=TASK/entry['path']; verify(path,entry['weights']); verify(path.with_name('complete.json'),entry['receipt'])
            deps[entry['path']]=entry['weights']
        expected=ALT/'TEST'/f's{seed}-ungated.json'
        verify(expected,qualified['files'][f's{seed}-ungated'])
    document = {'seeds':list(SEEDS),'rule':RULE,'reference':{'plugin':str(Path(given['plugin']).relative_to(TASK)),
             'checkpoint':str(Path(given['weights']).relative_to(TASK))},'generators':alternative,'dependencies':deps,
             'primary_score_source':'six-component native and soft calibration of the original generator',
             'alternates_score_sources':{s:d['score_source'] for s,d in alternative.items()},
             'phase':'Diagnostic only, registered before new NAVTEST and WOD readouts','modes':list(MODES)}
    if LOCK.exists():
        old = read(LOCK)
        if {k:v for k,v in old.items() if k!='created_utc'}!=document:
            raise ValueError('Frozen ensemble inputs changed')
    else:
        write(LOCK,{**document,'created_utc':utc()})
    authority = {}
    for mode in MODES:
        home=ROOT/'policies'/mode;home.mkdir(exist_ok=True,parents=True)
        path=home/'policy.json'
        obj={'freeze':str(LOCK.relative_to(TASK)),'freeze_sha256':digest(LOCK),'mode':mode}
        if path.exists() and read(path)!=obj:
            raise ValueError('Frozen ensemble mode changed')
        if not path.exists():
            write(path,obj)
        authority[mode]=digest(path)
    write(ROOT/'policy-authority.json',{'policy_sha256':authority,'same_rule':RULE,'proposal_heads':len(SEEDS),'proposals':64*len(SEEDS),
                                        'shared_bc_references':3,'frozen_actor':digest(ACTOR)})


def smoke(model, x, aux, tokens, reference):
    inputs=(x['z'],x['query'],aux)
    stable, _, _, _ = model.automatic(*inputs)
    independent = model.original(*inputs).numpy()
    same = np.max(np.abs(independent-stable['baseline']))
    prior = np.array([reference[t] for t in tokens])
    old = np.max(np.abs(prior-stable['baseline']))
    current = model.original.model.observations(*inputs)
    values = torch.stack([head(*current) for head in model.original.model.direct],1)
    anchor = model.core.decode(model.core.encode(values).mean(1)).numpy()
    old_method, _ = model.group(current,anchor,RULE)
    res={}
    for j,seed in enumerate(SEEDS[1:],start=1):
        archived=read(ALT/'TEST'/f's{seed}-ungated.json')
        error=float(np.max(np.abs(np.array([archived[t] for t in tokens])-old_method[:,j])))
        res[str(seed)]=error
    if max(same,old,*res.values()) > .00007:
        raise ValueError(f'Frozen BC/alternative source action failed numeric reexecution: {same},{old},{res}')
    ticks={'base':[],'six':[]}
    one=(x['z'][:1],x['query'][:1],aux[:1])
    for label, op in (('base',model.original),('six',model.automatic)):
        op(*one)
        for _ in range(20):
            start=perf_counter(); op(*one); ticks[label].append(1000*(perf_counter()-start))
    write(ROOT/'source-and-head-cost-smoke.json',{'rows':len(tokens),'baseline_serialization_max_error':float(old),
        'baseline_actor_max_error':float(same),'alternate_source_ungated_max_error':res,
        'device':'CPU, cached same G2 feature, batch 1, warm measure',
        'threads':torch.get_num_threads(),'median_ms':{name:float(np.median(v)) for name,v in ticks.items()}})


def export(engineering=False):
    sys.path[:0] = [str(TASK/'src/edge_proposals'),str(TASK/'src/edge_evening'),str(TASK/'src')]
    from full_eval import external_observation

    torch.set_num_threads(6)
    model = Ensemble(LOCK)
    data,aux,bind = external_observation('sft-g2','TEST')
    archived = BASE/'NAVTEST'/(ORIGINAL+'.json')
    verify(archived,read(BASE/'NAVTEST/exports.json')['outputs'][ORIGINAL])
    old=read(archived)
    if len(aux)!=12146 or set(data.tokens.tolist())!=set(old):
        raise ValueError('Different original NAVTEST observation cohort')
    test=np.arange(8)
    smoke(model,data.gather(test),aux[test],data.tokens[test],old)
    if engineering:
        return
    values={k:[] for k in MODES}
    for start in range(0,len(aux),48):
        idx=np.arange(start,min(start+48,len(aux)))
        x=data.gather(idx)
        result,*_=model.automatic(x['z'],x['query'],aux[idx])
        for name in MODES:
            values[name].append(result[name])
    NAV.mkdir(exist_ok=True,parents=True)
    files={}
    all_plans={k:np.concatenate(v) for k,v in values.items()}
    all_plans[MODES_AND_BASE[-1]]=np.array([old[t] for t in data.tokens],dtype=np.float32)
    reference=all_plans[MODES_AND_BASE[-1]]
    changes={}
    for name,poses in all_plans.items():
        if poses.shape!=(12146,8,3) or not np.isfinite(poses).all():
            raise ValueError('Invalid complete NAVTEST forecast')
        path=NAV/(name+'.json'); tmp=path.with_suffix('.pending')
        with tmp.open('w') as handle:
            json.dump(dict(zip(data.tokens.tolist(),poses.tolist(),strict=True)),handle,allow_nan=False,separators=(',',':'))
        tmp.replace(path)
        files[name]=digest(path)
        dx=np.linalg.norm(poses[...,:2]-reference[...,:2],axis=-1).max(axis=1)
        changes[name]={k:int((dx>d).sum()) for k,d in [('over_0_05m',.05),('over_0_25m',.25),('over_0_5m',.5)]}
    write(NAV/'exports.json',{'rows':len(aux),'bound':digest(LOCK),'files':files,'aliases':{k:k for k in files},
         'causal_features':bind,'same_baseline_source':digest(archived),'geometric_changes_vs_original':changes})


def score(protocol):
    sys.path[:0]=[str(TASK/'src/edge_evening'),str(TASK/'src')]
    import official
    official.ROOT=ROOT
    official.score('TEST',protocol)


def pair():
    # Source v1 tabulation omits log IDs. Match checksummed v2 identities by token.
    from source_clearance_full_pair import load
    records={}; scores={}; groups=None
    for proto in ('v2','v1'):
        destination=NAV/('native-'+proto)
        cache={name:load(destination,name)[:2] for name in MODES_AND_BASE}
        old, ref=cache[MODES_AND_BASE[-1]]
        ids=sorted(ref)
        if proto=='v2':
            groups={t:ref[t]['log_name'].rsplit('_',2)[0] for t in ids}
        direction=[groups[t] for t in ids]
        v={}; scores[proto]={}
        for k,(doc,rows) in cache.items():
            if rows.keys()!=ref.keys() or rows.keys()!=groups.keys():
                raise ValueError('Native test row changes within the same prediction cohort')
            diff=np.array([100*(float(rows[t]['score'])-float(ref[t]['score'])) for t in ids])
            if abs(diff.mean()-(doc['value']-old['value']))>1e-8:
                raise ValueError('Different official score and native per-case aggregation')
            v[k]={'absolute':doc['value'],'delta':float(diff.mean()),**recording_bootstrap(diff,direction)}
            scores[proto][k]=doc['value']
        records[proto]=v
    write(NAV/'paired.json',{'scenes':12146,'navtest':records,'geometry':read(NAV/'exports.json')['geometric_changes_vs_original'],
          'qualification':{k:{'A_v1':scores['v1'][k]>=94.,'B_v2':scores['v2'][k]>=92.} for k in MODES},
          'candidate_source':digest(LOCK),'source_versions':{v:digest(NAV/('native-'+v)/'complete.json') for v in ('v1','v2')}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','smoke','export','v1','v2','pair'))
    a=p.parse_args().action
    if a in ('v1','v2'):
        score(a)
    elif a in ('smoke','export'):
        export(a=='smoke')
    elif a=='pair':
        pair()
    else:
        lock()
