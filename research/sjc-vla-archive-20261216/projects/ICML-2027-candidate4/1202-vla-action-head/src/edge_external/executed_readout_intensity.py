"""Bind and score fixed interpolation strengths on the matched four-arm experiment."""

import argparse
from pathlib import Path

import numpy as np
import torch

from bc_g2_teacher_source_response import held_cache
from causal_interpolation_audit import interval
from executed_readout import Actor, averaged, choose, legal
from executed_readout_evaluation import BC, EVAL as PRIOR_NAV, ENTRY, OUT as PRIOR, POLICY as PRIOR_POLICIES, TASK, bind
from bc_expand import mapper, array
from gtrs_teacher_source import digest, read, verify, write

OUT=TASK/'runtime/edge-external/executed-readout-intensity'
PLAN=TASK/'research/edge-external-executed-readout-intensity.md'
LOCK=OUT/'frozen-policy.json'
HOME=OUT/'policies'
NAV=OUT/'official/TEST'
COEFFICIENTS={'t125':1/8,'t250':1/4,'t500':1/2}
TARGETS=('teacher','recorded')
SEEDS=(270991,270992,270993)
CONTROLS=tuple(f'executed-loss-{g}-{p}' for g in TARGETS for p in ('reference','executed'))
NAMES=tuple(f'executed-loss-{g}-{t}' for g in TARGETS for t in COEFFICIENTS)


def freeze():
    OUT.mkdir(exist_ok=True,parents=True)
    if LOCK.is_file():
        frozen=read(LOCK)
        for sig in frozen['definitions'].values():
            verify(TASK/sig['path'],sig['sha256'])
        return frozen
    prior=read(PRIOR_POLICIES)
    source=read(PRIOR/'trained/complete.json')
    if source['same_exposures']!=49286 or source['same_updates']!=1541:
        raise ValueError('The four actual paired readout ends are required')
    actor=Actor(BC)
    learned={k for k,_ in actor.references[0].named_parameters()}
    fixed=dict(actor.references[0].named_buffers())
    controls=prior['actors']
    definitions={n:controls[n] for n in CONTROLS}
    config=read(BC)
    for label in TARGETS:
        a,b=(read(TASK/controls[f'executed-loss-{label}-{p}']['path']) for p in ('reference','executed'))
        if any(a[key]!=b[key] or a[key]!=config[key] for key in ('rule','programs')):
            raise ValueError('The endpoints must share the fixed generator, score columns, eligibility and one-third reader')
        for suffix,t in COEFFICIENTS.items():
            method=f'executed-loss-{label}-{suffix}'
            folder=HOME/method
            folder.mkdir(exist_ok=True,parents=True)
            combined=[]
            for seed,left,right in zip(SEEDS,a['reference_weights'],b['reference_weights'],strict=True):
                states=[]
                for node in (left,right):
                    path=TASK/node['path']
                    if path.name!=f'{seed}.pt':
                        raise ValueError('References were not paired by original member seed')
                    verify(path,node['sha256'])
                    states.append(torch.load(path,map_location='cpu',weights_only=True))
                x,y=states
                if set(x)!=set(y) or set(x)!=(learned|set(fixed)):
                    raise ValueError('Endpoint state dict parameter schema changed')
                state={}
                for k,m in x.items():
                    n=y[k]
                    if m.dtype!=n.dtype or m.shape!=n.shape:
                        raise ValueError(f'Incompatible same-seed endpoint tensor {k}')
                    if k in learned:
                        if not (m.is_floating_point() and torch.isfinite(m).all() and torch.isfinite(n).all()):
                            raise ValueError(f'Invalid learned tensor {k}')
                        state[k]=torch.lerp(m,n,t)
                    else:
                        if not (torch.equal(m,n) and torch.equal(m,fixed[k])):
                            raise ValueError(f'Endpoint altered original non-learned tensor {k}')
                        state[k]=m
                p=folder/f'{seed}.pt'
                tmp=p.with_suffix('.partial')
                torch.save(state,tmp)
                tmp.replace(p)
                combined.append(bind(p))
            path=folder/'policy.json'
            write(path,{**config,'mode':method,'reference_weights':combined,
                        'matched_training_endpoints':{k:controls[k] for k in (f'executed-loss-{label}-reference',
                                                                          f'executed-loss-{label}-executed')},
                        'fixed_parameter_interpolation':t})
            write(folder/'hug-entry.json',{'method':method,'kind':'custom','plugin':str(ENTRY),'plugin_sha256':digest(ENTRY),
                                          'weights':str(path),'weights_sha256':digest(path)})
            definitions[method]=bind(path)
    value={'definitions':definitions,'fixed_coefficients':COEFFICIENTS,'capacity_changing':False,
           'source_plan':bind(PLAN),'prior_four_arm_weights':bind(PRIOR_POLICIES),'original_actor':bind(BC),
           'runtime_rule':config['rule'],'deployed_program':bind(ENTRY),
           'frozen_nonparameter_buffer_fields':sorted(fixed),'matched_member_ids':list(SEEDS)}
    write(LOCK,value)
    return value


class CPUModels:
    def __init__(self,names):
        lock=freeze()
        self.actors={m:Actor(TASK/lock['definitions'][m]['path']) for m in names}
        self.original=next(iter(self.actors.values()))

    @torch.inference_mode()
    def __call__(self,z,query,aux):
        features=self.original.model.observations(z,query,aux)
        positions,confidence=self.original.model.proposals(*features)
        p,c=positions.numpy(),confidence.sigmoid().numpy()
        eligible,tie=legal(c)
        values={}
        for method,actor in self.actors.items():
            r=averaged(actor.core,[seed(*features) for seed in actor.references]).numpy()
            own=actor.apply(np.concatenate((p,r[:,None]),axis=1),c,actor.rule)
            slots=choose(p,eligible,tie,r)
            values[method]=(own,r,slots)
        return values


@torch.inference_mode()
def source(role):
    torch.set_num_threads(7)
    engine=CPUModels((*CONTROLS,*NAMES))
    original,data,ids,exclusions,cache,roster,_=held_cache(role)
    outcomes={n:[] for n in engine.actors}
    for step in range(0,len(ids),16):
        selected=ids[step:step+16]
        z,q=(torch.from_numpy(np.asarray(data[k][selected])).view(torch.bfloat16).flatten(0,1) for k in ('z','q'))
        aux=torch.from_numpy(np.asarray(data['aux'][selected])).reshape(-1,24)
        valid=engine(z,q,aux)
        for name,triplet in valid.items():
            outcomes[name].append(triplet)
    values={name:[np.concatenate([first[i] for first in series]) for i in range(3)] for name,series in outcomes.items()}
    teacher=np.asarray(data['expert'][ids]).reshape(-1,8,3)
    recorded=np.asarray(data['gt'][ids]).reshape(-1,8,3)
    groups=np.asarray([original[i]['recording'] for i in ids])
    paired={}
    for name,measured in values.items():
        base=f'executed-loss-{"teacher" if "-teacher-" in name else "recorded"}-reference'
        end=values[base]
        view={}
        for scope,sl in (('clean',slice(0,None,2)),('moved',slice(1,None,2))):
            a,r,idx=(x[sl] for x in measured)
            a0,r0,i0=(x[sl] for x in end)
            y={}
            for label,x in (('teacher',teacher[sl]),('recorded',recorded[sl])):
                actual=np.linalg.norm((a-x)[...,:2],axis=-1).mean(1)
                old=np.linalg.norm((a0-x)[...,:2],axis=-1).mean(1)
                y[label]={'native_actual_plan_ADE':float(actual.mean()),'paired_vs_reference_loss_control':interval(actual-old,groups)}
            delt=np.linalg.norm((a-a0)[...,:2],axis=-1)
            view[scope]={'same_scenes':len(a),'candidate_slot_changes':int(np.sum(idx!=i0)),
               'reference_shift_mean_m':float(np.linalg.norm((r-r0)[...,:2],axis=-1).mean()),
               'emitted_plan_shift_mean_m':float(delt.mean()),'emitted_shift_at_least_one_point_gt_5cm':int((delt.max(1)>.05).sum()),
               'difference_between_reference_and_actual_plan_m':float(np.linalg.norm((r-a)[...,:2],axis=-1).mean()),'distances':y}
        paired[name]=view
    write(OUT/f'source-{role}.json',{'source_pairs':len(ids),'recording_groups':len(set(groups)),'no_train_overlap':exclusions,
         'source_label_and_causal_feature':bind(cache),'frozen_actors':bind(LOCK),'roster':bind(roster),'scores':paired})
    print(role,len(ids),flush=True)


@torch.inference_mode()
def export():
    torch.set_num_threads(9)
    engine=CPUModels((*CONTROLS,*NAMES))
    source=mapper('TEST')
    tokens=array('TEST','token').astype(str)
    aux=array('TEST','aux')
    if len(tokens)!=12146 or not np.array_equal(tokens,source.tokens.astype(str)):
        raise ValueError('Wrong full native deployment input roster')
    old=read(PRIOR_NAV/'exports.json')
    paths={}
    references=tuple(k for k in CONTROLS if k.endswith('reference'))
    for arm in CONTROLS:
        item=PRIOR_NAV/f'{arm}.json'
        verify(item,old['files'][arm])
        paths[arm]=read(item)
    current={n:np.full((len(tokens),8,3),np.nan,np.float32) for n in NAMES}
    probe=np.asarray([0,161,1913,4921,10063,12145])
    data=source.gather(probe)
    x=engine(data['z'],data['query'],torch.from_numpy(aux[probe]))
    check={}
    for method in CONTROLS:
        old_sample=np.asarray([paths[method][tokens[i]] for i in probe])
        max_delta=float(np.max(abs(x[method][0]-old_sample)))
        if max_delta>1e-4:
            raise ValueError(f'Actually loaded CPU endpoint {method} differs by {max_delta}')
        check[method]=max_delta
    candidates=CPUModels(NAMES)
    for block in np.unique(source.coordinates[:,0]):
        ids=np.flatnonzero(source.coordinates[:,0]==block)
        for off in range(0,len(ids),32):
            pick=ids[off:off+32]
            features=source.gather(pick)
            actual=candidates(features['z'],features['query'],torch.from_numpy(aux[pick]))
            for name in NAMES:
                current[name][pick]=actual[name][0]
    NAV.mkdir(exist_ok=True,parents=True)
    predictions={}
    for name,t in {**current,**{k:np.asarray([paths[k][s] for s in tokens],np.float32) for k in references}}.items():
        if not np.isfinite(t).all():
            raise ValueError(f'Partial real NAVTEST forecasts for {name}')
        forecast=NAV/f'{name}.json'
        write(forecast,dict(zip(tokens.tolist(),t.tolist(),strict=True)))
        predictions[name]=digest(forecast)
    validated={}
    for name in NAMES:
        model=candidates.actors[name]
        t=np.stack([model(data['z'][j:j+1],data['query'][j:j+1],torch.from_numpy(aux[k:k+1]))[0].numpy()
                    for j,k in enumerate(probe)])
        delta=float(np.max(np.abs(t-current[name][probe])))
        if delta>1e-4:
            raise ValueError(f'Actual same CPU deployed actor {name} differs by {delta}')
        validated[name]=delta
    write(NAV/'exports.json',{'rows':len(tokens),'bound':digest(LOCK),'files':predictions,'aliases':{k:k for k in predictions},
          'causal_real_feature_plan':source.plan_sha,'true_endpoint_cpu_return_validation':check,'true_candidate_actor_cpu_validation':validated,
          'executed_endpoints_preaccepted_native':{k:old['files'][k] for k in CONTROLS if k.endswith('executed')}})
    print(predictions,check,validated,flush=True)


def score(version):
    import official
    official.ROOT=OUT
    official.score('TEST',version)


def report():
    import pandas as pd

    prior={v:read(PRIOR_NAV/f'{v}-verified.json')['scores'] for v in ('v1','v2')}
    proc={v:read(NAV/f'{v}-verified.json') for v in ('v1','v2')}
    wod_path=OUT/'WOD/complete.json'
    prior_pairs=read(PRIOR_NAV/'matched-training-placement.json')['native_pairwise']
    results={}
    v2=read(NAV/'native-v2/complete.json')
    k=next(iter(v2['models']))
    example=pd.read_csv(NAV/f'native-v2/{k}/per-scene.csv.gz',dtype={'token':str}).set_index('token').sort_index()
    groups=example.log_name.str.rsplit('_',n=2).str[0]
    for v,data in proc.items():
        if data['rows']!=12146 or data['export_sha256']!=digest(NAV/'exports.json'):
            raise ValueError('Wrong official native scores')
        p=NAV/f'native-{v}'
        n=read(p/'complete.json')
        score_pairs={}
        endpoint_arms={}
        for label in TARGETS:
            old=f'executed-loss-{label}-reference'
            reference=p/old/'per-scene.csv.gz'
            verify(reference,n['models'][old]['files_sha256'][reference.name])
            y=pd.read_csv(reference,dtype={'token':str}).set_index('token').sort_index()
            if abs(data['scores'][old]-prior[v][old])>1e-8:
                raise ValueError('The recertified native reference endpoint changed')
            score_pairs[old]={'rows':len(y),'score_delta_pp':interval(np.zeros(len(y)),groups.to_numpy())}
            for s in COEFFICIENTS:
                new=f'executed-loss-{label}-{s}'
                x=pd.read_csv(p/new/'per-scene.csv.gz',dtype={'token':str}).set_index('token').sort_index()
                verify(p/new/'per-scene.csv.gz',n['models'][new]['files_sha256']['per-scene.csv.gz'])
                if not x.index.equals(y.index) or not x.index.equals(example.index):
                    raise ValueError('Wrong paired original metadata')
                score_pairs[new]={'rows':len(x),'score_delta_pp':interval((x.score-y.score).to_numpy()*100,groups.to_numpy()),
                    'native_submetric_delta_pp':{k:100*float((x[k]-y[k]).mean()) for k in
                    ('drivable_area_compliance','no_at_fault_collisions','ego_progress') if k in x}}
            endpoint=f'executed-loss-{label}-executed'
            score_pairs[endpoint]={'rows':prior_pairs[v][label]['rows'],
              'score_delta_pp':prior_pairs[v][label]['same_label_issued_minus_reference'],
              'native_submetric_delta_pp':prior_pairs[v][label]['native_submetric_delta_pp']}
            for k in ('reference','executed'):
                endpoint=f'executed-loss-{label}-{k}'
                endpoint_arms[endpoint]=prior[v][endpoint]
        results[v]={'scores':data['scores'],'prior_exact_endpoints':endpoint_arms,'native_per_recording_vs_reference':score_pairs}
    ready={name:results['v2']['scores'][name]>=92. for name in NAMES}
    write(NAV/'complete.json',{'six_new_native_actors':ready,'NAVSIM':results,'identical_frozen_actors':bind(LOCK),
          'source_B':bind(OUT/'source-design.json'),'source_C':bind(OUT/'source-confirm.json'),
          'native_WOD_479':bind(wod_path),'prior_verified_endpoints':bind(PRIOR_NAV/'matched-training-placement.json')})
    print(ready,{v:d['scores'] for v,d in results.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','design','confirm','export','v1','v2','report'))
    a=p.parse_args().action
    if a in ('design','confirm'):
        source(a)
    elif a in ('v1','v2'):
        score(a)
    else:
        {'freeze':freeze,'export':export,'report':report}[a]()
