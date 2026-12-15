"""Pair complete RR, RE, ER, EE forecasts and separate physical selection from pullback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from bc_g2_teacher_source_response import held_cache
from causal_interpolation_audit import interval
from executed_readout import Actor, ALPHA, BC, choose, legal
from executed_readout_cross_actor import actor_from, joined, load_policy, reference
from executed_readout_cross_spec import ARMS, CELLS, CONTROLS, CROSS, ENTRY, LABELS, LOCK, NAV, PRIOR, ROOT, TASK, WOD, effects
from gtrs_teacher_source import digest, read, verify, write
from bc_expand import mapper, array

RULE_PATH = TASK/'research/edge-reference-selection-correction.md'


def bind(path):
    return {'path':str(path.relative_to(TASK)),'sha256':digest(path)}


def freeze():
    ROOT.mkdir(exist_ok=True,parents=True)
    endpoints = read(PRIOR/'frozen-policy.json')['actors']
    policies = {}
    for label in LABELS:
        first,second = (endpoints[f'executed-loss-{label}-{where}'] for where in ('reference','executed'))
        a,b = (read(TASK/x['path']) for x in (first,second))
        if any(a[k]!=b[k] for k in ('programs','rule')):
            raise ValueError('Matched endpoints changed immutable non-reference readout or weights')
        table = {'R':first,'E':second}
        for cell in CELLS:
            name = f'cross-{label}-{cell.lower()}'
            folder = ROOT/'policies'/name
            folder.mkdir(exist_ok=True,parents=True)
            signature = {'mode':name,'selection':table[cell[0]],'pullback':table[cell[1]]}
            path = folder/'policy.json'
            if path.exists() and read(path)!=signature:
                raise ValueError('Changed fixed branch identity after freezing')
            if not path.exists():
                write(path, signature)
            policies[name] = bind(path)
            entry = {'method':name,'kind':'custom','plugin':str(ENTRY),'plugin_sha256':digest(ENTRY),
                     'weights':str(path),'weights_sha256':digest(path)}
            if not (folder/'hug-entry.json').exists():
                write(folder/'hug-entry.json',entry)
    lock = {'actors':policies,'rule_plan':bind(RULE_PATH),'prior_true_weights':bind(PRIOR/'frozen-policy.json'),
            'deploy_program':bind(ENTRY),'joint_epsilon':.008,'pullback_alpha':ALPHA,'new_reference_capacity_per_actor':0,
            'computed_reference_members':{'diagonal':3,'cross':6},'same_proposal_forward_per_prediction':1}
    if LOCK.exists() and read(LOCK)!=lock:
        raise ValueError('The replacement-factor study was already sealed')
    if not LOCK.exists():
        write(LOCK,lock)


class Models:
    def __init__(self):
        lock=read(LOCK)
        self.models={}
        for label in LABELS:
            key=f'cross-{label}-re'
            sig=lock['actors'][key]
            verify(TASK/sig['path'],sig['sha256'])
            cfg=read(TASK/sig['path'])
            self.models[label]={k:actor_from(cfg[role]) for k,role in (('R','selection'),('E','pullback'))}
        self.menu=self.models['teacher']['R']

    @torch.inference_mode()
    def __call__(self, z, q, aux):
        feat=self.menu.model.observations(z,q,aux)
        poses,score=self.menu.model.proposals(*feat)
        p,s=poses.numpy(),score.sigmoid().numpy()
        elig,tie=legal(s)
        output={}
        for label,models in self.models.items():
            refs={k:reference(model,feat) for k,model in models.items()}
            slots={k:choose(p,elig,tie,r) for k,r in refs.items()}
            plans={k:p[np.arange(len(p)),i] for k,i in slots.items()}
            for cell in CELLS:
                ref=refs[cell[1]]
                picked=plans[cell[0]]
                blend=joined(picked,ref)
                if cell in ('RR','EE'):
                    # The same original NumPy PPU-service actor defines both diagonal controls.
                    actor=models[cell[0]]
                    actual=actor.apply(np.concatenate((p,ref[:,None]),axis=1),s,actor.rule)
                    chosen=actor.apply(np.concatenate((p,ref[:,None]),axis=1),s,{**actor.rule,'alpha':0.})
                    if not np.array_equal(blend,actual) or not np.array_equal(picked,chosen):
                        raise ValueError('A diagonal changed its original hard slot or actual SE(2) command')
                output[f'cross-{label}-{cell.lower()}']=(blend, picked, ref, slots[cell[0]])
        return output


@torch.inference_mode()
def source():
    torch.set_num_threads(7)
    models=Models()
    bench= {}
    for role in ('design','confirm'):
        original,data,ids,exclusions,cache,roster,_=held_cache(role)
        rows = {n:[] for n in ARMS}
        for offset in range(0,len(ids),16):
            part=ids[offset:offset+16]
            z,q=(torch.from_numpy(np.asarray(data[k][part])).view(torch.bfloat16).flatten(0,1) for k in ('z','q'))
            aux=torch.from_numpy(np.asarray(data['aux'][part])).reshape(-1,24)
            sample=models(z,q,aux)
            for name,outputs in sample.items():
                rows[name].append(outputs)
        actions={n:[np.concatenate([part[i] for part in values]) for i in range(4)] for n,values in rows.items()}
        targets={name:np.asarray(data[key][ids]).reshape(-1,8,3)[...,:2].astype(np.float64)
                 for name,key in (('teacher','expert'),('recorded','gt'))}
        recordings=np.asarray([original[i]['recording'] for i in ids])
        groups={}
        for label in LABELS:
            by_cell={cell:actions[f'cross-{label}-{cell.lower()}'] for cell in CELLS}
            a0,p0,r0,i0=by_cell['RR']
            a1,p1,r1,i1=by_cell['EE']
            a0,p0,r0,a1,p1,r1=(v[...,:2].astype(np.float64) for v in (a0,p0,r0,a1,p1,r1))
            dp,dr=(1-ALPHA)*(p1-p0),ALPHA*(r1-r0)
            residual=np.abs((a1-a0)-dp-dr)
            if residual.max()>1e-5:
                raise ValueError('The actual recorded command does not satisfy the planar change identity')
            switched=i0!=i1
            y=targets[label]
            sel=((a0+a1-2*y)*dp).sum(-1)
            pull=((a0+a1-2*y)*dr).sum(-1)
            actual=((a1-y)**2-(a0-y)**2).sum(-1)
            sqerror=np.abs(actual-sel-pull).max()
            if sqerror>1e-3:
                raise ValueError('The source decomposition does not close for actual emitted plans')
            values={}
            slotmetric={}
            for scope,qty in (('clean',slice(0,None,2)),('moved',slice(1,None,2))):
                switch=switched[qty]
                slotmetric[scope]={'changed':int(switch.sum()),'unchanged':int((~switch).sum())}
                levels={}
                for key,mask in (('unchanged_slot',~switch),('changed_slot',switch)):
                    per={}
                    if mask.sum()==0:
                        continue
                    for band,tt in (('early_0_to_2s',slice(0,4)),('late_2_to_4s',slice(4,8))):
                        ratio=(1-ALPHA)/ALPHA
                        yi=y[qty][mask,tt]
                        anchor=p0[qty][mask,tt]
                        old_ref,new_ref=r0[qty][mask,tt],r1[qty][mask,tt]
                        first=a0[qty][mask,tt]
                        target_extended=yi+ratio*(yi-anchor)
                        arrow=yi-anchor
                        change=new_ref-old_ref
                        directed=(change*arrow).sum(-1)/np.maximum(1e-6,np.linalg.norm(arrow,axis=-1))
                        plan_differences={cell:np.linalg.norm(steps[0][qty][mask,tt,:2]-yi,axis=-1).mean(1)
                                          for cell,steps in by_cell.items()}
                        per[band]={'MSE_delta_m2':{k:interval(x[qty][mask,tt].mean(1),recordings[mask])
                                  for k,x in (('selection',sel),('pullback',pull),('actual',actual))},
                                  'ADE_factorial_m':{k:interval(v,recordings[mask]) for k,v in effects(plan_differences).items()},
                                  'observed_reference_shift_m':float(np.linalg.norm(change,axis=-1).mean()),
                                  'reference_shift_toward_fixed_p_extrapolation_m':float(directed.mean()),
                                  'mean_delta_error_to_fixed_p_optimum_m':float(
                                      (np.linalg.norm(new_ref-target_extended,axis=-1)-np.linalg.norm(old_ref-target_extended,axis=-1)).mean()),
                                  'original_reference_to_true_plan_m':float(np.linalg.norm(old_ref-yi,axis=-1).mean()),
                                  'original_actual_plan_to_true_plan_m':float(np.linalg.norm(first-yi,axis=-1).mean()),
                                  'frames':int(mask.sum())}
                    levels[key]=per
                values[scope]=levels
            groups[label]={'slot_counts':slotmetric,'by_scope':values,'planar_closure_max_m':float(residual.max()),
                           'error_decomposition_closure_max_m2':float(sqerror)}
        write(ROOT/f'source-{role}.json',{'pairs':len(ids),'recordings':len(set(recordings)),
          'causal_raw_capture':bind(cache),'roster':bind(roster),'training_exclusions':exclusions,'matched_conditions':groups})
        z,q,aux=z[:1],q[:1],aux[:1]
    overhead={}
    torch.set_num_threads(1)
    for name in ('cross-teacher-rr','cross-teacher-re'):
        module=load_policy(ROOT/'policies'/name/'policy.json')
        for _ in range(4):
            module(z,q,aux)
        samples=[]
        for _ in range(25):
            t=perf_counter()
            module(z,q,aux)
            samples.append((perf_counter()-t)*1e3)
        overhead[name]={'median_ms':float(np.median(samples)), 'p90_ms':float(np.quantile(samples,.9))}
    write(ROOT/'head-cost.json',{'CPU_threads':1,'batch':1,'same_true_captured_observation':True,
         'excludes_unchanged_VLM':True,'endpoints':overhead,'selection_and_pullback_both_loaded':True})


def inputs():
    dataset=mapper('TEST')
    seq=array('TEST','token').astype(str)
    aux=np.array(array('TEST','aux'),copy=True)
    if len(seq)!=12146 or aux.shape!=(len(seq),24) or not np.array_equal(seq,dataset.tokens.astype(str)):
        raise ValueError('Changed exact full NAVTEST population')
    return dataset,seq,aux


def replay_worker(indices):
    torch.set_num_threads(1)
    dataset,_,aux=inputs()
    features=dataset.gather(indices)
    engines=Models()
    values={k:[] for k in ARMS}
    for i,n in enumerate(indices):
        x=engines(features['z'][i:i+1],features['query'][i:i+1],torch.from_numpy(aux[n:n+1]))
        for k,record in x.items():
            values[k].append(record[0][0])
    return indices,{k:np.stack(v) for k,v in values.items()}


def export(smoke=False):
    dataset,seq,aux=inputs()
    indices=np.arange(48 if smoke else len(seq))
    trial=dataset.gather(indices[:6])
    torch.set_num_threads(1)
    exact=Models()
    checks={}
    for name in ARMS:
        actor=load_policy(ROOT/'policies'/name/'policy.json')
        err=0.
        for i,n in enumerate(indices[:6]):
            z,q,state=trial['z'][i:i+1],trial['query'][i:i+1],torch.from_numpy(aux[n:n+1])
            predicted=actor(z,q,state)[0].numpy()
            outcome=exact(z,q,state)[name][0][0]
            err=max(err,float(np.abs(predicted-outcome).max()))
        checks[name]=err
    if any(value!=0 for value in checks.values()):
        raise ValueError(f'Exact singleton exported actor differs from the deployment plugin: {checks}')
    if smoke:
        print(checks,flush=True)
        return
    with ProcessPoolExecutor(max_workers=10,mp_context=multiprocessing.get_context('spawn')) as pool:
        blocks=list(pool.map(replay_worker,np.array_split(indices,10)))
    results={k:np.empty((len(seq),8,3),np.float32) for k in ARMS}
    for ids,found in blocks:
        for name,pred in found.items():
            results[name][ids]=pred
    prior=PRIOR/'official/TEST'
    lock=read(prior/'exports.json')
    diag={}
    todo=list(CROSS)
    for current,earlier in CONTROLS.items():
        old_file=prior/f'{earlier}.json'
        verify(old_file,lock['files'][earlier])
        raw=read(old_file)
        old=np.asarray([raw[t] for t in seq],np.float32)
        diff=results[current]-old
        diff[...,2]=np.arctan2(np.sin(diff[...,2]),np.cos(diff[...,2]))
        peak=np.abs(diff).max(axis=(1,2))
        dist=np.linalg.norm(diff[...,:2],axis=-1).max(1)
        materially_different=bool((peak>1e-4).any())
        if materially_different:
            todo.append(current)
        diag[current]={'prior_prediction':bind(old_file),'changed_reference_0_1mm_or_mrad':int((peak>1e-4).sum()),
                 'xy_changed_over_1cm':int((dist>.01).sum()),'max_abs_m_or_rad':float(peak.max()),
                 'rescore_exact_singleton':materially_different}
    NAV.mkdir(exist_ok=True,parents=True)
    files={}
    for name,forecast in results.items():
        path=NAV/f'{name}.json'
        if not np.isfinite(forecast).all():
            raise ValueError('Partial exact deployed NAVTEST export')
        write(path,dict(zip(seq.tolist(),forecast.tolist(),strict=True)))
        if name in todo:
            files[name]=digest(path)
    write(NAV/'exports.json',{'bound':digest(LOCK),'files':files,'aliases':{k:k for k in files},'rows':len(seq),
           'whole_actual_policy':bind(ENTRY),'real_input':dataset.plan_sha,'batch1_num_threads':1,
           'original_actual_diagonal_same_input_validation':diag,'actual_cpu_individual_plugin_max_abs':checks})
    print(diag,checks,flush=True)


def score(proto):
    import official

    official.ROOT=ROOT
    official.score('TEST',proto)


def report():
    from source_clearance_full_pair import load

    ex=read(NAV/'exports.json')
    outcomes={}
    tracks=None
    for protocol in ('v2','v1'):
        cells={}; authority={}
        for name in ARMS:
            if name in ex['files']:
                parent=NAV
                k=name
            else:
                parent=PRIOR/'official/TEST'
                k=CONTROLS[name]
            p=parent/f'native-{protocol}'
            x,y,_=load(p,k)
            authority[name]=bind(p/'complete.json')
            cells[name]=(x['value'],y)
        known=next(iter(cells.values()))[1]
        ids=sorted(known)
        if tracks is None:
            tracks=np.asarray([known[t]['log_name'].rsplit('_',2)[0] for t in ids])
        table={}
        for label in LABELS:
            box={cell:cells[f'cross-{label}-{cell.lower()}'] for cell in CELLS}
            scores={k:s for k,(s,_) in box.items()}
            for _,r in box.values():
                if sorted(r)!=ids:
                    raise ValueError('Original evaluator materialized changed population')
            physical={k:100*np.asarray([float(rows[t]['score']) for t in ids]) for k,(_,rows) in box.items()}
            paired={}
            raw=effects(scores)
            for effect,values in effects(physical).items():
                if abs(float(values.mean())-raw[effect])>1e-8:
                    raise ValueError('Native scores do not aggregate to factorial differences')
                paired[effect]=interval(values,tracks)
            table[label]={'scores':scores,'by_recording_paired_effects':paired}
        outcomes[protocol]={'factorial_tables':table,'official_rows':authority}
    current=outcomes['v2']['factorial_tables']
    ready={f'cross-{label}-{k.lower()}':current[label]['scores'][k]>=92. for label in LABELS for k in ('RE','ER')}
    write(NAV/'cross-complete.json',{'NAVSIM':outcomes,'same_actor_B_qualification':ready,'source_B':bind(ROOT/'source-design.json'),
            'source_C':bind(ROOT/'source-confirm.json'),'head_only_cost':bind(ROOT/'head-cost.json'),
            'same_actual_B_WOD':bind(WOD/'complete.json'),'locked_policy':bind(LOCK)})
    print(ready,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','source','smoke','export','v1','v2','report'))
    k=cli.parse_args().mode
    {'freeze':freeze,'source':source,'smoke':lambda:export(True),'export':export,
     'v1':lambda:score('v1'),'v2':lambda:score('v2'),'report':report}[k]()
