"""Export and score the actual unchanged CPU actor for all four training treatments."""

import argparse
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import torch

from bc_g2_teacher_source_response import held_cache, synchronize, traces, world
from causal_interpolation_audit import interval
from executed_readout import ARMS, BC, Actor, averaged
from executed_readout_source import OUT, FROZEN, SEEDS, TASK, batch, digest, read, verify, write
from bc_expand import mapper, array
from anchor_explore import ROOT as ORIGINAL

EVAL=OUT/'official/TEST'
B=OUT/'official/source-B'
BASELINE='initial-three-bc'
HOMES=OUT/'policies'
POLICY=OUT/'frozen-policy.json'
ENTRY=TASK/'src/edge_target_explore/anchor_actor.py'
NAMES=tuple('executed-loss-'+arm for arm in ARMS)


def bind(path):
    return {'path':str(path.relative_to(TASK)),'sha256':digest(path)}


def freeze():
    audit=read(OUT/'trained/complete.json')
    if audit['same_exposures']!=49286 or audit['same_updates']!=1541 or audit['actual_physical_allocation']!=16:
        raise ValueError('Incomplete matched physical training receipt')
    if POLICY.is_file():
        for key,item in read(POLICY)['actors'].items():
            verify(TASK/item['path'],item['sha256'])
        return
    cfg=read(BC)
    models={}
    for name,arm in zip(NAMES,ARMS,strict=True):
        storage=OUT/'trained'/arm
        report_path=storage/'complete.json'
        verify(report_path,audit['four_matched_arms'][arm])
        report=read(report_path)
        refs=[]
        for seed in SEEDS:
            path=storage/f'{seed}.pt'
            verify(path,report['weights'][str(seed)])
            refs.append(bind(path))
        folder=HOMES/name
        folder.mkdir(exist_ok=True,parents=True)
        file=folder/'policy.json'
        write(file,{**cfg,'mode':name,'reference_weights':refs})
        write(folder/'hug-entry.json',{'method':name,'kind':'custom','plugin':str(ENTRY),'plugin_sha256':digest(ENTRY),
              'weights':str(file),'weights_sha256':digest(file)})
        models[name]=bind(file)
    write(POLICY,{'actors':models,'plugin':bind(ENTRY),'training':bind(OUT/'trained/complete.json'),
                  'source_registered':bind(FROZEN),'fixed_existing_deployment_rule':cfg['rule'],'initial':bind(BC)})


class CPUModels:
    def __init__(self):
        freeze()
        locked=read(POLICY)
        self.original=Actor(BC)
        self.all={BASELINE:self.original}
        for name,binding in locked['actors'].items():
            self.all[name]=Actor(TASK/binding['path'])

    @torch.inference_mode()
    def __call__(self,z,q,aux):
        features=self.original.model.observations(z,q,aux)
        poses,confidence=self.original.model.proposals(*features)
        p,c=poses.numpy(),confidence.sigmoid().numpy()
        output={}
        for name,actor in self.all.items():
            # The deployed Actor uses this identical original generator plus the local
            # joint three-head reference and original NumPy reader.
            raw=averaged(actor.core,[member(*features) for member in actor.references]).numpy()
            command=actor.apply(np.concatenate((p,raw[:,None]),axis=1),c,actor.rule)
            output[name]=(command,raw)
        return output


@torch.inference_mode()
def target():
    torch.set_num_threads(8)
    models=CPUModels()
    dataset=mapper('TEST')
    tokens=array('TEST','token').astype(str)
    aux=array('TEST','aux')
    if len(tokens)!=12146 or not np.array_equal(tokens,dataset.tokens.astype(str)):
        raise ValueError('Mismatched official NAVTEST causal data')
    controls_path=ORIGINAL/'NAVTEST/bc-mean-joint-a33.json'
    verify(controls_path,read(controls_path.with_name('exports.json'))['outputs']['bc-mean-joint-a33'])
    previous=read(controls_path)
    names=(BASELINE,*NAMES)
    predicted={k:np.empty((len(tokens),8,3),np.float32) for k in names}
    seen=np.full(len(tokens),False)
    for block in np.unique(dataset.coordinates[:,0]):
        ids=np.flatnonzero(dataset.coordinates[:,0]==block)
        for i in range(0,len(ids),32):
            q=ids[i:i+32]
            visual=dataset.gather(q)
            out=models(visual['z'],visual['query'],torch.from_numpy(aux[q]))
            for name,(traj,_) in out.items():
                predicted[name][q]=traj
            seen[q]=True
    if not seen.all() or any(not np.isfinite(x).all() for x in predicted.values()):
        raise ValueError('Incomplete actual forecasts')
    rep=np.asarray([0,161,1913,4921,10063,12145])
    inp=dataset.gather(rep)
    exact={}
    for name,actor in models.all.items():
        rows=[actor(inp['z'][i:i+1],inp['query'][i:i+1],torch.from_numpy(aux[k:k+1]))[0].numpy()
              for i,k in enumerate(rep)]
        error=float(np.max(np.abs(np.stack(rows)-predicted[name][rep])))
        if error>1e-4:
            raise ValueError(f'{name} differs from actual CPU single-command path by {error}')
        exact[name]=error
    old=np.asarray([previous[t] for t in tokens],np.float32)
    delta=old-predicted[BASELINE]
    delta[...,2]=np.arctan2(np.sin(delta[...,2]),np.cos(delta[...,2]))
    error=float(np.max(np.abs(delta)))
    reference_delta=int((np.max(abs(delta),axis=(1,2))>1e-4).sum())
    EVAL.mkdir(exist_ok=True,parents=True)
    files={}
    for name,value in predicted.items():
        p=EVAL/f'{name}.json'
        write(p,dict(zip(tokens.tolist(),value.tolist(),strict=True)))
        files[name]=digest(p)
    write(EVAL/'exports.json',{'rows':len(tokens),'files':files,'aliases':{k:k for k in files},'bound':digest(POLICY),
        'input_plan':dataset.plan_sha,'actual_online_equivalence':exact,'original_three_bc_worst_abs_m_or_rad':error,
        'original_three_bc_rows_differ_over_0_1mm_or_mrad':reference_delta})
    print(files,exact,flush=True)


def score(protocol):
    import official
    official.ROOT=OUT
    official.score('TEST',protocol)


def dimensions(plan,teacher,logged):
    heading=lambda p,q:float(np.mean(np.abs(np.arctan2(np.sin(p-q),np.cos(p-q)))))
    result={}
    for n,truth in (('teacher',teacher),('recorded',logged)):
        xy=np.linalg.norm(plan[:,:2]-truth[:,:2],axis=1)
        result[f'{n}_ade_0_2s']=float(xy[:4].mean())
        result[f'{n}_ade_2_4s']=float(xy[4:].mean())
        result[f'{n}_heading_rad']=heading(plan[:,2],truth[:,2])
    return result


@torch.inference_mode()
def source():
    torch.set_num_threads(6)
    live=CPUModels()
    rows,cached,picked,overlap,receipt,manifest,_=held_cache('design')
    count=len(picked)
    predicted={k:[] for k in live.all}
    for lo in range(0,count,16):
        ids=picked[lo:lo+16]
        z,q=(torch.from_numpy(np.array(cached[k][ids])).view(torch.bfloat16).flatten(0,1) for k in ('z','q'))
        aux=torch.from_numpy(np.array(cached['aux'][ids])).reshape(-1,24)
        traces_now=live(z,q,aux)
        for arm,val in traces_now.items():
            predicted[arm].append(val)
    moves={arm:{k:np.concatenate([p[j] for p in parts]).reshape(count,2,8,3)
                for j,k in enumerate(('issued','reference'))} for arm,parts in predicted.items()}
    recorded,tl=traces(rows,picked)
    metrics={}
    labels={}
    for name,pred in moves.items():
        per_frame=[]
        leaves={}
        for i,pos in enumerate(picked):
            original=rows[pos]
            measured=(tl[i]-tl[i].min())/1e6
            dx=measured[:,:1]+np.arange(9)/2
            common=measured[:,0].max()+np.arange(1,9)/2
            common[-1]=min(common[-1],dx[:,-1].min(),measured[:,-1].min())
            def mapped(path):
                a=np.concatenate((np.zeros((2,1,3)),path),axis=1)
                return np.stack([synchronize(world(a[k],original['initial_states'][k]),dx[k],common) for k in (0,1)])
            a=mapped(pred['issued'][i]);r=mapped(pred['reference'][i]);expert=mapped(cached['expert'][pos])
            g=np.stack([synchronize(recorded[i,k],measured[k],common) for k in (0,1)])
            res={}
            for ix,side in enumerate(('clean','moved')):
                res.update({f'{side}_{metric}':number for metric,number in dimensions(a[ix],expert[ix],g[ix]).items()})
            for target,v in (('teacher',expert),('recorded',g)):
                res[f'response_to_{target}_m']=float(np.linalg.norm((a[1,:,:2]-a[0,:,:2])-(v[1,:,:2]-v[0,:,:2]),axis=-1).mean())
            res['mean_reference_to_issued_m']=float(np.linalg.norm(r[...,:2]-a[...,:2],axis=-1).mean())
            per_frame.append(res)
            leaves[original['clean']['token']]=pred['issued'][i,0].tolist()
            labels[original['clean']['token']]=original['recording']
        metrics[name]=per_frame
        B.mkdir(exist_ok=True,parents=True)
        write(B/f'{name}-clean.json',leaves)
    grouping=np.asarray([rows[i]['recording'] for i in picked])
    paired={}
    for names in (NAMES[:2],NAMES[2:]):
        left,right=names[1],names[0]
        values={}
        for key in metrics[left][0]:
            diff=np.asarray([x[key]-y[key] for x,y in zip(metrics[left],metrics[right],strict=True)])
            values[key]=interval(diff,grouping)
        paired[f'{left} minus {right}']=values
    actual={name:{k:float(np.mean([row[k] for row in w])) for k in w[0]} for name,w in metrics.items()}
    write(B/'matched-geometry.json',{'source_population':len(picked),'recordings':len(set(grouping)),'exclusions':overlap,
          'native_features':bind(receipt),'frozen_source_roster':bind(manifest),'same_actual_policy':bind(POLICY),'scores':actual,'paired':paired,
          'clean_commands':{name:digest(B/f'{name}-clean.json') for name in moves},'same_clean_recordings':labels})
    print(actual,flush=True)


def source_v1():

    registered=read(B/'matched-geometry.json')
    output=B/'native-clean-v1'
    if not output.is_dir():
        options=[sys.executable,'-Bu','src/score_policies.py','--split','TRAIN','--protocol','v1',
                 '--smoke','--workers','12','--verify-scenes','8','--output',str(output)]
        for name,sha in registered['clean_commands'].items():
            p=B/f'{name}-clean.json'
            verify(p,sha)
            options+=['--predictions',f'{name}={p}']
        subprocess.run(options,cwd=TASK,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True)
    raw=read(output/'complete.json')
    if raw['scenes']!=registered['source_population'] or any(raw['predictions'][k]['sha256']!=v for k,v in registered['clean_commands'].items()):
        raise ValueError('Mismatched official native source clean scene result')
    write(B/'native-clean-v1-verified.json',{'native':bind(output/'complete.json'),'paired_roster':bind(B/'matched-geometry.json'),
          'rows':raw['scenes'],'same_frozen_actors':raw['models'],
          'geometry_note':'Original clean source v1 only. Moved source states have no corresponding native reaction-cache score.'})


def summary():
    files={f:read(EVAL/f'{f}-verified.json') for f in ('v1','v2')}
    score={f:v['scores'] for f,v in files.items()}
    analysis={}
    for proto in ('v1','v2'):
        if files[proto]['export_sha256']!=digest(EVAL/'exports.json') or files[proto]['rows']!=12146:
            raise ValueError('Full official native NAVSIM dataset or command identity differs')
        analysis[proto]={'native_scores':score[proto],'official':bind(EVAL/f'native-{proto}/complete.json'),
            'executed_placement_minus_reference':{label:score[proto][NAMES[i+1]]-score[proto][NAMES[i]]
                                                  for i,label in ((0,'teacher'),(2,'recorded'))}}
    b={name:score['v2'][name]>=92. for name in NAMES}
    write(EVAL/'complete.json',{'same_ACTOR':bind(POLICY),'official_nav':analysis,'B_eligible':b,
          'source_holdout_geometry':bind(B/'matched-geometry.json'),'source_clean_native_v1':bind(B/'native-clean-v1-verified.json'),
          'full_official_Waymo':bind(OUT/'WOD/complete.json')})
    print(score,b,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('export','v1','v2','source','source-v1','summary'))
    op=p.parse_args().operation
    if op in ('v1','v2'):
        score(op)
    else:
        {'export':target,'source':source,'source-v1':source_v1,'summary':summary}[op]()
