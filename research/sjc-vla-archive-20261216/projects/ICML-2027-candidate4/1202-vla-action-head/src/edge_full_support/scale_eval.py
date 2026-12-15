"""Select one two-protocol tradeoff on development recordings and freeze it for deployment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from calibrate import TASK,atomic,model_from_weights,read,sha,write
from scale_fit import ROOT,BASE,AUX,CONTRACT,reference

LAMBDAS=(0.,.5,1.)
PROTOCOLS={'v1':'score','v2':'score_no_ec'}

def weights(m,smoke=False):
    if m=='original':return reference(smoke)
    return ROOT/('engineering' if smoke else 'trained')/m/'weights.pt'

def roster(group):
    info=read(ROOT/'trained'/(group+'-complete.json'));w=info['weights'].copy();w['original']=sha(reference(False))
    if info['contract']!=sha(CONTRACT) or any(sha(weights(m))!=h for m,h in w.items()):raise ValueError('The scored full-A weights changed')
    return w

def out(group,role):return ROOT/'evaluation'/group/role

def name(m,c):return f'{m}-l{round(c*2)}'

def lock(group):
    data=read(out(group,'design')/'freeze.json')
    if data['weights']!=roster(group) or data['contract']!=sha(CONTRACT):raise ValueError('B nomination changed')
    return data

def choice(logits,c):
    y=logits.sigmoid()
    score=y.amin(-1) if c==1 else y.mean(-1)-.5*c*(y[...,0]-y[...,1]).abs()
    return score.argmax(dim=1)

@torch.inference_mode()
def predict(models,rules,z,q,aux):
    latent=[];gen=models['original'];hook=gen.value.register_forward_pre_hook(lambda layer,args:latent.append(args[0]))
    try:poses,prior=gen(z,q,aux)
    finally:hook.remove()
    logits={m:(prior if m=='original' else model.value(latent[0])) for m,model in models.items()}
    return {name(m,c):poses[torch.arange(len(z)),choice(logits[m],c)].numpy() for m,c in rules}

def export(group,role):
    selected=roster(group)
    if role=='design':rules=[(m,c) for m in selected for c in LAMBDAS]
    else:
        freeze=lock(group);keep={'base':{'original','nativeS-softS','native-S','soft-S'},'aux':{'original',*AUX},'teacher':{'original','nativeT-softT'}}[group]|{freeze['b_nominee']}
        rules=[(m,freeze['lambda'][m]) for m in sorted(keep)];selected={m:selected[m] for m,_ in rules}
    models={m:model_from_weights(weights(m),h) for m,h in selected.items()};names=[name(m,c) for m,c in rules];results={key:[] for key in names}
    sys.path.insert(0,str(TASK/'src/edge_proposals'))
    from full_eval import external_observation
    if role=='design':
        from features import bound_train,past_state
        mapped,rows,_,binding=bound_train('sft-g2','design');aux=past_state(rows)
    else:mapped,aux,binding=external_observation('sft-g2',role)
    ts=mapped.tokens.astype(str);expect={'design':6843,'TEST':12146,'NAVHARD':5912}[role]
    if len(set(ts))!=expect or len(ts)!=expect or role=='NAVHARD' and sum(len(t)==17 for t in ts)!=5462:raise ValueError('Benchmark population or full-width identity mismatch')
    for idx in np.array_split(np.arange(len(ts)),(len(ts)+31)//32):
        batch=mapped.gather(idx);p=predict(models,rules,batch['z'],batch['query'],torch.from_numpy(aux[idx]))
        for k,pose in p.items():results[k].append(pose)
    dest=out(group,role);dest.mkdir(parents=True,exist_ok=True);results={k:np.concatenate(v) for k,v in results.items()};files={}
    if role=='design':
        f=dest/'commands.npz';atomic(f,lambda s:np.savez(s,tokens=ts,candidate_ids=np.tile(names,(len(ts),1)),poses=np.stack([results[k] for k in names],1)));files[f.name]=sha(f)
    else:
        for k,data in results.items():
            f=dest/(k+'.json');commands=dict(zip(ts.tolist(),data.tolist(),strict=True));atomic(f,lambda s:s.write(json.dumps(commands,separators=(',',':'),allow_nan=False).encode()));files[f.name]=sha(f)
        atomic(dest/'source-tokens.npy',lambda f:np.save(f,ts))
    write(dest/'exports.json',{'names':names,'rows':len(ts),'files':files,'weights':selected,'binding':binding,'contract':sha(CONTRACT)})

def score(group,role,v,workers):
    dest=out(group,role);ex=read(dest/'exports.json');final=dest/('native-'+v)
    if any(sha(dest/f)!=h for f,h in ex['files'].items()):raise ValueError('Frozen scale commands changed')
    if not (final/'complete.json').exists():
        with TemporaryDirectory(dir=dest,prefix='.native-') as tmp:
            d=Path(tmp)/f'scale-{group}-{role.lower()}-{v}'
            if role=='design':argv=['score_candidates.py','--protocol',v,'--split','TRAIN','--input',str(dest/'commands.npz'),'--batch-size','64','--verify-per-scene','1']
            else:
                argv=['score_policies.py','--protocol',v,'--split',role]
                for n in ex['names']:argv+=['--predictions',f'{n}={dest/(n+".json")}']
            argv[:1]=[sys.executable,'-B',str(TASK/'src'/argv[0])]
            subprocess.run([*argv,'--workers',str(workers),'--output',str(d)],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True);d.rename(final)
    result=read(final/'complete.json')
    if result['scenes']!=ex['rows'] or role!='design' and (not result['full_split_covered'] or set(result['models'])!=set(ex['names']) or role=='NAVHARD' and result['groups']!=225):raise ValueError('Incomplete native split')
    if role!='design':
        freeze=lock(group);write(dest/(v+'-verified.json'),{'scores':result['models'],'models':{m:name(m,c) for m,c in freeze['lambda'].items()},'native_receipt':sha(final/'complete.json'),'freeze':sha(out(group,'design')/'freeze.json')})

def freeze(group):
    dest=out(group,'design');ex=read(dest/'exports.json');w=roster(group);scores={}
    for v,field in PROTOCOLS.items():
        d=dest/('native-'+v);r=read(d/'complete.json');ns=np.load(d/'candidate_ids.npy')[0].tolist()
        if ns!=ex['names'] or r['input_sha256']!=ex['files']['commands.npz'] or sha(d/'metrics.npy')!=r['files_sha256']['metrics.npy'] or r['scenes']!=6843:raise ValueError('Mismatched native B runs')
        values=100*np.load(d/'metrics.npy')[:,:,r['metric_names'].index(field)].mean(0);scores[v]=dict(zip(ns,map(float,values),strict=True))
    def metric(m,c):
        k=name(m,c);return min(scores['v1'][k]-93,scores['v2'][k]-90.7)
    ls={m:max(LAMBDAS,key=lambda c:metric(m,c)) for m in w};win=max(w,key=lambda m:metric(m,ls[m]));write(dest/'freeze.json',{'group':group,'lambda':ls,'b_nominee':win,'weights':w,'contract':sha(CONTRACT),'all_design_scores':scores})

def smoke():
    p=TASK/'runtime/edge_student/priority-pack-v1/release/fit';idx=np.arange(4);z=torch.from_numpy(np.load(p/'z.npy',mmap_mode='r')[idx].copy()).view(torch.bfloat16);q=torch.from_numpy(np.load(p/'query.npy',mmap_mode='r')[idx].copy()).view(torch.bfloat16);aux=torch.from_numpy(np.load(p/'aux.npy',mmap_mode='r')[idx].copy())
    models={m:model_from_weights(weights(m,True)) for m in ('original',*BASE)};rules=[(m,c) for m in models for c in LAMBDAS];result=predict(models,rules,z,q,aux)
    with torch.inference_mode():
        for m,c in rules:
            pose,y=models[m](z,q,aux)
            if not np.array_equal(pose[torch.arange(4),choice(y,c)].numpy(),result[name(m,c)]):raise ArithmeticError('Shared inference differs from deployed model')
    write(ROOT/'engineering/eval-smoke.json',{'true_scenes':4,'identical_single_trajectory_routes':len(rules),'contract':sha(CONTRACT)})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['smoke','export','score','freeze']);p.add_argument('--role',choices=['design','TEST','NAVHARD']);p.add_argument('--group',choices=['base','teacher','aux']);p.add_argument('--protocol',choices=['v1','v2','navhard']);p.add_argument('--workers',type=int,default=35);p.add_argument('--threads',type=int,default=6);a=p.parse_args();torch.set_num_threads(a.threads)
    if a.phase=='smoke':smoke()
    elif a.phase=='export':export(a.group,a.role)
    elif a.phase=='score':score(a.group,a.role,a.protocol,a.workers)
    else:freeze(a.group)
