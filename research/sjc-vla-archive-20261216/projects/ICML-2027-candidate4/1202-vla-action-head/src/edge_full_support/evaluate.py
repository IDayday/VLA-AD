"""Deploy one calibrated G2 action policy across internal and independent native protocols."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from calibrate import (CONTRACT, EXTERNAL, METHODS, OLD, PANEL, ROOT, SEEDS, TASK, atomic, capture_path,
                       checkpoint, model_from_weights, read, sha, write)

EVAL=ROOT/'evaluation'; LOCK=ROOT/'design/freeze.json'; NATIVE={'v1':'score','v2':'score_no_ec'}


def grid():
    p=ROOT/'trained/complete.json';r=read(p)
    if r['contract']!=sha(CONTRACT) or set(r['weights'])!={f'{m}-{s}' for m in ('original',*METHODS) for s in SEEDS}:
        raise ValueError('Incomplete frozen full calibration grid')
    return r['weights']


def locked():
    r=read(LOCK)
    if (r['method']!='native-soft-mix' or r['grid_sha256']!=sha(ROOT/'trained/complete.json') or r['design_sha256']!=sha(EVAL/'design/summary.json')
        or r['weights']!=grid() or r['contract_sha256']!=sha(CONTRACT)):
        raise ValueError('Different internally frozen G2 evaluation family')
    return r


def selected(poses,logits):
    slots=logits.sigmoid().mean(-1).argmax(dim=1)
    return poses[torch.arange(len(poses)),slots]


@torch.inference_mode()
def panel(role):
    if role=='confirm':locked()
    state=grid(); tokens=np.asarray(read(PANEL/(role+'.json')));dest=EVAL/role;dest.mkdir(parents=True,exist_ok=True)
    names=[]; plans=[]
    for s in SEEDS:
        folder=capture_path(role,s);cap=read(folder/'complete.json')
        if (cap['role']!=role or cap['weights_sha256']!=state[f'original-{s}'] or cap['actions_sha256']!=sha(folder/'actions.npz')
            or cap['latent_sha256']!=sha(folder/'latent.npy') or cap['logits_sha256']!=sha(folder/'original-logits.npy')):
            raise ValueError('Frozen panel and full generator mismatch')
        with np.load(folder/'actions.npz') as z:
            if not np.array_equal(z['tokens'].astype(str),tokens):raise ValueError('Wrong source recording group')
            poses=torch.from_numpy(z['poses'])
        x=torch.from_numpy(np.load(folder/'latent.npy',mmap_mode='c'));original=torch.from_numpy(np.load(folder/'original-logits.npy'))
        for m in ('original',*METHODS):
            name=f'{m}-{s}';head=model_from_weights(checkpoint(s,m),state[name]).value
            logits=torch.cat([head(chunk) for chunk in x.split(32)])
            if m=='original' and not torch.equal(selected(poses,logits),selected(poses,original)):
                raise ValueError('Panel original action differs from the captured forward')
            names.append(name);plans.append(selected(poses,logits).numpy())
    file=dest/'commands.npz'
    atomic(file,lambda f:np.savez(f,tokens=tokens,candidate_ids=np.tile(names,(len(tokens),1)),poses=np.stack(plans,1)))
    write(dest/'commands.json',{'role':role,'rows':len(tokens),'names':names,'sha256':sha(file),'weights':state,'contract':sha(CONTRACT)})


def score_panel(role,v,workers):
    dest=EVAL/role;cmd=dest/'commands.npz';out=dest/v;proof=read(dest/'commands.json')
    if proof['sha256']!=sha(cmd):raise ValueError('Frozen panel commands changed')
    if (out/'complete.json').is_file():
        if read(out/'complete.json')['input_sha256']!=proof['sha256']:raise ValueError('Changed existing native panel')
        return
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with TemporaryDirectory(dir=dest,prefix='.score-') as scratch:
        s=Path(scratch)/'result';subprocess.run([sys.executable,'-B',str(TASK/'src/score_candidates.py'),'--protocol',v,'--split','TRAIN','--input',str(cmd),'--output',str(s),'--workers',str(workers),'--batch-size','64','--verify-per-scene','1'],env=environment,check=True);s.rename(out)


def panel_summary(role):
    if role=='confirm':locked()
    dest=EVAL/role;cmd=read(dest/'commands.json');tokens=np.array(read(PANEL/(role+'.json')))
    base=TASK/'runtime/corpus-raw/TRAIN';lookup=dict(zip(np.load(base/'token.npy').astype(str),np.load(base/'session.npy').astype(str),strict=True))
    groups,ix,count=np.unique([lookup[t] for t in tokens],return_inverse=True,return_counts=True);draw=np.random.default_rng(271024).integers(len(groups),size=(10000,len(groups)))
    result={}
    for v,field in NATIVE.items():
        native=dest/v;r=read(native/'complete.json');ids=np.load(native/'candidate_ids.npy')[0].tolist();ts=np.load(native/'tokens.npy')
        if r['input_sha256']!=cmd['sha256'] or cmd['sha256']!=sha(dest/'commands.npz') or sha(native/'metrics.npy')!=r['files_sha256']['metrics.npy'] or not np.array_equal(ts,tokens) or ids!=cmd['names']:raise ValueError('Changed full recalibration panel returns')
        matrix=100*np.load(native/'metrics.npy')[:,:,r['metric_names'].index(field)].astype(np.float64)
        means={m:np.mean([matrix[:,ids.index(f'{m}-{s}')] for s in SEEDS],0) for m in ('original',*METHODS)}
        contrasts={}
        for other in ('original','teacher-native-soft-mix','soft-teacher','native-student'):
            diff=means['native-soft-mix']-means[other];totals=np.bincount(ix,weights=diff,minlength=len(groups));ci=np.quantile(totals[draw].sum(1)/count[draw].sum(1),[.025,.975]);contrasts[other]={'difference_pp':float(diff.mean()),'ci95':ci.tolist()}
        result[v]={'scores':{m:float(x.mean()) for m,x in means.items()},'individual_seeds':{name:float(matrix[:,i].mean()) for i,name in enumerate(ids)},'primary_minus':contrasts,'native_receipt':sha(native/'complete.json')}
    write(dest/'summary.json',{'status':'COMPLETE_FULL_SUPPORT_PANEL','role':role,'rows':len(tokens),'recordings':len(groups),'protocols':result,'contract':sha(CONTRACT)})
    if role=='design':
        write(LOCK,{'method':'native-soft-mix','seed':SEEDS[0],'report_all_seeds':SEEDS,'weights':grid(),'grid_sha256':sha(ROOT/'trained/complete.json'),
                    'design_sha256':sha(dest/'summary.json'),'contract_sha256':sha(CONTRACT)})


@torch.inference_mode()
def inference_for_batch(generators,critics,z,query,aux):
    result={}
    for seed,model in generators.items():
        feature=[];hook=model.value.register_forward_pre_hook(lambda mod,args:feature.append(args[0]))
        try:poses,original=model(z,query,aux)
        finally:hook.remove()
        for method in EXTERNAL:
            logits=original if method=='original' else critics[(seed,method)](feature[0])
            result[f'{method}-{seed}']=selected(poses,logits).numpy()
    return result


def official_exports(split):
    lock=locked()
    sys.path.insert(0,str(TASK/'src/edge_proposals'))
    from full_eval import external_observation
    mapped,aux,evidence=external_observation('sft-g2',split)
    expected=12146 if split=='TEST' else 5912
    if len(mapped.tokens)!=expected or len(set(mapped.tokens))!=expected:raise ValueError('Incomplete official split')
    if split=='NAVHARD' and int(np.sum(np.char.str_len(mapped.tokens.astype(str))==17))!=5462:raise ValueError('Lost NavHard synthetic identities')
    dest=EVAL/split;dest.mkdir(parents=True,exist_ok=True);generators={};critics={}
    for seed in SEEDS:
        generators[seed]=model_from_weights(checkpoint(seed,'original'),lock['weights'][f'original-{seed}'])
        for m in EXTERNAL[1:]:critics[seed,m]=model_from_weights(checkpoint(seed,m),lock['weights'][f'{m}-{seed}']).value
    named={f'{m}-{s}':[] for m in EXTERNAL for s in SEEDS}
    for start in range(0,expected,32):
        rows=np.arange(start,min(start+32,expected));obs=mapped.gather(rows);actions=inference_for_batch(generators,critics,obs['z'],obs['query'],torch.from_numpy(aux[rows]))
        for name,poses in actions.items():named[name].append(poses)
    files={}
    for name,chunks in named.items():
        data=np.concatenate(chunks);file=dest/(name+'.json')
        if data.shape!=(expected,8,3) or not np.isfinite(data).all():raise ValueError('Incomplete native policy outputs')
        payload=dict(zip(mapped.tokens.tolist(),data.tolist(),strict=True))
        atomic(file,lambda f: f.write(json.dumps(payload,separators=(',',':'),allow_nan=False).encode()));files[name]=sha(file)
    write(dest/'exports.json',{'split':split,'n':expected,'predictions':files,'binding':evidence,'weights':lock['weights'],'selection':sha(LOCK)})


def official_score(split,v,workers):
    dest=EVAL/split;ex=read(dest/'exports.json');out=dest/('official-'+v)
    if ex['selection']!=sha(LOCK) or any(sha(dest/(n+'.json'))!=h for n,h in ex['predictions'].items()):raise ValueError('Changed frozen benchmark predictions')
    if not (out/'complete.json').is_file():
        with TemporaryDirectory(dir=dest,prefix='.official-') as tmp:
            folder=Path(tmp)/'native';argv=[sys.executable,'-B',str(TASK/'src/score_policies.py'),'--protocol',v,'--split',split,'--workers',str(workers),'--output',str(folder)]
            for n in ex['predictions']:argv+=['--predictions',f'{n}={dest/(n+".json")}']
            subprocess.run(argv,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'),check=True);folder.rename(out)
    rec=read(out/'complete.json')
    if (rec['protocol']!=v or rec['split']!=split or not rec['full_split_covered'] or rec['scenes']!=ex['n'] or set(rec['models'])!=set(ex['predictions'])
        or (split=='NAVHARD' and rec['groups']!=225) or any(rec['predictions'][n]['sha256']!=h for n,h in ex['predictions'].items())):raise ValueError('Incomplete official calibrated Edge score')
    write(dest/(v+'-verified.json'),{'protocol':v,'split':split,'rows':ex['n'],'scores':rec['models'],'native_receipt':sha(out/'complete.json'),
            'primary_checkpoints':{str(s):ex['weights'][f'native-soft-mix-{s}'] for s in SEEDS},'representative':f'native-soft-mix-{SEEDS[0]}'})


def smoke():
    b='release';s=SEEDS[0];base=TASK/'runtime/edge_student/priority-pack-v1'/b/'fit';ts=np.load(base/'token.npy').astype(str)
    lookup={t:i for i,t in enumerate(ts)};rows=[lookup[t] for t in read(PANEL/'fit.json')[:8]]
    z=torch.from_numpy(np.load(base/'z.npy',mmap_mode='r')[rows].copy()).view(torch.bfloat16)
    q=torch.from_numpy(np.load(base/'query.npy',mmap_mode='r')[rows].copy()).view(torch.bfloat16)
    aux=torch.from_numpy(np.load(base/'aux.npy',mmap_mode='r')[rows].copy());files={'original':OLD/'pilot-grid/release'/f'winner-{s}'/'weights.pt'}
    files.update({m:ROOT/'engineering'/m/'weights.pt' for m in EXTERNAL[1:]});models={m:model_from_weights(pj) for m,pj in files.items()}
    output=inference_for_batch({s:models['original']},{(s,m):models[m].value for m in EXTERNAL[1:]},z,q,aux)
    with torch.inference_mode():
        for m,model in models.items():
            poses,logit=model(z,q,aux)
            if not np.array_equal(output[f'{m}-{s}'],selected(poses,logit).numpy()):raise ArithmeticError('Packed official inference failed standalone full-checkpoint equality')
    write(ROOT/'engineering/inference.json',{'rows':len(rows),'methods':list(models),'full_checkpoint_route_bitwise':True,'contract':sha(CONTRACT)})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['smoke','panel','score','summary','export','official']);p.add_argument('--role',choices=['design','confirm']);p.add_argument('--split',choices=['TEST','NAVHARD']);p.add_argument('--protocol',choices=['v1','v2','navhard']);p.add_argument('--workers',type=int,default=32);p.add_argument('--threads',type=int,default=4);a=p.parse_args();torch.set_num_threads(a.threads)
    if a.phase=='smoke':smoke()
    elif a.phase=='panel':panel(a.role)
    elif a.phase=='score':score_panel(a.role,a.protocol,a.workers)
    elif a.phase=='summary':panel_summary(a.role)
    elif a.phase=='export':official_exports(a.split)
    else:official_score(a.split,a.protocol,a.workers)
