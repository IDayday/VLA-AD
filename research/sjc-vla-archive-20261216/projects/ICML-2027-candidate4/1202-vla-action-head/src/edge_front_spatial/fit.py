"""Fit same-capacity child-feature and parent-copy heads on the exact paired source roster."""

import argparse
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from hashlib import sha256
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from capture import EXPERT, HEAD_SEEDS, N_FIT, N_HELD, POLICY, ROOT, TASK, atomic, bind, digest, prepare, read, stable


DESIGN=TASK/'research/edge-front-spatial-head-design.md'
ARMS=('parent-copy','true-child')
BATCH=32
ROUNDS=256
SPEED=10.
PAIR_SEED=271957


def scope(smoke):
    return ROOT/('engineering' if smoke else 'formal')


def freeze():
    prepare()
    payload={'scope':bind(DESIGN),'implementation':bind(Path(__file__)),'capture_claim':bind(ROOT/'roster.json'),
             'same_initial_seeds':list(HEAD_SEEDS),'width':64,'updates':ROUNDS,'batch':BATCH,
             'near_current_dynamic_any_body_distance_m':SPEED,'main_relative_ADE_reduction':.03,
             'max_4s_ADE_regression_m':.005,'source_union_only':True}
    stable(ROOT/'head-design.json',payload)
    return bind(ROOT/'head-design.json')


traffic_engine=None


def assignment():
    for sub in (TASK/'src/edge_target_explore',TASK/'src'):
        sys.path.insert(0,str(sub))
    from anchor_actor import Actor
    from score_candidates import CandidateScorer
    import score_navsim as native
    return Actor,CandidateScorer,native


def current_traffic_distance(case):
    import shapely
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES

    cache=traffic_engine.get_cache(case)
    ego=cache.ego_state.car_footprint.oriented_box.geometry
    logged=cache.observation.detections_tracks[0].tracked_objects.tracked_objects
    boxes=[a.box.geometry for a in logged if a.tracked_object_type in AGENT_TYPES and not a.box.geometry.intersects(ego)]
    return float(np.min(shapely.distance(ego,boxes))) if boxes else np.inf


def pack(smoke):
    global traffic_engine
    contract=freeze()
    home=scope(smoke)
    rec=read(home/'capture-complete.json')
    source=read(ROOT/'roster.json')
    if rec['registration']!=bind(ROOT/'roster.json') or rec['world']!=(1 if smoke else 16):
        raise ValueError('Only the audited fresh fine/coarse common-hidden captures can train')
    arrays={}
    for info in rec['shards']:
        path=TASK/info['capture']['path']
        if info['capture']!=bind(path):
            raise ValueError('Corrupt candidate tiles from real VLM capture')
        with np.load(path,allow_pickle=False) as f:
            for k in f.files:
                arrays.setdefault(k,[]).append(f[k])
    rows=np.concatenate(arrays.pop('row'))
    permutation=np.argsort(rows)
    rows=rows[permutation]
    packed={k:np.concatenate(items)[permutation] for k,items in arrays.items()}
    roster=[source['rows'][i] for i in rows]
    if packed['token'].tolist()!=[r['token'] for r in roster] or (not smoke and not np.array_equal(rows,np.arange(N_FIT+N_HELD))):
        raise ValueError('A learned head needs the exact same native camera coordinates and source token')
    target_idx=np.asarray([r['teacher_row'] for r in roster])
    with np.load(TASK/source['known_expert']['path'],allow_pickle=False) as z:
        target=z['poses'][target_idx,0]
    with np.load(TASK/source['expert_state']['path'],allow_pickle=False) as z:
        aux=z['aux'][target_idx]
    model_class,score_engine,native=assignment()
    model=model_class(POLICY)
    torch.set_num_threads(4)
    existing_z=np.load(EXPERT/'features/z.npy',allow_pickle=False,mmap_mode='r')
    existing_q=np.load(EXPERT/'features/query.npy',allow_pickle=False,mmap_mode='r')
    out=[]
    aux=np.asarray(aux,np.float32)
    max_error=0.
    for start in range(0,len(rows),BATCH):
        ii=slice(start,start+BATCH)
        zz=existing_z[target_idx[ii]]
        q=packed['query'][ii]
        if not np.array_equal(q,existing_q[target_idx[ii]]):
            raise ValueError('New hidden-state query differs from the original frozen feature')
        obs=(torch.from_numpy(zz),torch.from_numpy(q),torch.from_numpy(aux[ii]))
        pred=model(*obs).numpy()
        if smoke:
            single=np.stack([model(*(v[j:j+1] for v in obs)).numpy()[0] for j in range(len(zz))])
            max_error=max(max_error,float(np.max(np.abs(pred-single))))
            if max_error>5e-5:
                raise ValueError('Original B live one-frame and offline batch commands differ')
        out.append(pred)
    data=native.load_cohort(native.BINDING.read_bytes(),'TRAIN')
    traffic_engine=score_engine(2,home/'front-spatial-source-traffic')
    physical=[data[t] for t in packed['token']]
    if smoke:
        distances=np.asarray(list(map(current_traffic_distance,physical)))
    else:
        with ProcessPoolExecutor(10,mp_context=multiprocessing.get_context('fork')) as workers:
            distances=np.array(list(workers.map(current_traffic_distance,physical,chunksize=8)))
    packed.update(original_B=np.concatenate(out),teacher=target,history=aux,role=np.array([r['role'] for r in roster]),
                  recordings=np.array([r['recording'] for r in roster]),near=distances<=SPEED)
    path=home/'data.npz'
    if not path.exists():
        atomic(path,lambda f:np.savez(f,**packed))
    else:
        with np.load(path,allow_pickle=False) as old:
            if any(not np.array_equal(old[k],v) for k,v in packed.items()):
                raise ValueError('Packed already frozen native source supervision differs on retry')
    stable(home/'data-complete.json',{'data':bind(path),'registration':contract,'source':bind(home/'capture-complete.json'),
           'rows':len(rows),'original_B_batch_single_max_error_engineering':max_error if smoke else None,
           'near':{k:int((packed['near']&(packed['role']==k)).sum()) for k in ('fit','held')}})
    print('Packed real actions, same B and same teachers',len(rows),max_error,flush=True)


def sine_wrap(yaw):
    return torch.atan2(yaw.sin(),yaw.cos())


class SmallHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.image=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,64))
        self.query=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,64))
        self.state=nn.Sequential(nn.Linear(24+32,64),nn.GELU())
        self.location=nn.Linear(7,64)
        self.attention=nn.MultiheadAttention(64,4,batch_first=True)
        self.out=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,64),nn.GELU(),nn.Linear(64,24))
        nn.init.zeros_(self.out[-1].bias)
        nn.init.normal_(self.out[-1].weight,std=.001)

    def forward(self,image,query,history,base,layout,count):
        layout=layout.float()
        _,a,b,c,d,h,w=layout.unbind(-1)
        pose=torch.stack((base[...,0]/5,base[...,1]/2,base[...,2].sin(),base[...,2].cos()-1),dim=-1)
        extent=torch.stack((layout[...,0]/2,a/h,b/h,c/w,d/w,count.float()/(h*w),(b-a)*(d-c)/(h*w)),dim=-1)
        scene=self.query(query.float())+self.state(torch.cat((history/10,pose.flatten(1)),dim=-1))
        units=self.image(image.float())+self.location(extent)
        joined=self.attention(scene[:,None],units,units,need_weights=False)[0][:,0]
        return self.out(scene+joined).reshape(-1,8,3)


def model_score(pred,gt):
    xy=np.linalg.norm(pred[...,:2]-gt[...,:2],axis=-1)
    phi=pred[...,2]-gt[...,2]
    angle=np.abs(np.arctan2(np.sin(phi),np.cos(phi)))
    return {'ADE_1s':xy[:,:2].mean(1),'FDE_1s':xy[:,1],'ADE_4s':xy.mean(1),'FDE_4s':xy[:,-1],
            'Yaw_1s':angle[:,:2].mean(1),'Yaw_4s':angle.mean(1)}


def optimize(arm,seed,smoke):
    torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    d=scope(smoke)
    lock=freeze()
    source=read(d/'data-complete.json')
    raw=d/'data.npz'
    if source['data']!=bind(raw) or source['registration']!=lock:
        raise ValueError('Missing verified same-frame input, code or supervision')
    model_file=d/f'{arm}-{seed}.pt'
    report=d/f'{arm}-{seed}.json'
    plans=d/f'{arm}-{seed}.npy'
    if report.exists():
        old=read(report)
        if old['model']!=bind(model_file) or old['prediction']!=bind(plans) or old['registration']!=lock:
            raise ValueError('An accepted fixed seed cannot change result')
        return
    with np.load(raw,allow_pickle=False) as f:
        role=f['role']
        index=np.flatnonzero(role=='fit')
        held=np.flatnonzero(role=='held')
        image=torch.from_numpy(f['fine'] if arm=='true-child' else np.repeat(f['parent'],4,axis=1)).view(torch.bfloat16)
        query=torch.from_numpy(f['query']).view(torch.bfloat16)
        state=torch.from_numpy(f['history'])
        base=torch.from_numpy(f['original_B'])
        poses=torch.from_numpy(f['teacher'])
        layout=torch.from_numpy(f['layout'])
        count=torch.from_numpy(f['count'])
    if len(index)<1 or len(held)<1 or (not smoke and (len(index),len(held))!=(N_FIT,N_HELD)):
        raise ValueError('Fixed fit and held source recording roles changed')
    inputs=(image,query,state,base,layout,count)
    torch.manual_seed(seed)
    head=SmallHead()
    initial=sha256(b''.join(p.detach().numpy().tobytes() for p in head.state_dict().values())).hexdigest()
    weights=torch.tensor([2.,2.,1.,1.,1.,1.,1.,1.]).view(1,8,1)
    scale=torch.tensor([4.,1.5,.3]).view(1,1,3)
    target=poses-base
    target[...,2]=sine_wrap(target[...,2])
    opt=torch.optim.AdamW(head.parameters(),lr=.00065,weight_decay=.025)
    order=np.random.default_rng(seed)
    batches=[index] if smoke else [p for _ in range(4) for p in np.split(order.permutation(index),len(index)//BATCH)]
    if len(batches)!=(1 if smoke else ROUNDS):
        raise ValueError('Unequal number of fixed source observations per epoch')
    schedule=sha256(np.concatenate(batches).tobytes()).hexdigest()
    for k in batches:
        opt.zero_grad(set_to_none=True)
        plan=head(*(v[k] for v in inputs))
        error=(plan-target[k])/scale
        cost=(F.smooth_l1_loss(error,torch.zeros_like(error),reduction='none',beta=.15)*weights).mean()
        if not bool(torch.isfinite(cost)):
            raise ValueError('Actual teacher residual training encountered nonfinite data')
        cost.backward()
        opt.step()
    all_commands=[]
    head.eval()
    with torch.inference_mode():
        for k in np.array_split(held,(len(held)+BATCH-1)//BATCH):
            pred=base[k]+head(*(value[k] for value in inputs))
            pred[...,2]=sine_wrap(pred[...,2])
            all_commands.append(pred.numpy())
    commands=np.concatenate(all_commands)
    atomic(model_file,lambda f:torch.save(head.state_dict(),f))
    atomic(plans,lambda f:np.save(f,commands,allow_pickle=False))
    stable(report,{'model':bind(model_file),'prediction':bind(plans),'initial':initial,'schedule':schedule,'params':sum(p.numel() for p in head.parameters()),
                   'updates':len(batches),'registration':lock,'head_input':source['data'],'actual_teacher_residual':True,
                   'last_train_loss':float(cost.detach())})
    print(arm,seed,'actual source gradients',len(batches),flush=True)


def train_all(smoke):
    count=1 if smoke else 6
    if not smoke and len(os.sched_getaffinity(0))<24:
        raise ValueError('Run matched CPU arms as six independent 4-core workers')
    seeds=HEAD_SEEDS[:1] if smoke else HEAD_SEEDS
    jobs=[(arm,seed) for arm in ARMS for seed in seeds]
    def run(i,arm,seed):
        cpus=sorted(os.sched_getaffinity(0))[i%count::count]
        argv=[sys.executable,'-Bu',__file__,'arm','--arm',arm,'--seed',str(seed)]
        if smoke:
            argv.append('--smoke')
        subprocess.run(['taskset','-c',','.join(str(v) for v in cpus),*argv],check=True,cwd=TASK)
    with ThreadPoolExecutor(count) as executor:
        for f in [executor.submit(run,i,*k) for i,k in enumerate(jobs)]:
            f.result()


def paired(x,recordings):
    n,index,count=np.unique(recordings,return_inverse=True,return_counts=True)
    sample=np.random.default_rng(PAIR_SEED).multinomial(len(n),np.full(len(n),1/len(n)),size=8000)
    values=(sample@np.bincount(index,weights=x))/(sample@count)
    return {'delta':float(x.mean()),'ci95':np.quantile(values,[.025,.975]).tolist(),'source_recordings':len(n),
            'rows':len(x)}


def report(smoke):
    h=scope(smoke)
    d=read(h/'data-complete.json')
    raw=h/'data.npz'
    if bind(raw)!=d['data']:
        raise ValueError('Held source results must use the signed observations and actual teacher')
    with np.load(raw,allow_pickle=False) as f:
        held=f['role']=='held'
        teacher=f['teacher'][held]
        recordings=f['recordings'][held]
        near=f['near'][held]
        prior=model_score(f['original_B'][held],teacher)
    seeds=HEAD_SEEDS[:1] if smoke else HEAD_SEEDS
    results={arm:[] for arm in ARMS}
    provenance={}
    for seed in seeds:
        a,b=[read(h/f'{arm}-{seed}.json') for arm in ARMS]
        if any(a[k]!=b[k] for k in ('initial','schedule','params','updates','head_input','registration')) or d['data']!=a['head_input']:
            raise ValueError('The physical two input representations must be a same-init, same-exposure pair')
        for arm,proof in zip(ARMS,(a,b),strict=True):
            pred=TASK/proof['prediction']['path']
            if proof['prediction']!=bind(pred):
                raise ValueError('The held actual predicted source command changed')
            results[arm].append(model_score(np.load(pred,allow_pickle=False),teacher))
            provenance[f'{arm}-{seed}']=bind(h/f'{arm}-{seed}.json')
    out={}
    for scope_name,which in (('all',np.ones(len(near),bool)),('near',near),('not_near',~near)):
        if not which.any():
            continue
        summary={}
        for metric,x in prior.items():
            old,new=[np.stack([p[metric][which] for p in results[arm]]) for arm in ARMS]
            dseed=[paired(b-a,recordings[which]) for a,b in zip(old,new,strict=True)]
            summary[metric]={'aggregate_child_minus_copy':paired((new-old).mean(0),recordings[which]),
                             'copy_mean':float(old.mean()),'true_child_mean':float(new.mean()),
                             'original_B_mean':float(x[which].mean()),'three_seed_child_minus_copy':dseed}
        out[scope_name]=summary
    short=out['all']['ADE_1s']
    long=out['all']['ADE_4s']
    improvement=(short['copy_mean']-short['true_child_mean'])/short['copy_mean']
    passed=(improvement>=.03 and short['aggregate_child_minus_copy']['ci95'][1]<0
            and all(v['delta']<0 for v in short['three_seed_child_minus_copy'])
            and long['aggregate_child_minus_copy']['delta']<=.005)
    result={'scope':'held source imitation only','bound':bind(h/'data-complete.json'),'seeds':seeds,'runs':provenance,
            'metric_comparisons':out,'primary_relative_improvement':improvement,
            'gate':'ENGINEERING_ONLY' if smoke else 'EVIDENCE_FOR_LARGER_SOURCE_CONFIRMATION' if passed else 'STOP_AFTER_SOURCE_PANEL'}
    stable(h/'accepted.json',result)
    print(result['gate'],short,long,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','pack','train','arm','report'))
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--arm',choices=ARMS)
    cli.add_argument('--seed',type=int)
    a=cli.parse_args()
    if a.phase=='arm':
        optimize(a.arm,a.seed,a.smoke)
    elif a.phase=='prepare':
        freeze()
    else:
        {'pack':pack,'train':train_all,'report':report}[a.phase](a.smoke)
