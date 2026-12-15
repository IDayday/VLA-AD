"""Same native front scorer, actual per-noise candidates and per-noise labels.

No mean-over-noise expert-index targets. The current execution's trajectories
are encoded by the frozen native position encoder; all candidates interact.
"""
from pathlib import Path
import argparse
import hashlib
import math
import os
import socket
import sys
import time
import numpy as np
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path[:0] = [str(B16 / 'frozen/train_v1'), '/mnt/workspace/compute-pool']


def model_hash(module):
    h = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        h.update(key.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def compose_execution(terms, edge, previous, choices):
    from b13_v2_policy_math import compose
    assert choices.shape == (len(terms), 5)
    return np.column_stack([compose(terms[:, :, n:n+1], edge[:, n:n+1],
                                     previous, choices[:, n])[:, 0] for n in range(5)])


def proxy(logits):
    import torch
    nc, dac, ttc, ep, ddc, hc = torch.nn.functional.logsigmoid(logits).unbind(-1)
    weighted = torch.logsumexp(torch.stack([ttc+math.log(14.), ep+math.log(15.),
                                            hc+math.log(2.)], -1), -1)-math.log(31.)
    return 10*nc + 13*dac + 6*ddc + weighted


def smoke(config):
    import b13_common
    b13_common.TASKROOT = ROOT; b13_common.environment('noise_F_DSW', 'drivor')
    import torch
    from b8s2_model_v1 import native_parts, KEYS
    assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count() == 1
    torch.set_num_threads(1); torch.manual_seed(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    meta = read(b13_common.NV / 'resources/DATA.json')
    ids = np.asarray(meta['indices']['TRAIN'][:4]); noise = np.arange(4)%5
    parts, _ = native_parts(); parts.cuda().eval().requires_grad_(False)
    parts['attention'].requires_grad_(True); parts['heads'].requires_grad_(True)
    frozen = {key:model_hash(parts[key]) for key in ['position','ego']}
    proof = read(config['feedback']); arrays = proof['arrays']; K = config['K']+1
    plans = np.load(arrays['trajectories'], mmap_mode='r')
    value = np.stack([plans[i, :K, n] for i,n in zip(ids,noise)])
    with torch.no_grad(): query = parts['position'](torch.tensor(value, device='cuda').flatten(2))
    cache = b13_common.W / '1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1'
    scene = torch.tensor(np.array(np.load(cache/'scene.npy', mmap_mode='r')[ids,:16]), device='cuda')
    ego = torch.tensor(np.array(np.load(cache/'ego.npy', mmap_mode='r')[ids]), device='cuda')
    tokens = parts['attention'](query,scene)+ego
    logits = torch.stack([parts['heads'][key](tokens).squeeze(-1) for key in KEYS],-1)
    components = np.load(arrays['components'],mmap_mode='r')
    target = torch.tensor(np.stack([components[i,:K,n] for i,n in zip(ids,noise)]),device='cuda',dtype=torch.float32)
    marginal = np.load(arrays['conditional_marginal'],mmap_mode='r')
    truth = torch.tensor(np.stack([marginal[i,:K,n]/100 for i,n in zip(ids,noise)]), device='cuda',dtype=torch.float32)
    left,right = torch.triu_indices(K,K,1,device='cuda'); gap=truth[:,left]-truth[:,right]
    scores=proxy(logits); rank=(torch.nn.functional.softplus(-(scores[:,left]-scores[:,right])*gap.sign())*gap.abs()).sum(1)/max(float(gap.abs().sum(1).mean()),1e-5)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)+rank.mean()
    loss.backward(); parameters=list(parts['attention'].parameters())+list(parts['heads'].parameters())
    gradient=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
    assert float(gradient)>0 and frozen=={key:model_hash(parts[key]) for key in frozen}
    save(ROOT / f'resources/{config["name"]}_DSW_GATE_V1.json',dict(
        status='PASS_S2_NOISE_MATCHED_F_DSW',config=config, indices=ids.tolist(),
        actual_visible_noises=noise.tolist(), query_shape=list(query.shape),
        loss=float(loss),gradient=float(gradient),frozen_hashes=frozen,
        actual_per_noise_labels=True, no_mean_over_noise_targets=True,
        native_G_not_executed_or_trained=True, not_multicard_acceptance=True))
    print('OWN_NOISE_F_DSW_PASS', config['name'],float(loss),flush=True)


def worker(args):
    import b13_common
    cfg=read(args.config); b13_common.TASKROOT=ROOT
    b13_common.environment(f'noise_F/{cfg["name"]}/{args.scope}/{args.rank}','drivor')
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from b8s2_model_v1 import native_parts,KEYS
    from b13_v2_policy_math import compose
    torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert args.world==16
    dist.init_process_group('nccl',rank=args.rank,world_size=args.world)
    primary=args.rank==0; engineering=bool(args.steps)
    run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/args.scope
    run.mkdir(parents=True,exist_ok=True)
    K=cfg['K']+1;assert 2<=K<=33
    meta=read(b13_common.NV/'resources/DATA.json')
    proof=read(cfg['feedback']);paths=proof['arrays']
    query_scope='real16' if engineering else 'formal'
    query_manifest=ROOT/f'cache/query/{cfg["query_source"]}/{query_scope}/COMPLETE.json'
    cache=read(query_manifest);assert cache['status']=='PASS_B16_S2_ACTUAL_FIVE_NOISE_QUERY_CACHE'
    rows=cache['ranks'];all_ids=np.sort(np.concatenate([np.load(row['indices']['path']) for row in rows]))
    assert len(all_ids)==(128 if engineering else 115434)
    # Encode once offline, then share the same frozen coordinates across F
    # training seeds. This cache must never enter raw-image latency timings.
    xq=torch.empty((115434,5,K,256),device='cuda',dtype=torch.float32)
    for row in rows:
        ids=np.load(row['indices']['path']);values=np.load(row['queries']['path'],mmap_mode='r')
        source=torch.tensor(np.array(values[:,:,:K],copy=True),device='cuda')
        xq.index_copy_(0,torch.tensor(ids,device='cuda'),source);del source,values
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
    assert model_hash(parts['position'])==cache['frozen_position_hash']
    attention=parts['attention'];heads=parts['heads'];attention.requires_grad_(True);heads.requires_grad_(True)
    scene_cache=b13_common.W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1'
    scene=torch.tensor(np.array(np.load(scene_cache/'scene.npy',mmap_mode='r')[:,:16]),device='cuda')
    ego=torch.tensor(np.array(np.load(scene_cache/'ego.npy',mmap_mode='r')),device='cuda')
    # Preserve the actual candidate/noise axis for both supervision channels.
    yt=torch.tensor(np.asarray(np.load(paths['components'],mmap_mode='r')[:,:K]).transpose(0,2,1,3).copy(),device='cuda',dtype=torch.float32)
    rt=torch.tensor((np.asarray(np.load(paths['conditional_marginal'],mmap_mode='r')[:,:K]).transpose(0,2,1)/100).copy(),device='cuda',dtype=torch.float32)
    left,right=torch.triu_indices(K,K,1,device='cuda')
    train=np.asarray(meta['indices']['TRAIN']);train=all_ids if engineering else train
    scale_sum=0.
    with torch.inference_mode():
        for start in range(0,len(train),256):
            values=rt[torch.tensor(train[start:start+256],device='cuda')]
            scale_sum+=float((values[:,:,left]-values[:,:,right]).abs().sum(-1).sum())
    pair_scale=max(1e-5,scale_sum/(len(train)*5))
    frozen={key:model_hash(parts[key]) for key in ['position','ego']}
    parameters=list(attention.parameters())+list(heads.parameters())
    optimizer=torch.optim.AdamW([dict(params=list(attention.parameters()),lr=1e-5,ratio=1/3),
                                 dict(params=list(heads.parameters()),lr=3e-5,ratio=1.)],weight_decay=.0001)
    if primary: save(run/'INITIALIZATION.json',dict(
        status='DECLARED_S2_NOISE_MATCHED_F_INITIALIZATION',seed=cfg['seed'],
        native_DrivoR=ref('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth'),
        updated=['attention','heads'],frozen_hashes=frozen,query_cache=ref(query_manifest),
        feedback=ref(cfg['feedback']),views='current front only',candidate_count=K,
        no_new_component_heads=True,components=list(KEYS),optimizer='AdamW',
        learning_rates=dict(attention=1e-5,heads=3e-5),weight_decay=.0001,
        pair_scale=pair_scale,noise_rule='(global_scene_index + epoch - 1) % 5',
        labels='actual visible noise: own six components and conditional population marginal',
        evaluation='reselect each current evaluation noise, exact joint policy EC per noise',
        no_noise_index_average=True,no_historical_learned_init=True,engineering_only=engineering))
    class Joint(torch.nn.Module):
        def __init__(self):
            super().__init__();self.attention=attention;self.heads=heads
        def forward(self,ii,nn):
            tokens=self.attention(xq[ii,nn],scene[ii])+ego[ii]
            logits=torch.stack([self.heads[key](tokens).squeeze(-1) for key in KEYS],-1)
            return logits,proxy(logits)
    joint=Joint();ddp=DDP(joint,device_ids=[0],broadcast_buffers=False)
    def forward(ii,nn):return ddp(ii,nn) if torch.is_grad_enabled() else joint(ii,nn)
    terms=np.load(paths['terms'],mmap_mode='r');edges=np.load(paths['edge'],mmap_mode='r');previous=np.load(proof['previous'])
    policy_cache={}
    def evaluate(epoch,population):
        ids=all_ids if engineering else np.asarray(meta['indices'][population])
        chunks=[];logit_chunks=[]
        with torch.inference_mode():
            for start in range(0,len(ids),128):
                ii=torch.tensor(ids[start:start+128],device='cuda');cs=[];cl=[]
                for n in range(5):
                    logits,scores=forward(ii,torch.full_like(ii,n));cs.append(scores.cpu().numpy());cl.append(logits.cpu().numpy())
                chunks.append(np.stack(cs,1));logit_chunks.append(np.stack(cl,1))
        scores=np.concatenate(chunks);logits=np.concatenate(logit_chunks);choice=scores.argmax(-1)
        if population not in policy_cache:
            lookup={int(index):j for j,index in enumerate(ids)}
            prev=np.asarray([lookup.get(int(previous[i]),-1) for i in ids])
            policy_cache[population]=(np.asarray(terms[ids,:K]),np.asarray(edges[ids,:,:K,:K]),prev)
        t,e,p=policy_cache[population]
        actual=compose_execution(t,e,p,choice);base=compose(t,e,p,np.zeros(len(ids),np.int64))
        folder=run/f'epoch{epoch}/evaluation'/population;folder.mkdir(parents=True,exist_ok=False)
        out=folder/'RESULTS.npz';np.savez(out,indices=ids,scores=scores,component_logits=logits,choice=choice,
                                        selected_per_noise=actual,Base_per_noise=base)
        record=dict(status='COMPLETE_S2_OWN_NOISE_F_EVALUATION',population=population,scenes=len(ids),
                    ePDMS=float(actual.mean()),Base_ePDMS=float(base.mean()),delta=float((actual-base).mean()),
                    per_noise_ePDMS=actual.mean(0).tolist(),epoch=epoch,result=ref(out),
                    ordinary=True,single_front=True,reselect_each_noise=True,choice_fixed_for_S0_S4=False,
                    exact_selected_policy_EC=True,engineering_only=engineering)
        save(folder/'COMPLETE.json',record);return record
    def weights(epoch):
        path=run/f'epoch{epoch}/weights.pt';path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists()
        temporary=path.with_suffix('.tmp');torch.save(dict(attention={k:v.detach().cpu() for k,v in attention.state_dict().items()},
            heads={k:v.detach().cpu() for k,v in heads.state_dict().items()},optimizer=optimizer.state_dict(),config=cfg),temporary)
        os.link(temporary,path);temporary.unlink()
    if primary:weights(0);evaluate(0,'ENGINEERING' if engineering else 'TUNE')
    dist.barrier();batch=64;steps_per_epoch=math.ceil(len(train)/batch);total=4*steps_per_epoch
    for epoch in range(1,5):
        order=train[np.random.default_rng(cfg['seed']+epoch).permutation(len(train))]
        if engineering:order=order[:args.steps*batch]
        begin=time.monotonic();trace=[]
        for step,start in enumerate(range(0,len(order),batch)):
            ids=order[start:start+batch];valid_count=len(ids)
            padded=np.r_[ids,np.repeat(ids[0],(-valid_count)%args.world)]
            local=padded[args.rank::args.world];valid=torch.tensor(np.arange(len(local))*args.world+args.rank<valid_count,device='cuda')
            ii=torch.tensor(local,device='cuda');nn=(ii+epoch-1)%5
            optimizer.zero_grad(set_to_none=True);logits,scores=forward(ii,nn)
            bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,yt[ii,nn],reduction='none').mean((1,2))
            gap=rt[ii,nn][:,left]-rt[ii,nn][:,right]
            ranking=(torch.nn.functional.softplus(-(scores[:,left]-scores[:,right])*gap.sign())*gap.abs()).sum(1)/pair_scale
            loss=((bce+ranking)*valid).sum()*args.world/valid_count;loss.backward()
            gradient=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            lr=3e-5*(.1+.9*.5*(1+math.cos(math.pi*((epoch-1)*steps_per_epoch+step)/max(total,1))))
            for group in optimizer.param_groups:group['lr']=lr*group['ratio']
            optimizer.step()
            if primary and step%100==0:
                row=dict(step=step,loss=float(loss),component=float(bce.mean()),ranking=float(ranking.mean()),
                         gradient=float(gradient),learning_rate=lr);trace.append(row)
                from poollib.common import atomic
                atomic(run/'LIVE.json',dict(epoch=epoch,seconds=time.monotonic()-begin,**row))
        assert frozen=={key:model_hash(parts[key]) for key in frozen}
        hashes=[None]*args.world;dist.all_gather_object(hashes,model_hash(joint));assert len(set(hashes))==1
        if primary:
            weights(epoch);save(run/f'epoch{epoch}/COMPLETE.json',dict(
                status='COMPLETE_S2_OWN_NOISE_F_EPOCH',exposed=len(order),trace=trace,distributed_world=args.world,
                all_rank_weights_equal=True,actual_per_noise_supervision=True))
            evaluate(epoch,'ENGINEERING' if engineering else 'TUNE')
        dist.barrier()
    if primary:
        if engineering:best_epoch=4
        else:
            curves=[read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)]
            best=max(curves,key=lambda row:(row['ePDMS'],-row['epoch']));best_epoch=best['epoch']
            save(run/'SELECTION.json',dict(epoch=best_epoch,TUNE_ePDMS=best['ePDMS'],uses_TEST=False))
            for e in sorted({best_epoch,4}):
                saved=torch.load(run/f'epoch{e}/weights.pt',map_location='cuda',weights_only=False)
                attention.load_state_dict(saved['attention']);heads.load_state_dict(saved['heads']);evaluate(e,'TEST')
                if e==best_epoch:evaluate(e,'TRAIN')
        save(run/'COMPLETE.json',dict(status='COMPLETE_S2_OWN_NOISE_F',main_epoch=best_epoch,
            initialization=ref(run/'INITIALIZATION.json'),engineering_only=engineering,
            no_historical_learned_init=True,native_G_frozen=True,per_execution_selection=True))
    dist.barrier();dist.destroy_process_group()


def launch(args):
    import subprocess
    from poollib.monitor import progress
    cfg=read(args.config);devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    out=Path(cfg['workflow_root'])/'score_launches'/cfg['name']/args.scope;out.mkdir(parents=True,exist_ok=False)
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    jobs=[]
    try:
        for rank,device in enumerate(devices):
            log=(out/f'rank{rank:02d}.log').open('x')
            command=[sys.executable,'-u','-B',Path(__file__),'worker','--config',args.config,
                     '--scope',args.scope,'--rank',str(rank),'--world','16','--steps',str(args.steps)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),
                     PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(B16/'frozen/train_v1'))
            jobs.append((subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT),log,rank))
        while any(child.poll() is None for child,_,_ in jobs):
            failures=[(rank,child.returncode) for child,_,rank in jobs if child.poll() not in [None,0]]
            if failures:raise RuntimeError(failures)
            live=Path(cfg['workflow_root'])/'scorers'/cfg['name']/args.scope/'LIVE.json';total=4*(args.steps or 1341);done=0
            if live.exists():
                row=read(live);done=(row['epoch']-1)*(args.steps or 1341)+min(row['step']+1,args.steps or 1341)
            progress(done,total,'S2_own_noise_F_training');time.sleep(15)
        assert all(child.returncode==0 for child,_,_ in jobs)
        progress(total,total,'S2_own_noise_F_training')
        save(out/'COMPLETE.json',dict(status='COMPLETE_S2_OWN_NOISE_F_REAL16_LAUNCH',world=16,global_batch=64))
    finally:
        for child,_,_ in jobs:
            if child.poll() is None:child.terminate()
        for child,log,_ in jobs:
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            log.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['smoke','worker','launch'])
    parser.add_argument('--config',required=True);parser.add_argument('--scope',default='formal')
    parser.add_argument('--rank',type=int,default=0);parser.add_argument('--world',type=int,default=16)
    parser.add_argument('--steps',type=int,default=0);args=parser.parse_args()
    if args.action=='smoke':smoke(read(args.config))
    elif args.action=='worker':worker(args)
    else:launch(args)
