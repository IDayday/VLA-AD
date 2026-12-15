"""Fit temporal camera controls in four communicating parameter-matched groups."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from action_head import HeadConfig
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from spatial_vlm_full_data import ObservationBank
from temporal_head import MODES,TemporalHead,TemporalFrame
from temporal_images import CACHE
from train_head import seeded,atomic_checkpoint
from vlm_adapt_data import Panel


class Population:
    def __init__(self,name,rank,world,device,fixture=False):
        panel=Panel(name)
        folder=ROOT/'cache/temporal-images-fixture' if fixture else CACHE/name
        rece=read(folder/'PASS.json')
        if rece['status']!='PASS' or rece['panel_sha256']!=panel.panel_sha256:raise ValueError('Temporal panel provenance changed')
        original=ObservationBank(ROOT/'cache/spatial_vlm-full-v1'/panel.split,panel.split)
        indices=panel.local_rows(world,rank)
        if fixture:
            with np.load(folder/'rank-00/camera.npz') as z:indices=z['indices']
        self.indices=np.array(indices)
        slots={int(i):j for j,i in enumerate(indices)};found=set()
        past=np.empty((len(indices),16,32,1024),dtype=np.float16);registered=np.empty((len(indices),28),dtype=np.float32)
        for rr in range(rece['world']):
            directory=folder/f'rank-{rr:02d}'
            with np.load(directory/'camera.npz') as z:
                ordered=z['indices']
                requested=[(j,slots[i],i) for j,i in enumerate(ordered) if i in slots]
                if not requested:continue
                source,dest,seq=zip(*requested,strict=True)
                if found.intersection(seq) or [panel.tokens[i] for i in seq]!=z['token'][list(source)].tolist():
                    raise ValueError('Past and current sources disagree')
                found.update(seq);registered[list(dest)]=z['earlier'][list(source)]
                arr=np.load(directory/'previous.npy',mmap_mode='r')
                past[list(dest)]=arr[list(source)]
        if found!=set(indices):raise ValueError('Missing past observations')
        grid,cam=original.read([original.source.position[panel.tokens[i]] for i in indices])
        prefix,aux=panel.baseline_features(indices);lab,metrics=panel.supervision(indices)
        self.prefix,self.grid,self.camera,self.previous,self.registered,self.aux,self.label,self.metrics=(
            torch.from_numpy(x).to(device) for x in (prefix,grid,cam,past,registered,aux,lab,metrics))
        self.tokens=np.asarray(panel.tokens)[indices]

    def frame(self,i):
        return TemporalFrame(self.prefix[i],self.grid[i],self.camera[i],self.previous[i],self.registered[i])


def fixture(a):
    dev=torch.device('cuda:0');torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    pop=Population('TRAIN-20k',0,1,dev,True);steps=torch.arange(len(pop.indices),device=dev)
    reports=[]
    for mode in MODES:
        seeded(1202)
        model=TemporalHead(HeadConfig(),ROOT/'cache/cells256.npz',ROOT/'cache/tracking-native-v22',dev,mode)
        opt=torch.optim.AdamW(model.parameters(),lr=4e-4)
        with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(pop.frame(steps),pop.aux,pop.label,pop.metrics)
        loss.backward();opt.step();model.eval()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            chosen,menu=model.decide(pop.frame(steps),pop.aux)
        assert menu.shape==(len(steps),64) and (menu==chosen[:,None]).any(1).all()
        if not torch.isfinite(loss):raise ValueError('Invalid causal temporal loss')
        reports.append({'mode':mode,'loss':float(loss.detach()),'action':chosen.tolist(),'parameters':sum(x.numel() for x in model.parameters())})
    if len(set(r['parameters'] for r in reports))!=1:raise ValueError('Unmatched heads')
    a.out.mkdir(parents=True,exist_ok=True);atomic_json(a.out/'PASS.json',{'status':'PASS','policies':reports,
                    'input_observations':len(steps),'sha':sha(ROOT/'cache/temporal-images-fixture/PASS.json')})


def fit(a):
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    if world!=16:raise ValueError('Expected the 16-card node')
    torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dist.init_process_group('nccl',device_id=device)
    try:
        group=None
        for start in range(0,16,4):
            g=dist.new_group(ranks=list(range(start,start+4)))
            if start<=rank<start+4:group=g
        local=rank%4;mode=MODES[rank//4]
        training=Population(a.panel,local,4,device);dev=Population('TUNE-dev',local,4,device)
        # A general source-split tail is supported by a weighted final step on each rank.
        total=len(Panel(a.panel).tokens);length=(total+3)//4;steps=(length+15)//16
        for seed in (1202,1203,1204):
            seeded(seed)
            model=TemporalHead(HeadConfig(),ROOT/'cache/cells256.npz',ROOT/'cache/tracking-native-v22',device,mode)
            ddp=DistributedDataParallel(model,device_ids=[rank],process_group=group,broadcast_buffers=False,
                                        gradient_as_bucket_view=True,static_graph=True)
            optimizer=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.04)
            n=steps*a.epochs;warm=min(350,max(1,n//18))
            sched=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda k:(k+1)/warm if k<warm else .08+.92*.5*(1+np.cos(np.pi*(k-warm)/max(1,n-warm))))
            history=[];tick=time.monotonic()
            for epoch in range(a.epochs):
                seeded(seed+epoch*7919+local);ddp.train()
                order=torch.randperm(len(training.indices),device=device);tally=torch.zeros((),device=device)
                for step,ix in enumerate(order.split(16)):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        loss=ddp(training.frame(ix),training.aux[ix],training.label[ix],training.metrics[ix])
                    tail=total-(steps-1)*64
                    (loss*(len(ix)*4/tail if step==steps-1 else 1.)).backward()
                    torch.nn.utils.clip_grad_norm_(ddp.parameters(),2.);optimizer.step();sched.step()
                    tally+=loss.detach()*len(ix)
                dist.all_reduce(tally,group=group);value=float(tally/total)
                if not np.isfinite(value):raise FloatingPointError('Invalid temporal fit')
                history.append(value)
            model.eval();ids=[]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for start in range(0,len(dev.indices),16):
                    sl=slice(start,start+16);action,_=model.decide(dev.frame(sl),dev.aux[sl]);ids.extend(action.tolist())
            other=[None]*4;dist.all_gather_object(other,(dev.indices,np.asarray(ids)),group=group)
            if not local:
                ix=np.concatenate([s[0] for s in other]);vals=np.concatenate([s[1] for s in other])[ix.argsort()]
                if not np.array_equal(np.sort(ix),np.arange(1577)):raise ValueError('Missing dev observations')
                name=f'temporal-{mode}-s{seed}';path=a.out/(name+'.pt')
                atomic_checkpoint(path,{'model':model.state_dict(),'mode':mode,'seed':seed,'epochs':a.epochs,'tokens':total})
                p=a.out/(name+'.npz');np.savez(p,token=Panel('TUNE-dev').tokens,action_id=vals,
                               poses=model.commands[torch.tensor(vals,device=device)].cpu().numpy())
                atomic_json(a.out/(name+'.json'),{'status':'PASS','name':name,'weights_sha256':sha(path),'prediction_sha256':sha(p),
                                                  'history':history,'seconds':time.monotonic()-tick})
            dist.barrier(group=group)
        dist.barrier()
        if rank==0:
            specs=[{'name':f'temporal-{m}-s{s}','path':str(a.out/f'temporal-{m}-s{s}.npz'),'interval':.1}
                   for m in MODES for s in (1202,1203,1204)]
            atomic_json(a.out/'policies.json',{'policies':specs})
            atomic_json(a.out/'PASS.json',{'status':'PASS','train':total,'dev':1577,'modes':list(MODES),'seeds':[1202,1203,1204],
                       'epochs':a.epochs,'global_batch':64,'world':world,'policy_count':len(specs)})
    finally:dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panel',default='TRAIN-20k',choices=('TRAIN-20k','TRAIN'));p.add_argument('--epochs',type=int,default=8)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    fixture(a) if a.fixture else fit(a)
