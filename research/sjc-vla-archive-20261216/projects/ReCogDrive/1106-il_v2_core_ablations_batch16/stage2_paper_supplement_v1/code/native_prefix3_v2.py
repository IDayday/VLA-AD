"""S2-12: original frozen G at 80/60/40, retain the third updated state."""
from pathlib import Path
import argparse
import os
import socket
import subprocess
import sys
import time
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path[:0]=[str(B16/'frozen/train_v1'),'/mnt/workspace/compute-pool']


def trace(head,z,aux,draws,steps):
    import torch
    from b10_driver_teacher import conditions
    B=len(z);x=draws[0:1].expand(B,-1,-1).clone()
    _,his,ego=conditions(head,z,aux.expand(B,-1));states=[x.clone()]
    for j in range(steps):
        t=head.make_timesteps(B,head.ddim_t[j],z.device);index=head.make_timesteps(B,j,z.device)
        mean,logvar,_=head.p_mean_variance(x,t,index,z,his,ego,False)
        std=torch.exp(.5*logvar).to(z.dtype).clamp_min(getattr(head,'eval_min_sampling_denoising_std',.0001))
        x=mean+std*draws[j+1:j+2]
        if j==4:x=x.clamp(-getattr(head,'final_action_clip_value',1.),getattr(head,'final_action_clip_value',1.))
        states.append(x.clone())
    return states


def worker(args):
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment(f'S212_prefix/{args.scope}/{args.rank}')
    import torch
    from b13_il_library import Inputs,head
    from b10_driver_teacher import random_stream,sample_chain
    sys.path.insert(0,str(B16/'frozen/feedback_v1'))
    from b16_cross_kv import CrossKV
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    baseline=read(B16/'resources/NEW_BASELINE.json');model=head();assert not any(p.requires_grad for p in model.parameters())
    assert list(map(int,model.ddim_t[:3]))==[80,60,40]
    source=read(b13_common.RUN/'behavior_teacher/COMPLETE.json')['weights']
    assert source==read(baseline['native_head_source']['path'])['weights'] and ref(source['path'])==source
    cache=CrossKV(model);versions=[(p,p._version) for p in model.parameters()]
    data=Inputs(baseline['driver_conditions']['path']);metadata=read(b13_common.NV/'resources/DATA.json')
    feedback=read(baseline['feedback']['path']);deltas=np.load(feedback['arrays']['delta'],mmap_mode='r')
    original_plans=np.load(feedback['arrays']['trajectories'],mmap_mode='r')
    if args.scope=='DSW':
        assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count()==1
        ids=np.asarray(metadata['indices']['TRAIN'][:3])
    elif args.scope=='real16':ids=np.asarray(metadata['indices']['TRAIN'][:128])[args.rank::args.world]
    else:
        blocks=[np.arange(start,min(start+256,115434)) for start in range(0,115434,256)]
        ids=np.concatenate(blocks[args.rank::args.world])
    folder=ROOT/f'cache/S212_native_prefix3_v2/{args.scope}/rank{args.rank:02d}';folder.mkdir(parents=True,exist_ok=False)
    np.save(folder/'indices.npy',ids)
    raw=np.lib.format.open_memmap(folder/'X3.npy',mode='w+',dtype=np.float32,shape=(len(ids),33,8,3))
    material=np.lib.format.open_memmap(folder/'MATERIAL.npy',mode='w+',dtype=np.float32,shape=raw.shape)
    errors=[];clipped=0
    with torch.no_grad():
        for offset,i in enumerate(ids):
            value=data.one(int(i));z=torch.tensor(value['z'][None],device='cuda')
            mask=torch.tensor(value['mask'][None],device='cuda');aux=torch.tensor(value['aux'][None],device='cuda')
            delta=torch.tensor(np.array(deltas[i]),device='cuda')
            edited=z+mask[0][None,:,None].float()*delta[:,None]
            initial,increments=random_stream(metadata['rows'][int(i)]['token'],noise=0)
            draws=torch.cat([initial,*increments],0)
            cache.begin(True);states=trace(model,edited,aux,draws,3);cache.end()
            x3=states[3];clip=getattr(model,'final_action_clip_value',1.)
            physical=model.denorm_odo(x3.clamp(-clip,clip))
            raw[offset]=x3.cpu().numpy();material[offset]=physical.cpu().numpy()
            clipped+=int((x3.abs()>clip).sum())
            if args.scope=='DSW':
                for k in [0,1,32]:
                    cache.end();native=trace(model,edited[k:k+1],aux,draws,5)
                    legacy,plan=sample_chain(model,edited[k:k+1],aux,metadata['rows'][int(i)]['token'])
                    assert torch.equal(native[0][0],legacy[0]) and torch.equal(native[2][0],legacy[1])
                    assert torch.equal(native[5][0],legacy[2])
                    final_error=float(abs(plan.cpu().numpy()-original_plans[i,k,0]).max())
                    x3_error=float((native[3][0]-x3[k]).abs().max())
                    material_error=float((model.denorm_odo(native[3].clamp(-clip,clip))[0]-physical[k]).abs().max())
                    assert final_error<2e-4 and x3_error<2e-4 and material_error<2e-4
                    prefix=trace(model,edited[k:k+1],aux,draws,3)
                    assert torch.equal(prefix[3],native[3])
                    errors.append(dict(index=int(i),candidate=k,full_scalar_native_trace_exact=True,
                                       scalar_truncated_prefix_exact=True,batch_x3_error=x3_error,
                                       batch_material_error=material_error,original_G5_plan_error=final_error))
            if offset%32==0:
                from poollib.common import atomic
                atomic(folder/'LIVE.json',dict(done=offset+1,total=len(ids)))
    raw.flush();material.flush()
    assert all(p._version==v and p.grad is None for p,v in versions)
    save(folder/'COMPLETE.json',dict(status='COMPLETE_S212_NATIVE_G_PREFIX3_RANK',
        scope=args.scope,rank=args.rank,world=args.world,rows=len(ids),indices=ref(folder/'indices.npy'),
        raw=ref(folder/'X3.npy'),material=ref(folder/'MATERIAL.npy'),native_head=source,
        model_trained=False,actual_timesteps=[80,60,40],state='third updated x, before clipping',
        clipping_coordinate_count=clipped,coordinate_count=int(raw.size),DSW_checks=errors,
        final_G_feedback_unchanged=baseline['feedback'],
        physical_device=os.environ.get('S212_DEVICE','DSW'),
        original_scalar_prefix_exact=True if args.scope=='DSW' else None,
        batch_roundoff_is_not_a_new_G_or_A_training=True))
    print('S212_PREFIX3_RANK_COMPLETE',args.scope,args.rank,len(ids),flush=True)


def merge(args):
    rows=[read(ROOT/f'cache/S212_native_prefix3_v2/{args.scope}/rank{rank:02d}/COMPLETE.json') for rank in range(args.world)]
    ids=np.concatenate([np.load(row['indices']['path']) for row in rows]);assert len(np.unique(ids))==len(ids)
    if args.scope=='formal':assert np.array_equal(np.sort(ids),np.arange(115434))
    else:assert len(ids)==128
    assert len({row['physical_device'] for row in rows})==16
    reference=read(ROOT/'cache/S212_native_prefix3_v2/DSW/rank00/COMPLETE.json')
    ref_ids=np.load(reference['indices']['path']);ref_raw=np.load(reference['raw']['path'])
    ref_material=np.load(reference['material']['path']);found={}
    for row in rows:
        indices=np.load(row['indices']['path']);raw=np.load(row['raw']['path'],mmap_mode='r')
        material=np.load(row['material']['path'],mmap_mode='r')
        assert np.isfinite(raw).all() and np.isfinite(material).all()
        for i in ref_ids:
            where=np.flatnonzero(indices==i)
            if len(where):found[int(i)]=(raw[where[0]].copy(),material[where[0]].copy())
    error_raw=max(float(abs(found[int(i)][0]-ref_raw[j]).max()) for j,i in enumerate(ref_ids))
    error_material=max(float(abs(found[int(i)][1]-ref_material[j]).max()) for j,i in enumerate(ref_ids))
    assert error_raw<2e-4 and error_material<2e-4
    output=ROOT/f'cache/S212_native_prefix3_v2/{args.scope}'
    save(output/'COMPLETE.json',dict(status='PASS_S212_NATIVE_G_PREFIX3_FULL_MATERIAL',ranks=rows,scenes=len(ids),
        DSW_raw_max_error=error_raw,DSW_material_max_error=error_material,
        clipping_coordinate_fraction=sum(row['clipping_coordinate_count'] for row in rows)/sum(row['coordinate_count'] for row in rows),
        no_A_used_or_trained=True,no_original_G_parameters_changed=True,
        only_S0_prefix_collected=True,final_G5_feedback_unchanged=True))
    if args.scope=='formal':
        cfg=read(ROOT/'configs/S212_G_PREFIX3.json')
        folder=ROOT/'workflow/predictions'/cfg['name']/'formal';folder.mkdir(parents=True,exist_ok=False)
        values=np.empty((115434,33,8,3),np.float32)
        for row in rows:values[np.load(row['indices']['path'])]=np.load(row['material']['path'],mmap_mode='r')
        path=folder/'NATIVE_PREFIX3_MATERIAL.npz';np.savez(path,indices=np.arange(115434),trajectories=values)
        save(folder/'COMPLETE.json',dict(status='COMPLETE_S212_NATIVE_G_PREFIX3_PREDICTION_INPUTS',
            scenes=115434,result=ref(path),model=rows[0]['native_head'],engineering_only=False,
            source=ref(output/'COMPLETE.json'),material_is_unfinished_native_G_state=True,
            uses_actual_nine_trajectories_as_input=False,no_A_or_new_G_training=True))
    print('S212_PREFIX_MATERIAL_ACCEPTED',args.scope,len(ids),flush=True)


def launch(args):
    from poollib.monitor import progress
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==args.world==16
    folder=ROOT/f'cache/S212_native_prefix3_v2/{args.scope}/launcher';folder.mkdir(parents=True,exist_ok=False)
    jobs=[]
    try:
        for rank,device in enumerate(devices):
            log=(folder/f'rank{rank:02d}.log').open('x')
            cmd=[sys.executable,'-u','-B',Path(__file__),'worker','--scope',args.scope,'--rank',str(rank),'--world','16']
            jobs.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,S212_DEVICE=device),
                                          stdout=log,stderr=subprocess.STDOUT),log,rank))
        while any(child.poll() is None for child,_,_ in jobs):
            failed=[(rank,child.returncode) for child,_,rank in jobs if child.poll() not in [None,0]]
            if failed:raise RuntimeError(failed)
            done=0
            for _,_,rank in jobs:
                base=ROOT/f'cache/S212_native_prefix3_v2/{args.scope}/rank{rank:02d}'
                if (base/'COMPLETE.json').exists():done+=read(base/'COMPLETE.json')['rows']
                elif (base/'LIVE.json').exists():done+=read(base/'LIVE.json')['done']
            progress(done,128 if args.scope=='real16' else 115434,'S212_original_G_prefix3');time.sleep(15)
        assert all(child.returncode==0 for child,_,_ in jobs)
    finally:
        for child,_,_ in jobs:
            if child.poll() is None:child.terminate()
        for child,log,_ in jobs:
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            log.close()
    merge(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge','launch'])
    p.add_argument('--scope',choices=['DSW','real16','formal'],default='formal')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);a=p.parse_args()
    {'worker':worker,'merge':merge,'launch':launch}[a.action](a)
