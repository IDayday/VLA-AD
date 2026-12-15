"""S2-10/11: two executable A3 policies; fixed main choice, true new noise draws."""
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


def prepare():
    baseline=read(B16/'resources/NEW_BASELINE.json')
    config=read(baseline['config']['path']);scorer=Path(baseline['scorer']['path'])
    init=read(scorer.parents[1]/'INITIALIZATION.json')
    prediction=init['behavior_prediction'];assert ref(prediction['path'])==prediction
    pred=read(prediction['path']);assert pred['scenes']==115434 and not pred['engineering_only']
    assert pred['model']['sha256']==baseline['auxiliary']['sha256']
    assert ref(pred['model']['path'])['sha256']==baseline['auxiliary']['sha256']
    choices=np.full(115434,-1,np.int64);sources=[]
    for population in ['TRAIN','TUNE','TEST']:
        path=scorer.parent/'evaluation'/population/'COMPLETE.json';record=read(path)
        array=np.load(record['result']['path']);ids=array['indices']
        assert np.all(choices[ids]==-1) and np.array_equal(array['choice'],array['scores'].argmax(1))
        choices[ids]=array['choice'];sources.append(ref(path))
    assert np.all((choices>=0)&(choices<=32))
    folder=ROOT/'cache/S210_211_A_direct';folder.mkdir(parents=True,exist_ok=False)
    np.save(folder/'FROZEN_MAIN_CHOICES.npy',choices)
    save(folder/'INPUTS.json',dict(status='FROZEN_S210_S211_MAIN_MODELS_AND_CHOICES',
        baseline=ref(B16/'resources/NEW_BASELINE.json'),A=baseline['auxiliary'],F=baseline['scorer'],
        config=baseline['config'],S0_predictions=prediction,S0_artifact=pred['result'],
        choices=ref(folder/'FROZEN_MAIN_CHOICES.npy'),choice_sources=sources,
        S0_reuse_model_library_and_selection_identity_checked=True,
        no_new_training_or_reselection=True,other_noises_must_be_generated=True))
    print('A_DIRECT_FROZEN_MAIN_CHOICES_AND_S0_INPUTS_READY',flush=True)


def worker(args):
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment(f'A_direct/{args.scope}/{args.rank}')
    import torch
    from b13_v1_core import Data,make_model
    from b10_driver_teacher import random_stream
    sys.path.insert(0,str(B16/'frozen/feedback_v1'))
    from b16_cross_kv import CrossKV
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=read(ROOT/'cache/S210_211_A_direct/INPUTS.json');cfg=read(source['config']['path'])
    assert ref(source['A']['path'])==source['A']
    model=make_model(cfg).cuda().eval();model.bridge.load_state_dict(torch.load(source['A']['path'],map_location='cuda',weights_only=False)['bridge'])
    model.requires_grad_(False);assert model.calls==3
    versions=[(p,p._version) for p in model.parameters()];cache=CrossKV(model.head)
    data=Data(cfg);metadata=data.meta
    choices=np.load(source['choices']['path']);S0=np.load(source['S0_artifact']['path'])
    assert np.array_equal(S0['indices'],np.arange(115434));original=S0['trajectories']
    baseline=read(source['baseline']['path']);feedback=read(baseline['feedback']['path'])
    actualG=np.load(feedback['arrays']['trajectories'],mmap_mode='r')
    if args.scope=='DSW':
        assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count()==1
        train=np.asarray(metadata['indices']['TRAIN']);nonzero=train[choices[train]>0][0]
        ids=np.unique(np.r_[train[:3],nonzero])
    elif args.scope=='real16':ids=np.asarray(metadata['indices']['TRAIN'][:128])[args.rank::args.world]
    else:
        blocks=[np.arange(start,min(start+256,115434)) for start in range(0,115434,256)]
        ids=np.concatenate(blocks[args.rank::args.world])
    folder=ROOT/f'cache/S210_211_A_direct_v2/{args.scope}/rank{args.rank:02d}';folder.mkdir(parents=True,exist_ok=False)
    plans=np.empty((len(ids),2,5,8,3),np.float32);errors=[]
    for offset,i in enumerate(ids):
        selected=int(choices[i]);slots=[0] if selected==0 else [0,selected]
        e={key:value.cuda() for key,value in data.batch([int(i)]).items() if key!='target'}
        e['delta']=e['delta'][:,slots];assert not torch.any(e['delta'][:,0])
        plans[offset,0,0]=original[i,0];plans[offset,1,0]=original[i,selected]
        token=metadata['rows'][int(i)]['token'];probes=[]
        for n in range(1,5):
            initial,increments=random_stream(token,noise=n);probes.append(torch.cat([initial,*increments],0))
        batched=dict(z=e['z'].expand(4,-1,-1),mask=e['mask'].expand(4,-1),aux=e['aux'].expand(4,-1),
                     delta=e['delta'].expand(4,-1,-1),probe=torch.stack(probes))
        with torch.no_grad():
            cache.begin(True);predicted=model(batched)['trajectory'].cpu().numpy();cache.end()
            plans[offset,0,1:]=predicted[:,0]
            plans[offset,1,1:]=predicted[:,0 if selected==0 else 1]
            if args.scope=='DSW':
                fresh=model(e)['trajectory'][0].cpu().numpy()
                s0_error=max(float(abs(fresh[j]-original[i,k]).max()) for j,k in enumerate(slots))
                assert s0_error<2e-4
                one={key:value[:1] for key,value in batched.items()}
                scalar=model(one)['trajectory'][0].cpu().numpy()
                batch_error=float(abs(scalar-predicted[0]).max());assert batch_error<2e-4
                errors.append(dict(index=int(i),expert=selected,S0_replay_max=s0_error,
                                   S1_single_vs_noise_batch_max=batch_error,
                                   actual_new_noises=[1,2,3,4]))
        if selected==0:assert np.array_equal(plans[offset,0],plans[offset,1])
        if offset%32==0:
            from poollib.common import atomic
            atomic(folder/'LIVE.json',dict(done=offset+1,total=len(ids)))
    assert np.isfinite(plans).all() and all(p._version==v and p.grad is None for p,v in versions)
    path=folder/'POLICIES.npz';np.savez(path,indices=ids,trajectories=plans,main_expert=choices[ids])
    save(folder/'COMPLETE.json',dict(status='COMPLETE_S210_S211_A_DIRECT_RANK',scope=args.scope,
        rank=args.rank,world=args.world,rows=len(ids),result=ref(path),input_identity=ref(ROOT/'cache/S210_211_A_direct/INPUTS.json'),
        physical_device=os.environ.get('A_DIRECT_DEVICE','DSW'),DSW_checks=errors,
        five_noises_actually_covered=True,S0_reused_other_four_regenerated=True,
        choices_frozen_and_not_reselected=True,A_not_used_as_G_prefix=True,
        actual_new_policy_scoring_still_required=True))
    print('A_DIRECT_RANK_COMPLETE',args.scope,args.rank,len(ids),flush=True)


def merge(args):
    rows=[read(ROOT/f'cache/S210_211_A_direct_v2/{args.scope}/rank{rank:02d}/COMPLETE.json') for rank in range(args.world)]
    packs=[np.load(row['result']['path']) for row in rows]
    ids=np.concatenate([p['indices'] for p in packs]);order=np.argsort(ids)
    plans=np.concatenate([p['trajectories'] for p in packs])[order];choices=np.concatenate([p['main_expert'] for p in packs])[order]
    ids=ids[order];assert len(np.unique(ids))==len(ids) and len({r['physical_device'] for r in rows})==16
    if args.scope=='formal':assert np.array_equal(ids,np.arange(115434))
    else:assert len(ids)==128
    source=read(ROOT/'cache/S210_211_A_direct/INPUTS.json');original=np.load(source['choices']['path'])
    assert np.array_equal(choices,original[ids]) and np.array_equal(plans[choices==0,0],plans[choices==0,1])
    reference=read(ROOT/'cache/S210_211_A_direct_v2/DSW/rank00/COMPLETE.json');z=np.load(reference['result']['path']);error=0.
    for j,i in enumerate(z['indices']):
        where=np.flatnonzero(ids==i);assert len(where)==1
        error=max(error,float(abs(plans[where[0]]-z['trajectories'][j]).max()))
    assert error<2e-4
    folder=ROOT/f'cache/S210_211_A_direct_v2/{args.scope}';path=folder/'POLICIES.npz'
    np.savez(path,indices=ids,trajectories=plans,main_expert=choices)
    save(folder/'COMPLETE.json',dict(status='PASS_S210_S211_A_DIRECT_TRAJECTORIES',scenes=len(ids),
        world=16,result=ref(path),ranks=rows,DSW_max_error=error,
        exact_frozen_main_choices=True,zero_choice_two_policies_byte_exact=True,
        no_new_A_or_F_training=True,actual_official_v2_grading_pending=True))
    print('A_DIRECT_ALL_TRAJECTORIES_ACCEPTED',args.scope,len(ids),flush=True)


def launch(args):
    from poollib.monitor import progress
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==args.world==16
    folder=ROOT/f'cache/S210_211_A_direct_v2/{args.scope}/launcher';folder.mkdir(parents=True,exist_ok=False)
    jobs=[]
    try:
        for rank,device in enumerate(devices):
            log=(folder/f'rank{rank:02d}.log').open('x')
            cmd=[sys.executable,'-u','-B',Path(__file__),'worker','--scope',args.scope,'--rank',str(rank),'--world','16']
            jobs.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,A_DIRECT_DEVICE=device),
                                          stdout=log,stderr=subprocess.STDOUT),log,rank))
        while any(child.poll() is None for child,_,_ in jobs):
            failed=[(rank,child.returncode) for child,_,rank in jobs if child.poll() not in [None,0]]
            if failed:raise RuntimeError(failed)
            done=0
            for _,_,rank in jobs:
                base=ROOT/f'cache/S210_211_A_direct_v2/{args.scope}/rank{rank:02d}'
                if (base/'COMPLETE.json').exists():done+=read(base/'COMPLETE.json')['rows']
                elif (base/'LIVE.json').exists():done+=read(base/'LIVE.json')['done']
            progress(done,128 if args.scope=='real16' else 115434,'S210_S211_A_direct');time.sleep(15)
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
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','merge','launch'])
    p.add_argument('--scope',choices=['DSW','real16','formal'],default='formal')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);a=p.parse_args()
    prepare() if a.action=='prepare' else {'worker':worker,'merge':merge,'launch':launch}[a.action](a)
