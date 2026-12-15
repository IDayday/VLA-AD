"""Single-policy native G5 evaluation; each checkpoint regenerates all five noises."""
from b22_optsft_common_v1 import *
sys.path.insert(0,str(PARENT/'code'))
sys.path.insert(0,str(ROOT/'code'))
import argparse,concurrent.futures,resource,subprocess

def restore(head,weights):
    import torch
    if weights is None:return
    value=torch.load(weights['path'],map_location='cpu',weights_only=False,mmap=True)
    named=dict(head.named_parameters())
    expected={n for n in named if not n.startswith(('feature_encoder.','eta.'))}
    state={n.removeprefix('head.'):v for n,v in value['actor'].items()}
    assert set(state)==expected
    with torch.no_grad():
        for n,v in state.items():named[n].copy_(v)

def worker(a):
    setup(f'eval/{a.group}/{a.name}/{a.rank}')
    import torch,numpy as np
    from b22_original_v3 import load_head
    from b22_model_v1 import Reader
    from b10_driver_teacher import sample_chain
    torch.set_num_threads(1);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    import b22_original_v3 as original_loader
    original_loader.setup=lambda label: setup('optsft_eval_private_cache/'+os.uname().nodename+'/'+a.group+'/'+str(a.rank)+'/'+label)
    spec=read(a.spec);head=load_head();restore(head,spec.get('weights'));reader=Reader('B22-SFT-'+a.group.rsplit('-',1)[-1],scope=a.cache_scope)
    folder=ROOT/'evaluation'/a.group/a.name/f'rank{a.rank:03d}';folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'COMPLETE.json').exists()
    ids=spec['indices'][a.rank::a.world];begin=time.monotonic();cpu=time.process_time()
    trajectories=np.zeros((len(ids),5,8,3),np.float32)
    def fetch(i):return reader.one(i)
    with concurrent.futures.ThreadPoolExecutor(1) as prefetch:
        pending=prefetch.submit(fetch,ids[0]) if ids else None
        for j,i in enumerate(ids):
            item=pending.result()
            if j+1<len(ids):pending=prefetch.submit(fetch,ids[j+1])
            z=torch.from_numpy(item['z']).pin_memory()[None].cuda(non_blocking=True)
            aux=torch.from_numpy(item['aux']).pin_memory()[None].cuda(non_blocking=True)
            with torch.no_grad():
                for n in range(5):
                    _,traj=sample_chain(head,z,aux,reader.meta['rows'][i]['token'],noise=n)
                    trajectories[j,n]=traj.float().cpu().numpy()
            if (j+1)%16==0 or j+1==len(ids):save(folder/'LIVE.json',dict(time=stamp(),done=j+1,total=len(ids)),replace=True)
    assert np.isfinite(trajectories).all()
    artifact=npz(folder/'TRAJECTORIES.npz',indices=np.asarray(ids,np.int64),trajectories=trajectories)
    save(folder/'COMPLETE.json',dict(status='COMPLETE_B22_NATIVE_POLICY_PREDICTIONS_RANK',time=stamp(),group=a.group,
        name=a.name,rank=a.rank,world=a.world,physical_device=os.getenv('B22_PHYSICAL_DEVICE'),scenes=len(ids),
        artifact=artifact,weights=spec.get('weights'),cache_scope=a.cache_scope,
        wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        final_sampler='original G5 scalar, FP32, 20261008 per-token S0-S4',no_reference_or_training_rollout_sampler=True))
    print('B22_EVAL_RANK_COMPLETE',a.group,a.name,a.rank,len(ids),flush=True)

def pool(a):
    import numpy as np
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16 and a.processes in [2,3,4]
    spec=read(a.spec)
    if spec.get('weights'):assert sha(spec['weights']['path'])==spec['weights']['sha256']
    folder=ROOT/'resources/eval_launches'/a.group/a.name;folder.mkdir(parents=True,exist_ok=False)
    world=len(devices)*a.processes;children=[];begin=time.monotonic()
    try:
        for rank_id in range(world):
            device=devices[rank_id%16];log=(folder/f'rank{rank_id:03d}.log').open('x')
            cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--group',a.group,'--name',a.name,
                 '--spec',a.spec,'--rank',str(rank_id),'--world',str(world),'--cache-scope',a.cache_scope]
            children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,B22_PHYSICAL_DEVICE=device),stdout=log,stderr=subprocess.STDOUT),log,rank_id))
        while any(p.poll() is None for p,_,_ in children):
            failed=[(k,p.returncode) for p,_,k in children if p.poll() not in [None,0]]
            if failed:raise RuntimeError(failed)
            done=0
            for _,_,k in children:
                path=ROOT/'evaluation'/a.group/a.name/f'rank{k:03d}'/'LIVE.json'
                if path.exists():done+=read(path)['done']
            progress(done,len(spec['indices']),'b22_eval_'+a.group+'_'+a.name);time.sleep(10)
        assert all(p.returncode==0 for p,_,_ in children)
        receipts=[read(ROOT/'evaluation'/a.group/a.name/f'rank{k:03d}/COMPLETE.json') for k in range(world)]
        assert len({v['physical_device'] for v in receipts})==16
        output=np.zeros((len(spec['indices']),5,8,3),np.float32);mapping={i:j for j,i in enumerate(spec['indices'])};seen=set()
        for r in receipts:
            d=np.load(r['artifact']['path'])
            for i,traj in zip(d['indices'],d['trajectories']):
                i=int(i);assert i in mapping and i not in seen;seen.add(i);output[mapping[i]]=traj
        assert seen==set(spec['indices'])
        path=ROOT/'evaluation'/a.group/a.name
        artifact=npz(path/'TRAJECTORIES.npz',indices=np.asarray(spec['indices'],np.int64),trajectories=output)
        save(path/'COMPLETE.json',dict(status='COMPLETE_B22_NATIVE_POLICY_PREDICTIONS',time=stamp(),group=a.group,name=a.name,
            weights=spec.get('weights'),spec=ref(a.spec),scenes=len(seen),noises=5,actual_devices=16,world=world,
            artifact=artifact,rank_receipts=[str(path/f'rank{k:03d}/COMPLETE.json') for k in range(world)],
            wall_seconds=time.monotonic()-begin,allocated_GPU_hours_lower_bound=16*(time.monotonic()-begin)/3600,
            full_allocated_cost_use_public_task_start_end=True))
    finally:
        for child,_,_ in children:
            if child.poll() is None:child.terminate()
        for child,log,_ in children:
            try:child.wait(timeout=60)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            log.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--group',required=True)
    p.add_argument('--name',required=True);p.add_argument('--spec',required=True);p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world',type=int,default=1);p.add_argument('--processes',type=int,default=4);p.add_argument('--cache-scope',default='formal')
    a=p.parse_args();worker(a) if a.action=='worker' else pool(a)
