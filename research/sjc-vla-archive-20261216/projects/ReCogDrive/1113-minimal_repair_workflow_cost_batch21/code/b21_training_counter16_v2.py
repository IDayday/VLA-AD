"""Actual distributed global batches; same initialization/state and low-cost counters."""
from b21_native_setup_v1 import *
import argparse,math,subprocess

def rank(a):
    native_setup('training_counter16/'+a.kind+'/'+str(a.rank),'legacy' if a.kind=='A' else 'drivor')
    import torch,numpy as np,torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from b21_short_bench_v2 import benchmark
    torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dist.init_process_group('nccl',rank=a.rank,world_size=a.world)
    cfg=core_config('B21_COUNTER16_'+a.kind)
    if a.kind=='A':
        from b13_v1_core import Data,make_model
        data=Data(cfg);ids=list(map(int,data.ids[:32][a.rank::16]));assert len(ids)==2
        e={k:v.cuda() for k,v in data.batch(ids).items()};model=make_model(cfg).cuda()
        params=[p for p in model.bridge.parameters() if p.requires_grad];assert sum(p.numel() for p in params)==33742467
        opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.0001);ddp=DDP(model,device_ids=[0],broadcast_buffers=False)
        def loss_fn():return 16*(ddp(e)['endpoints'][:,:,-1]-e['target']).square().mean()
        updates=32;exposures=2;calls=3
    else:
        from b8s2_model_v1 import native_parts,KEYS
        spec=read(REPRO/'METHOD_SPEC.json');ini=read(Path(spec['final']['scorer']['path']).parents[1]/'INITIALIZATION.json')
        prediction=read(ini['behavior_prediction']['path']);payload=np.load(prediction['result']['path'])
        ids=read(NV/'resources/DATA.json')['indices']['TRAIN'][:4*a.world][a.rank::a.world];assert len(ids)==4
        parts,_=native_parts();parts.cuda().eval().requires_grad_(False);attention=parts['attention'].requires_grad_(True);heads=parts['heads'].requires_grad_(True)
        model=torch.nn.ModuleDict(dict(attention=attention,heads=heads));params=list(model.parameters());assert sum(p.numel() for p in params)==5800966
        with torch.no_grad():q=parts['position'](torch.tensor(payload['trajectories'][ids],device='cuda').flatten(2)).detach()
        base=W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1'
        scene=torch.tensor(np.array(np.load(base/'scene.npy',mmap_mode='r')[ids,:16]),device='cuda');ego=torch.tensor(np.array(np.load(base/'ego.npy',mmap_mode='r')[ids]),device='cuda')
        proof=read(cfg['feedback']);components=np.load(proof['arrays']['components'],mmap_mode='r');marginal=np.load(proof['arrays']['conditional_marginal'],mmap_mode='r')
        labels=torch.tensor(np.asarray(components[ids].mean(2),np.float32),device='cuda');truth=torch.tensor(np.asarray(marginal[ids].mean(2)/100,np.float32),device='cuda')
        left,right=torch.triu_indices(33,33,1,device='cuda');gap=truth[:,left]-truth[:,right]
        normalizer=gap.abs().sum(1).sum();dist.all_reduce(normalizer);scale=max(1e-5,float(normalizer/(4*a.world)))
        class Joint(torch.nn.Module):
            def __init__(self):super().__init__();self.modules_=model
            def forward(self,q_input,scene_input,ego_input):
                h=self.modules_['attention'](q_input,scene_input)+ego_input;return torch.stack([self.modules_['heads'][k](h).squeeze(-1) for k in KEYS],-1)
        joint=Joint();ddp=DDP(joint,device_ids=[0],broadcast_buffers=False)
        opt=torch.optim.AdamW([dict(params=list(attention.parameters()),lr=1e-5),dict(params=list(heads.parameters()),lr=3e-5)],weight_decay=.0001)
        def loss_fn():
            logits=ddp(q,scene,ego);nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1)
            scores=10*nc+13*dac+6*ddc+torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.)
            bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels,reduction='none').mean((1,2))
            ranking=(torch.nn.functional.softplus(-(scores[:,left]-scores[:,right])*gap.sign())*gap.abs()).sum(1)/scale
            return (bce+ranking).mean()
        updates=256;exposures=4;calls=0
    def step():
        opt.zero_grad(set_to_none=True);loss=loss_fn();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();return loss
    result=benchmark(model,opt,step,updates,exposures,33,calls)
    save(ROOT/f'engineering/{"training_counter16_F_recovery_v2" if a.world==16 else "training_counter_F_DSW_v2"}/{a.kind}/rank{a.rank:02d}.json',dict(status='COMPLETE_B21_TRAINING_COUNTER16_RANK',time=stamp(),
        rank=a.rank,world=a.world,kind=a.kind,indices=ids,updated_parameters=sum(p.numel() for p in params),benchmark=result,
        peak_GPU_bytes=torch.cuda.max_memory_allocated(),no_production_weight_created=True,panel_normalizer_only_for_engineering=a.kind=='F'))
    dist.barrier();dist.destroy_process_group()

def pool(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==16
    folder=ROOT/'engineering/training_counter16_F_recovery_v2';folder.mkdir(parents=True,exist_ok=False)
    for number,kind in enumerate(['F']):
        children=[]
        for rank,device in enumerate(devices):
            log=(folder/f'{kind}_rank{rank:02d}.log').open('x');env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(24210+number))
            child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--rank',str(rank),'--kind',kind],env=env,stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
        errors=[]
        for child,log,rank in children:
            rc=child.wait();log.close()
            if rc:errors.append(dict(kind=kind,rank=rank,exit_code=rc))
        assert not errors,errors
    import numpy as np
    results={}
    for kind in ['A','F']:
        source=(ROOT/'engineering/training_counter16_v1') if kind=='A' else folder
        rows=[read(source/f'{kind}/rank{rank:02d}.json') for rank in range(16)];counts=[];ratios=[]
        assert len({i for r in rows for i in r['indices']})==(32 if kind=='A' else 64)
        for row in rows:
            assert all(p['weight_digest_equal'] and p['loss_error']==0 for p in row['benchmark']['parity'])
        for repeat in range(3):
            for enabled in [False,True]:
                digests={next(x for x in row['benchmark']['rows'] if x['repeat']==repeat and x['enabled']==enabled)['weight_digest'] for row in rows}
                assert len(digests)==1,(kind,repeat,enabled,'distributed final weights differ')
            blocks=[next(x for x in row['benchmark']['rows'] if x['repeat']==repeat and x['enabled']==on) for on in [False,True] for row in rows]
            off=max(x['seconds'] for x in blocks[:16]);on=max(x['seconds'] for x in blocks[16:]);ratios.append(on/off-1.)
        median=float(np.median(ratios));assert median<=.02,(kind,ratios)
        results[kind]=dict(global_batch=32 if kind=='A' else 64,paired_extra_fractions=ratios,median_extra_fraction=median,
            all_rank_weight_and_loss_parity=True,rank_receipts=[ref(source/f'{kind}/rank{rank:02d}.json') for rank in range(16)])
    save(ROOT/'engineering/TRAINING_COUNTER_REAL16_V1.json',dict(status='PASS_B21_TRUE16_A_F_GRADIENT_PARITY_AND_LOW_COUNTER_OVERHEAD',time=stamp(),results=results,
        real_world16_distributed_training=True,engineering_only=True,not_formal_A_or_F_weights=True))
    print('B21_A_F_COUNTER_TRUE16_PASS',{k:v['median_extra_fraction'] for k,v in results.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['rank','pool']);p.add_argument('--kind',choices=['A','F']);p.add_argument('--rank',type=int);p.add_argument('--world',type=int,default=16);a=p.parse_args();globals()[a.action](a)
