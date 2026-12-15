"""Original Nav1 six-head recipe, own TRAIN labels, no inline validation or TEST read.

One training process per device, global batch64. Tail padding has zero valid weight and an explicit global denominator;
valid and executed exposure are recorded independently.
"""
from b21_native_setup_v1 import *
import argparse, math, resource


def proxy(logits):
    import torch
    nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1)
    weighted=torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.)
    return 10*nc+13*dac+6*ddc+weighted


def digest(module):
    h=hashlib.sha256()
    for key,value in sorted(module.state_dict().items()):
        h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main(a):
    native_setup('F_training/'+str(a.rank),'drivor')
    import torch,numpy as np,torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from b8s2_model_v1 import native_parts,KEYS
    torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.perf_counter();cpu=time.process_time();torch.cuda.reset_peak_memory_stats()
    cfg=read(a.config);assert cfg['seed']==20261027 and cfg['K']==32
    run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/a.scope
    assert not (run/f'rank{a.rank:02d}_COST.json').exists()
    meta=read(NV/'resources/DATA.json');train=np.asarray(meta['indices']['TRAIN'],np.int64)
    feedback=read(cfg['feedback']);assert feedback['only_TRAIN']
    assert np.array_equal(np.load(feedback['indices']),train)
    target=np.asarray(np.load(feedback['arrays']['components'],mmap_mode='r').mean(2),np.float32)
    truth=np.asarray(np.load(feedback['arrays']['conditional_marginal'],mmap_mode='r').mean(2)/100,np.float32)
    prediction=read(Path(cfg['workflow_root'])/'predictions'/cfg['name']/'TRAIN_TUNE/COMPLETE.json')
    cached=np.load(prediction['result']['path']);ids=cached['indices'];lookup={int(index):n for n,index in enumerate(ids)}
    assert set(ids)==set(meta['indices']['TRAIN']+meta['indices']['TUNE'])
    preview=cached['trajectories'][[lookup[int(index)] for index in train]]
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
    attention=parts['attention'].requires_grad_(True);heads=parts['heads'].requires_grad_(True)
    frozen={key:digest(parts[key]) for key in ['position','ego']}
    total_parameters=sum(p.numel() for p in parts.parameters())
    with torch.no_grad():
        xq=torch.cat([parts['position'](torch.tensor(preview[j:j+256],device='cuda').flatten(2)).detach() for j in range(0,len(train),256)])
    sceneproof=read(ROOT/'shared_prefix/scenes_v1/COMPLETE.json')
    scene=torch.tensor(np.array(np.load(sceneproof['scene'],mmap_mode='r')[train]),device='cuda')
    ego=torch.tensor(np.array(np.load(sceneproof['ego'],mmap_mode='r')[train]),device='cuda')
    yt=torch.tensor(target,device='cuda');rt=torch.tensor(truth,device='cuda')
    left,right=torch.triu_indices(33,33,1,device='cuda')
    pair_scale=max(1e-5,float((rt[:,left]-rt[:,right]).abs().sum(1).mean()))
    parameters=list(attention.parameters())+list(heads.parameters())
    assert sum(p.numel() for p in parameters)==5800966
    class Joint(torch.nn.Module):
        def __init__(self):super().__init__();self.attention=attention;self.heads=heads
        def forward(self,q,s,e):
            h=self.attention(q,s)+e
            return torch.stack([self.heads[key](h).squeeze(-1) for key in KEYS],-1)
    module=Joint()
    if a.world>1:
        dist.init_process_group('nccl',rank=a.rank,world_size=a.world)
        model=DDP(module,device_ids=[0],broadcast_buffers=False)
    else:model=module
    optimizer=torch.optim.AdamW([dict(params=list(attention.parameters()),lr=1e-5,ratio=1/3),
        dict(params=list(heads.parameters()),lr=3e-5,ratio=1.)],weight_decay=.0001)
    steps_per_epoch=math.ceil(len(train)/64);total=4*steps_per_epoch
    metadata=dict(seed=20261027,epochs=4,global_batch=64,steps_per_epoch=steps_per_epoch,
        pair_scale=pair_scale,native_DrivoR=ref('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth'),
        feedback=ref(cfg['feedback']),behavior_prediction=ref(Path(cfg['workflow_root'])/'predictions'/cfg['name']/'TRAIN_TUNE/COMPLETE.json'),
        frozen_hashes=frozen,updated=['attention','heads'],no_historical_learned_init=True,
        score_weights=dict(NC=10,DAC=13,DDC=6,TTC=14,EP=15,comfort=2),TEST_read=False,
        inline_validation_removed_without_training_RNG_change=True,global_tail_padding_masked_and_recorded=True)
    if a.rank==0:save(run/'INITIALIZATION.json',dict(time=stamp(),**metadata))
    def checkpoint(epoch):
        if a.world>1:dist.barrier()
        weights_digest=digest(module)
        if a.rank==0:
            folder=run/f'epoch{epoch}';folder.mkdir(parents=True,exist_ok=True);path=folder/'weights.pt'
            assert not path.exists();tmp=path.with_suffix('.tmp')
            torch.save(dict(attention={k:v.detach().cpu() for k,v in attention.state_dict().items()},
                heads={k:v.detach().cpu() for k,v in heads.state_dict().items()},optimizer=optimizer.state_dict(),config=cfg),tmp)
            os.link(tmp,path);tmp.unlink();save(folder/'COMPLETE.json',dict(status='COMPLETE_B21_F_EPOCH_WEIGHT',time=stamp(),epoch=epoch,weights=ref(path)))
        save(run/f'epoch{epoch}'/f'rank{a.rank:02d}_FINAL.json',dict(time=stamp(),weights_sha256=weights_digest))
        if a.world>1:dist.barrier()
    checkpoint(0);metrics=[];updates=0;local_exposures=0;executed_exposures=0;trace=[];setup_wall=time.perf_counter()-start
    for epoch in range(1,5):
        order=np.random.default_rng(cfg['seed']+epoch).permutation(len(train))
        if a.steps:order=order[:a.steps*64]
        torch.cuda.synchronize();loop=time.perf_counter();exposures=0;executed=0
        for step,j in enumerate(range(0,len(order),64)):
            global_rows=order[j:j+64];padded=math.ceil(len(global_rows)/a.world)*a.world
            local=np.r_[global_rows,np.repeat(global_rows[0],padded-len(global_rows))][a.rank::a.world]
            valid=np.arange(len(local))*a.world+a.rank<len(global_rows);assert len(local)>0
            ii=torch.tensor(local,device='cuda');optimizer.zero_grad(set_to_none=True)
            logits=model(xq[ii],scene[ii],ego[ii]);scores=proxy(logits)
            bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,yt[ii],reduction='none').mean((1,2))
            gap=rt[ii][:,left]-rt[ii][:,right]
            ranking=(torch.nn.functional.softplus(-(scores[:,left]-scores[:,right])*gap.sign())*gap.abs()).sum(1)/pair_scale
            loss=((bce+ranking)*torch.tensor(valid,device='cuda')).mean()*(a.world*len(local)/len(global_rows));loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            lr=3e-5*(.1+.9*.5*(1+math.cos(math.pi*((epoch-1)*steps_per_epoch+step)/max(total,1))))
            for group in optimizer.param_groups:group['lr']=lr*group['ratio']
            optimizer.step();updates+=1;exposures+=int(valid.sum());local_exposures+=int(valid.sum());executed+=len(local);executed_exposures+=len(local)
            if step%100==0:
                trace.append(dict(epoch=epoch,step=step,loss=float(loss),lr=lr))
                if a.rank==0:
                    save(run/'LIVE.json',dict(time=stamp(),completed=updates,total=total,**trace[-1]),replace=True)
                    progress(updates,total,'B21_F_four_epoch_training')
        torch.cuda.synchronize();elapsed=time.perf_counter()-loop
        metrics.append(dict(epoch=epoch,loop_wall_seconds=elapsed,global_valid_scene_exposures=len(order),
            local_valid_scene_exposures=exposures,local_executed_scene_exposures=executed,
            global_optimizer_updates=math.ceil(len(order)/64),mean_step_seconds=elapsed/math.ceil(len(order)/64),
            global_valid_scenes_per_second=len(order)/elapsed))
        assert frozen=={key:digest(parts[key]) for key in frozen}
        checkpoint(epoch)
    torch.cuda.synchronize()
    save(run/f'rank{a.rank:02d}_COST.json',dict(status='COMPLETE_B21_F_RANK_COST',time=stamp(),rank=a.rank,world=a.world,
        scope=a.scope,wall_seconds=time.perf_counter()-start,setup_wall_seconds=setup_wall,completed_epochs=4,
        training_loop_wall_seconds=sum(m['loop_wall_seconds'] for m in metrics),epoch_metrics=metrics,
        actual_optimizer_updates=updates,actual_local_valid_scene_exposures=local_exposures,
        actual_local_executed_scene_exposures=executed_exposures,candidate_exposures=local_exposures*33,executed_candidate_exposures=executed_exposures*33,
        unique_training_scenes=len(train),updated_parameters=5800966,total_resident_parameters=total_parameters,
        frozen_parameters=total_parameters-5800966,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),CPU_seconds=time.process_time()-cpu,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,trace=trace,
        engineering_only=bool(a.steps),no_TUNE_or_TEST_scores_used_by_training=True))
    if a.world>1:dist.barrier();dist.destroy_process_group()
    print('B21_F_TRAINED',cfg['name'],a.rank,updates,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scope',default='formal')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);p.add_argument('--steps',type=int,default=0);main(p.parse_args())
