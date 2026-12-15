"""Native G-only, deterministic sampling, atomic all-rank RNG/optimizer resume.

One process per GPU, fixed global64 with configurable equivalent microbatch. This entry never waits for
regular validation between epochs; learning-rate pilots use declared endpoints.
"""
from b22_optsft_common_v1 import *
import argparse,concurrent.futures,contextlib,math,multiprocessing,random,resource,socket,subprocess

def rank(a):
    setup(f'train/{a.group}/{a.trial}/{a.scope}/rank{a.rank}')
    import torch,numpy as np,torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from b22_optsft_model_v1 import Model,Reader,scalar_order_randoms
    from b22_model_v2 import Model as NativeModel
    from b22_schedule_v2 import batches,lr_factor as default_lr_factor
    extension=read(a.extension_spec) if a.extension_spec else None
    if extension:
        assert extension['group']==a.group and extension['trial']==a.trial
        assert extension['configuration']==ref(ROOT/'configs'/a.group/(a.trial+'.json'))
        assert extension['preserve_optimizer_RNG_sampling'] and not extension['TEST_used']
    def lr_factor(cfg,update):
        if extension:
            for block in extension['blocks']:
                if block['start_update']<=update<block['end_update']:return block['initial_LR_multiple']
            if update>=extension['blocks'][-1]['end_update']:return extension['blocks'][-1]['initial_LR_multiple']
        return default_lr_factor(cfg,update)
    from b22_v2_cpu_v1 import initialize
    from b22_optsft_cost_v1 import train_flops as counted_training_FLOPs
    def train_flops(kind,counts):return counted_training_FLOPs(kind,counts,microbatch=a.microbatch,backend=a.backend)
    cfg=read(ROOT/'configs'/a.group/(a.trial+'.json'))
    if a.scope.startswith('DSW'):
        cfg=dict(cfg,global_batch=4,updates_per_epoch=32,checkpoints=[2,4,8],schedule_updates=32,
                 target_updates=8,engineering_batch_only_override=True)
    assert a.world in [1,16] and (a.scope.startswith('DSW') or a.world==16)
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(cfg['seed']+a.rank);np.random.seed(cfg['seed']+a.rank);random.seed(cfg['seed']+a.rank)
    if a.world>1:dist.init_process_group('nccl',rank=a.rank,world_size=a.world,timeout=datetime.timedelta(minutes=45))
    run=ROOT/'runs'/a.group/a.trial/a.scope;run.mkdir(parents=True,exist_ok=True)
    task=os.environ.get('COMPUTE_POOL_TASK',str(os.getpid()));attempt=run/'attempts'/task
    if a.attempt_tag:attempt=attempt/a.attempt_tag
    attempt.mkdir(parents=True,exist_ok=True)
    import b22_original_v3 as original_loader
    original_loader.setup=lambda label: setup('optsft_private_cache/'+os.uname().nodename+'/'+a.group+'/'+str(a.rank)+'/'+label)
    hard=read(PARENT/'cold_start'/cfg['source_group']/'hard_mining_v2/COMPLETE.json')['hard'] if cfg['sampling']=='BAL' else None
    reader=Reader(cfg['source_group']);meta=reader.meta
    if a.scope.startswith('DSW'):meta=dict(meta,indices=dict(meta['indices'],TRAIN=read(ROOT/'engineering'/('DSW_PANEL_'+cfg['sampling']+'_V1.json'))['indices']))
    if a.scope.startswith('DSW') and hard is not None:hard=np.intersect1d(hard,meta['indices']['TRAIN']).tolist()
    context=concurrent.futures.ProcessPoolExecutor(cfg['reward_processes_per_rank'],mp_context=multiprocessing.get_context('spawn'),initializer=initialize) if cfg['kind']=='GRPO' else contextlib.nullcontext(None)
    begin=time.monotonic();cpu=time.process_time();starting_update=0;target=a.target or cfg['target_updates']
    with context as reward_pool:
        assert cfg['kind']=='SFT'
        model=(NativeModel if a.backend=='native' else Model)(cfg,reader,reward_pool);params=[p for p in model.parameters() if p.requires_grad]
        assert sum(p.numel() for p in params)==33739011
        optimizer=torch.optim.AdamW(params,lr=cfg['initial_lr'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
        scaler=torch.cuda.amp.GradScaler(init_scale=128.)
        current=0;inherited_seconds=0.;resume=None
        call_counts=dict(executed_scene_calls=0,anchor_calls=0,clip_calls=0,optimizer_updates=0)
        if a.resume:resume=Path(a.resume)
        else:
            available=[read(p) for p in [run/'LATEST.json',run/'recovery/LATEST.json'] if p.exists()]
            if available:resume=Path(max(available,key=lambda r:r['completed_updates'])['weights']['path'])
        if resume:
            assert resume.is_file()
            saved=torch.load(resume,map_location='cpu',weights_only=False,mmap=True)
            assert saved['config']==cfg and saved['world']==a.world
            assert saved['execution']==dict(backend=a.backend,microbatch=a.microbatch)
            model.restore(saved['actor']);optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
            current=saved['completed_updates'];inherited_seconds=saved['cumulative_training_seconds'];rng=saved['rank_rng'][a.rank]
            call_counts=dict(saved['rank_call_counts'][a.rank])
            torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda']);np.random.set_state(rng['numpy']);random.setstate(rng['python']);del saved
        assert current<target;starting_update=current
        ddp=DDP(model,device_ids=[0],broadcast_buffers=False) if a.world>1 else model
        model.frozen=[(p,p._version) for p,_ in model.frozen];model.verify(full=True)
        named=dict(model.named_parameters());names=[n for n,p in named.items() if p.requires_grad]
        probes=list(dict.fromkeys([names[0],names[len(names)//2],names[-1]]))
        before={n:named[n].detach().clone() for n in probes}
        if a.rank==0:save(attempt/'INITIALIZATION.json',dict(status='B22_ACTUAL_NATIVE_HEAD_INITIALIZATION',time=stamp(),config=cfg,
                source=ref(ROOT/'configs'/a.group/(a.trial+'.json')),world=a.world,target=target,inherited=current,
                manifest=model.manifest,execution=dict(backend=a.backend,microbatch=a.microbatch),recovery_interval_updates=a.recovery_interval,extension_spec=ref(a.extension_spec) if extension else None,reference_fixed_original_IL=cfg['kind']=='GRPO',original_or_own_checkpoint_only=True))
        local=cfg['global_batch']//a.world;assert cfg['global_batch']%a.world==0 and local==4
        assert a.microbatch in [1,2,4] and (a.backend!='native' or a.microbatch==1)
        trace=(attempt/f'rank{a.rank:02d}_UPDATES.jsonl').open('a',buffering=1)
        exposure=(attempt/f'rank{a.rank:02d}_EXPOSURE.jsonl').open('a',buffering=1)
        epoch_cache=None;batch_cache=None;valid_exposure=0;padded_exposure=0;all_updates=[];reward_CPU_seconds=0.
        def load(update):
            nonlocal epoch_cache,batch_cache
            epoch,offset=divmod(update,cfg['updates_per_epoch'])
            if epoch_cache!=epoch:batch_cache=batches(cfg,meta,epoch,hard);epoch_cache=epoch
            b=batch_cache[offset];slots=list(range(a.rank,cfg['global_batch'],a.world));ids=[b['indices'][j] for j in slots]
            valid=[j<b['valid_count'] for j in slots]
            return ids,valid,b['valid_count'],[reader.batch([i],GT=cfg['kind']=='SFT') for i in ids]
        def checkpoint(update,recovery=False):
            model.verify(full=True)
            rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
            rngs=[None]*a.world
            if a.world>1:dist.all_gather_object(rngs,rng)
            else:rngs=[rng]
            rank_counts=[None]*a.world
            if a.world>1:dist.all_gather_object(rank_counts,dict(call_counts))
            else:rank_counts=[dict(call_counts)]
            h=hashlib.sha256()
            for n in probes:h.update(named[n].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            hashes=[None]*a.world
            if a.world>1:dist.all_gather_object(hashes,h.hexdigest())
            else:hashes=[h.hexdigest()]
            assert len(set(hashes))==1,hashes
            slot=(update//max(1,a.recovery_interval))%2
            path=run/'recovery'/f'SLOT{slot}_{task}.pt' if recovery else run/'checkpoints'/f'U{update:08d}_{task}.pt'
            if a.rank==0:
                path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
                torch.save(dict(actor=model.actor_state(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),rank_rng=rngs,
                    config=cfg,execution=dict(backend=a.backend,microbatch=a.microbatch),world=a.world,completed_updates=update,epoch=update//cfg['updates_per_epoch'],epoch_offset=update%cfg['updates_per_epoch'],
                    scheduler=dict(global_update=update,next_factor=lr_factor(cfg,update),extension_spec=ref(a.extension_spec) if extension else None),sampling=dict(seed=cfg['seed'],cursor=update),
                    rank_call_counts=rank_counts,
                    cumulative_training_seconds=inherited_seconds+time.monotonic()-begin,reference_original_IL_digest=getattr(model,'reference_hash',None)),tmp)
                if recovery:os.replace(tmp,path)
                else:os.link(tmp,path);tmp.unlink()
                receipt=dict(status='COMPLETE_B22_RECOVERY_ONLY_NO_MODEL_SELECTION' if recovery else 'COMPLETE_B22_FULL_RECOVERY_CHECKPOINT',time=stamp(),weights=ref(path),completed_updates=update,
                    synchronized_probe_hash=hashes[0],world=a.world,config=ref(ROOT/'configs'/a.group/(a.trial+'.json')),
                    cumulative_training_FLOPs=train_flops(cfg['kind'],{k:sum(v[k] for v in rank_counts) for k in call_counts}))
                if recovery:
                    receipt.update(recovery_only=True,normal_validation_checkpoint=False,temporary_rolling_slots_per_task=2)
                    save(run/'recovery'/f'SLOT{slot}_{task}.json',receipt,replace=True)
                    save(run/'recovery/LATEST.json',receipt,replace=True)
                else:
                    save(run/'checkpoints'/f'U{update:08d}_{task}.json',receipt)
                    save(run/'LATEST.json',receipt,replace=True)
            if a.world>1:dist.barrier()
            return path
        loop=time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(1) as prefetch:
            pending=prefetch.submit(load,current)
            while current<target:
                ids,valid,global_valid,items=pending.result()
                if current+1<target:pending=prefetch.submit(load,current+1)
                for g in optimizer.param_groups:g['lr']=cfg['initial_lr']*lr_factor(cfg,current)
                torch_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
                for retry in range(12):
                    if retry:torch.set_rng_state(torch_rng);torch.cuda.set_rng_state(cuda_rng)
                    optimizer.zero_grad(set_to_none=True)
                    call_counts['executed_scene_calls']+=len(items)
                    details=[];losses_all=[]
                    if a.backend=='native':
                        for j,(item,good) in enumerate(zip(items,valid)):
                            sync=ddp.no_sync() if a.world>1 and j+1<len(items) else contextlib.nullcontext()
                            with sync:
                                loss=ddp(item);flag=torch.isfinite(loss).to(torch.int32)
                                if a.world>1:dist.all_reduce(flag,op=dist.ReduceOp.MIN)
                                assert flag.item()==1,('nonfinite_loss',current,a.rank)
                                scaler.scale(loss*(a.world/global_valid if good else 0.)).backward()
                            losses_all.append(loss.detach())
                    else:
                        batch={k:torch.cat([item[k] for item in items]).cuda(non_blocking=True) for k in ['z','aux','GT']}
                        noise,times=scalar_order_randoms(model.head,batch['GT']);batch.update(noise=noise,timesteps=times)
                        for start in range(0,local,a.microbatch):
                            stop=start+a.microbatch;last_chunk=stop==local
                            sync=ddp.no_sync() if a.world>1 and not last_chunk else contextlib.nullcontext()
                            with sync:
                                losses=ddp({k:v[start:stop] for k,v in batch.items()})
                                mask=torch.tensor(valid[start:stop],device='cuda',dtype=losses.dtype)
                                scaler.scale((losses*mask).sum()*(a.world/global_valid)).backward()
                            losses_all.extend(losses.detach().unbind())
                    scaler.unscale_(optimizer);gradient_tensor=torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'])
                    call_counts['clip_calls']+=1
                    flags=torch.stack([torch.isfinite(torch.stack(losses_all)).all(),torch.isfinite(gradient_tensor)]).to(torch.int32)
                    if a.world>1:dist.all_reduce(flags,op=dist.ReduceOp.MIN)
                    finite_values=flags.cpu().tolist();assert finite_values[0],('nonfinite_loss',current,a.rank)
                    stats=torch.cat([torch.stack(losses_all),gradient_tensor[None]]).cpu().tolist();gradient=stats[-1]
                    details=[dict(valid=good,loss=v,native_GT_diffusion_loss=v) for good,v in zip(valid,stats[:-1])]
                    if finite_values[1]:scaler.step(optimizer);scaler.update();call_counts['optimizer_updates']+=1;break
                    old_scale=scaler.get_scale();scaler.update(new_scale=old_scale/2)
                    save(attempt/'overflows'/f'rank{a.rank:02d}_U{current:08d}_R{retry:02d}.json',dict(time=stamp(),update=current,synchronized_no_update=True,scale=old_scale))
                else:raise RuntimeError(('repeated_nonfinite_gradient',current))
                current+=1;valid_exposure+=sum(valid);padded_exposure+=len(valid)-sum(valid)
                model.verify()
                record=dict(time=stamp(),update=current,gradient=gradient,lr=optimizer.param_groups[0]['lr'],AMP_retries=retry,
                    current_snapshot=getattr(model,'snapshot',None),seconds=time.monotonic()-loop,details=details)
                trace.write(json.dumps(record,allow_nan=False)+'\n')
                exposure.write(json.dumps(dict(update=current,indices=ids,valid=valid))+'\n')
                all_updates.append(dict(update=current,gradient=gradient,valid=sum(valid),retries=retry))
                if a.recovery_interval and current%a.recovery_interval==0:checkpoint(current,recovery=True)
                if current in cfg['checkpoints'] or current%cfg['updates_per_epoch']==0 or current==target:checkpoint(current)
                if a.rank==0 and (current%8==0 or current==target):
                    save(run/'LIVE.json',dict(status='B22_NATIVE_TRAINING',time=stamp(),update=current,target=target,
                        world=a.world,seconds=time.monotonic()-loop,latest_loss=record['details'][-1]['loss'],last_gradient=gradient,
                        actual_global_valid=global_valid,learning_rate=record['lr']),replace=True)
            trace.close();exposure.close()
        last=read(run/'LATEST.json') if a.rank==0 else None
        children=resource.getrusage(resource.RUSAGE_CHILDREN)
        receipt=dict(rank=a.rank,physical_device=os.getenv('B22_PHYSICAL_DEVICE'),world=a.world,completed_updates=current,
            actual_updates=current-starting_update,valid_scene_exposures=valid_exposure,padded_scene_exposures=padded_exposure,
            probe_max_changes={n:float((named[n].detach()-v).abs().max()) for n,v in before.items()},frozen_modules_verified=True,
            wall_seconds=time.monotonic()-begin,training_loop_seconds=time.monotonic()-loop,
            parent_CPU_seconds=time.process_time()-cpu,reward_child_CPU_seconds=children.ru_utime+children.ru_stime,
            measured_reward_simulation_CPU_seconds=reward_CPU_seconds,
            CPU_scope='parent body plus per-reward process_time; process imports/startup remain a declared lower-bound omission',
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            manifest=model.manifest,updates=all_updates)
        receipt['cumulative_training_FLOPs']=train_flops(cfg['kind'],call_counts)
        save(attempt/f'rank{a.rank:02d}_COMPLETE.json',receipt)
        results=[None]*a.world
        if a.world>1:dist.all_gather_object(results,receipt)
        else:results=[receipt]
        if a.rank==0:
            assert sum(r['valid_scene_exposures'] for r in results)>0 and all(r['frozen_modules_verified'] for r in results)
            assert any(v>0 for r in results for v in r['probe_max_changes'].values())
            save(attempt/'COMPLETE.json',dict(status='COMPLETE_B22_NATIVE_HEAD_TRAIN_SEGMENT',time=stamp(),group=a.group,trial=a.trial,scope=a.scope,
                world=a.world,completed_updates=current,starting_update=starting_update,weights=last['weights'],ranks=results,
                no_validation_barrier=True,initialization=ref(attempt/'INITIALIZATION.json'),
                rank0_body_GPU_hours_lower_bound=a.world*(time.monotonic()-begin)/3600,
                allocated_GPU_hours_source='public task start/end, assembled by cost ledger after task completion',search_only=cfg['search_only']))
        if a.world>1:dist.barrier();dist.destroy_process_group()
    print('B22_NATIVE_HEAD_RANK_COMPLETE',a.group,a.trial,a.rank,current,flush=True)

def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    task=os.environ.get('COMPUTE_POOL_TASK',str(os.getpid()));folder=ROOT/'resources/train_launches'/a.group/a.trial/a.scope/task
    if a.attempt_tag:folder=folder/a.attempt_tag
    folder.mkdir(parents=True,exist_ok=False);children=[]
    try:
        for rank_id,device in enumerate(devices):
            log=(folder/f'rank{rank_id:02d}.log').open('x')
            cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--group',a.group,'--trial',a.trial,'--scope',a.scope,'--rank',str(rank_id),'--world','16','--target',str(a.target)]
            cmd+=['--recovery-interval',str(a.recovery_interval),'--microbatch',str(a.microbatch),'--backend',a.backend,'--attempt-tag',a.attempt_tag]
            if a.resume:cmd+=['--resume',a.resume]
            if a.extension_spec:cmd+=['--extension-spec',a.extension_spec]
            child=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,B22_PHYSICAL_DEVICE=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port)),stdout=log,stderr=subprocess.STDOUT)
            children.append((child,log,rank_id))
        while any(c.poll() is None for c,_,_ in children):
            failures=[(r,c.returncode) for c,_,r in children if c.poll() not in [None,0]]
            if failures:raise RuntimeError(failures)
            path=ROOT/'runs'/a.group/a.trial/a.scope/'LIVE.json'
            if path.exists():
                d=read(path);progress(d['update'],d['target'],'b22_train_'+a.group+'_'+a.trial+'_'+a.scope)
            time.sleep(10)
        assert all(c.returncode==0 for c,_,_ in children)
    finally:
        for child,_,_ in children:
            if child.poll() is None:child.terminate()
        for child,log,_ in children:
            try:child.wait(timeout=60)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            log.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['rank','pool']);p.add_argument('--group',required=True)
    p.add_argument('--trial',default='LR1');p.add_argument('--scope',default='pilot');p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world',type=int,default=1);p.add_argument('--target',type=int,default=0);p.add_argument('--resume',default='')
    p.add_argument('--extension-spec',default='');p.add_argument('--microbatch',type=int,default=4);p.add_argument('--backend',choices=['native','optimized'],default='optimized')
    p.add_argument('--recovery-interval',type=int,default=0);p.add_argument('--attempt-tag',default='')
    a=p.parse_args();assert a.recovery_interval>=0
    assert not a.attempt_tag or (a.attempt_tag.replace('_','').replace('-','').isalnum())
    rank(a) if a.action=='rank' else pool(a)
