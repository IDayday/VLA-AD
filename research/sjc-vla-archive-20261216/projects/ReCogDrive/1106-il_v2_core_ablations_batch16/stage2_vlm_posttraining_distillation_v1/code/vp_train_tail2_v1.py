"""Second finite continuation, only after full-TUNE review; cosine 0.01 to 0.001."""
from vp_common_v2 import *
import argparse,math,socket,subprocess,random,concurrent.futures,multiprocessing,contextlib

def batch_order(cfg,data,segment,steps):
    import numpy as np
    rng=np.random.default_rng(cfg['seed']+segment*100003);real=data['real'];B=cfg['global_batch'];order=rng.permutation(len(real));cursor=0
    for step in range(steps):
        nh=B//2 if cfg['sampling']=='H50' else 0;batch=[]
        for _ in range(B-nh):
            if cursor==len(order):order=rng.permutation(len(real));cursor=0
            batch.append(dict(real[int(order[cursor])],sampling_origin='NAT'));cursor+=1
        batch += [dict(real[int(j)],sampling_origin='HARD') for j in rng.choice(data['hard_offsets'],nh,replace=True)]
        yield [batch[int(j)] for j in rng.permutation(B)]

def frozen_digest(model):
    import torch
    h=hashlib.sha256()
    for p,_ in model.frozen:h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()

def rank(a):
    setup(f'train/{a.experiment}/{a.scope}/{a.segment}/{a.rank}')
    import torch,numpy as np,torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from vp_model_v3 import Model,Reader
    from vp_reward_v2 import reward_init
    cfg=read(ROOT/'configs'/f'{a.experiment}.json')
    if cfg['kind']=='HT':
        proof=read(ROOT/'acceptance/HT_CALIBRATION_V1.json');cfg=dict(cfg,lambda_T=proof['lambda_T'],lambda_HT_requires_calibration=False)
    if a.tail_config:
        tail=read(a.tail_config);assert tail['experiment']==a.experiment
        assert tail['start_segment']==9 and tail['segments']==3 and tail['start_factor']==.01 and tail['end_factor']==.001
        assert tail['start_segment']<=a.segment<tail['start_segment']+tail['segments']
        cfg=dict(cfg,continuation_tail=tail)
    assert a.world in [1,16] and (a.world==16 or a.scope!='formal')
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(SEED+a.rank);np.random.seed(SEED+a.rank);random.seed(SEED+a.rank)
    if a.world>1:dist.init_process_group('nccl',rank=a.rank,world_size=a.world,timeout=datetime.timedelta(minutes=40))
    data=read(ROOT/'manifests/DATA.json');reader=Reader();steps=a.steps or cfg['segment_steps']
    run=ROOT/'runs'/a.experiment/a.scope/f'segment{a.segment:02d}';run.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=reward_init) as scorers:
        model=Model(cfg,scorers);params=[p for p in model.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(model.optimizer_groups(),betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
        scaler=torch.cuda.amp.GradScaler(init_scale=128.)
        begin=a.segment*cfg['segment_steps'];start_step=0
        prior=Path(a.resume or a.previous) if (a.resume or a.previous) else ROOT/'runs'/a.experiment/a.scope/f'segment{a.segment-1:02d}/weights.pt'
        if a.resume or a.segment:
            state=torch.load(prior,map_location='cpu',weights_only=False)
            previous_cfg=dict(state['config']);current_cfg=dict(cfg)
            previous_cfg.pop('continuation_tail',None);current_cfg.pop('continuation_tail',None)
            assert previous_cfg==current_cfg
            if a.tail_config and a.segment==tail['start_segment'] and not a.resume:
                assert ref(prior)==tail['predecessor_weights']
            model.restore_actor(state['actor']);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
            if a.resume:
                assert state['segment']==a.segment;start_step=state['next_step']
            else:assert state['completed_updates']==begin
            rng=state['rank_rng'][a.rank];torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda']);np.random.set_state(rng['numpy']);random.setstate(rng['python'])
        before=frozen_digest(model)
        ddp=DDP(model,device_ids=[0],broadcast_buffers=False) if a.world>1 else model
        after=frozen_digest(model);assert before==after
        model.frozen=[(p,p._version) for p,_ in model.frozen];model.verify()
        if a.rank==0:save(run/'INITIALIZATION.json',dict(status='PASS_VLM_TRAINING_INITIALIZATION',config=cfg,world=a.world,manifest=model.manifest,frozen_digest=before,initial_head=model.initial_head),replace=bool(a.resume))
        accumulation=cfg['global_batch']//a.world;assert accumulation*a.world==cfg['global_batch']
        batchlist=list(batch_order(cfg,data,a.segment,steps));hard=set(data['hard_offsets']);hardtokens={data['real'][j]['token'] for j in hard}
        if a.segment==0 and not a.resume:
            first=reader.one(batchlist[0][a.rank])
            with torch.no_grad():
                hidden,_=model.hidden(first['features']);hidden_error=float((hidden[0]-first['base'].cuda()).abs().max())
                prediction=model.trajectory(hidden,first['aux'][None].cuda(),first['row']['token'])
                expected=reader.plans[first['row']['global_index'],0,0]
                trajectory_error=float(np.max(abs(prediction.cpu().numpy()-expected)))
                assert hidden_error<1e-4 and trajectory_error<2e-4,(hidden_error,trajectory_error)
            save(run/f'rank{a.rank:02d}_E0.json',dict(status='PASS_ACTUAL_DEVICE_VLM_AND_G5_E0',hidden_error=hidden_error,trajectory_error=trajectory_error,token=first['row']['token']))
            del first,hidden,prediction
        exposures=dict(total=0,hard_actual=0,source_NAT=0,source_HARD=0);exposure_rows=[];trace=[];began=time.monotonic();actual=0
        def checkpoint(path,next_step):
            model.verify();rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
            states=[None]*a.world
            if a.world>1:dist.all_gather_object(states,rng)
            else:states=[rng]
            actor=model.actor_state();h=hashlib.sha256()
            for n,v in actor.items():h.update(n.encode());h.update(v.contiguous().view(torch.uint8).numpy().tobytes())
            hashes=[None]*a.world
            if a.world>1:dist.all_gather_object(hashes,h.hexdigest())
            else:hashes=[h.hexdigest()]
            assert len(set(hashes))==1,hashes
            if a.rank==0:
                assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
                torch.save(dict(actor=actor,optimizer=opt.state_dict(),scaler=scaler.state_dict(),rank_rng=states,config=cfg,segment=a.segment,next_step=next_step,completed_updates=begin+next_step,actor_digest=h.hexdigest()),tmp)
                os.link(tmp,path);tmp.unlink();save(run/'LATEST.json',dict(weights=str(path),next_step=next_step,segment=a.segment,time=stamp()),replace=True)
            if a.world>1:dist.barrier()
            return h.hexdigest()
        for step in range(start_step,steps):
            opt.zero_grad(set_to_none=True);items=batchlist[step][a.rank::a.world]
            rate=cfg['lr_minimum_ratio']+(1-cfg['lr_minimum_ratio'])*.5*(1+math.cos(math.pi*min(begin+step,cfg['segment_steps']*cfg['first_segments'])/(cfg['segment_steps']*cfg['first_segments'])))
            if a.tail_config:
                tailstep=(a.segment-tail['start_segment'])*cfg['segment_steps']+step
                length=tail['segments']*cfg['segment_steps']
                rate=tail['end_factor']+(tail['start_factor']-tail['end_factor'])*.5*(1+math.cos(math.pi*tailstep/(length-1)))
            for g in opt.param_groups:g['lr']=g['initial_lr']*rate
            logs=[]
            for j,row in enumerate(items):
                item=reader.one(row);n=(a.segment+seed(row['token'],0)%5)%5
                context=ddp.no_sync() if a.world>1 and j+1<len(items) else contextlib.nullcontext()
                with context:
                    torch.manual_seed(SEED+(begin+step)*1009+a.rank*17+j)
                    loss=ddp(item,n);assert torch.isfinite(loss)
                    scaler.scale(loss/accumulation).backward()
                exposures['total']+=1;exposures['hard_actual']+=int(row['token'] in hardtokens);exposures['source_'+row['sampling_origin']]+=1;exposure_rows.append([row['global_index'],int(row['sampling_origin']=='HARD')])
                logs.append(dict(loss=float(loss.detach()),**model.details));del item,loss
            scaler.unscale_(opt);gradient=float(torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'],error_if_nonfinite=True))
            langgrad=sum(float(p.grad.float().square().sum()) for n,p in model.named_parameters() if n.startswith('backbone.') and p.requires_grad and p.grad is not None)**.5
            oldscale=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=oldscale
            actual+=1;model.verify()
            if a.rank==0:
                entry=dict(step=begin+step+1,segment_step=step+1,loss=sum(v['loss'] for v in logs)/len(logs),gradient=gradient,language_gradient=langgrad,lr_factor=rate,seconds=time.monotonic()-began,microbatch_losses=logs)
                if step%10==0 or step+1==steps:
                    trace.append(entry);save(run/'LIVE.json',dict(status='TRAINING',completed=step+1,total=steps,time=stamp(),**entry),replace=True);progress(step+1,steps,'vlm_'+a.experiment+'_seg'+str(a.segment))
            if (step+1)%128==0 and step+1<steps:checkpoint(run/'checkpoints'/f'step{step+1:06d}.pt',step+1)
        actorhash=checkpoint(run/'weights.pt',steps)
        exposure_file=atomic_npy(run/f'rank{a.rank:02d}_EXPOSURE.npy',np.asarray(exposure_rows,np.int64))
        stats=dict(exposure_file=exposure_file,rank=a.rank,actual_updates=actual,exposure=exposures,seconds=time.monotonic()-began,peak_GiB=torch.cuda.max_memory_allocated()/2**30,actor_digest=actorhash)
        save(run/f'rank{a.rank:02d}_FINAL.json',stats)
        if a.world>1:dist.barrier()
        if a.rank==0:
            finals=[read(run/f'rank{j:02d}_FINAL.json') for j in range(a.world)]
            save(run/'COMPLETE.json',dict(status='COMPLETE_VLM_TRAINING_SEGMENT',experiment=a.experiment,segment=a.segment,world=a.world,steps=steps,completed_updates=begin+steps,config=cfg,weights=ref(run/'weights.pt'),rank_statistics=finals,trace=trace,engineering_only=a.scope!='formal',requires_full_TUNE=True))
    if a.world>1:dist.destroy_process_group()

def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=ROOT/'launches'/a.experiment/a.scope/f'segment{a.segment:02d}';folder.mkdir(parents=True,exist_ok=True)
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    children=[]
    for rank0,device in enumerate(devices):
        log=(folder/f'rank{rank0:02d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--experiment',a.experiment,'--scope',a.scope,'--segment',str(a.segment),'--steps',str(a.steps),'--rank',str(rank0),'--world','16']
        if a.resume:cmd+=['--resume',a.resume]
        if a.previous:cmd+=['--previous',a.previous]
        if a.tail_config:cmd+=['--tail-config',a.tail_config]
        children.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port))),log,rank0))
    errors=[]
    for child,log,rank0 in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank0,returncode=rc))
    assert not errors,errors
    proof=read(ROOT/'runs'/a.experiment/a.scope/f'segment{a.segment:02d}/COMPLETE.json');assert proof['world']==16
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['rank','pool']);p.add_argument('--experiment',required=True);p.add_argument('--scope',default='formal');p.add_argument('--segment',type=int,default=0);p.add_argument('--steps',type=int,default=0);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--resume',default='');p.add_argument('--previous',default='');p.add_argument('--tail-config',default='');a=p.parse_args();globals()[a.mode](a)
