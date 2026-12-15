"""Finite checkpointed native training segments; each ends before full-TUNE review."""
from native_common_v1 import *
import argparse,math,socket,subprocess,concurrent.futures,multiprocessing,random

def batches(course,data,segment,steps):
    import numpy as np
    rng=np.random.default_rng(SEED+segment*100003);B=course['global_batch'];real=data['real'];syn=data['synthetic'];hard=data['hard_offsets']
    natural=rng.permutation(len(real));cursor=0;result=[]
    for step in range(steps):
        nh=int(math.floor((step+1)*B*course['hard_replay_ratio']+1e-9))-int(math.floor(step*B*course['hard_replay_ratio']+1e-9)) if course['strategy']=='HARD_REPLAY' else 0;ns=int(math.floor((step+1)*B*course['synthetic_ratio']+1e-9))-int(math.floor(step*B*course['synthetic_ratio']+1e-9)) if course['strategy']=='REAL_SIM' else 0;nr=B-nh-ns
        chosen=[]
        for _ in range(nr):
            chosen.append(real[int(natural[cursor%len(real)])]);cursor+=1
        if nh:chosen += [real[int(j)] for j in rng.choice(hard,nh,replace=True)]
        if ns:chosen += [syn[int(j)] for j in rng.integers(len(syn),size=ns)]
        order=rng.permutation(B);result.append([chosen[int(j)] for j in order])
    return result

def rank(a):
    setup(f'train/{a.experiment}/{a.scope}/{a.segment}/{a.rank}');import torch,numpy as np,torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from native_model_v3 import Objective,Reader,reward_init,digest
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(SEED+a.rank);np.random.seed(SEED+a.rank);random.seed(SEED+a.rank)
    course=read(ROOT/f'manifests/{a.experiment}_COURSE_V1.json');data=read(ROOT/'manifests/DATA_V1.json');reader=Reader()
    run=ROOT/'runs'/a.experiment/a.scope/f'segment{a.segment:02d}';run.mkdir(parents=True,exist_ok=True)
    if a.world>1:dist.init_process_group('nccl',rank=a.rank,world_size=a.world)
    workers=2 if course['kind']=='GRPO' else 1
    with concurrent.futures.ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn'),initializer=reward_init) as scorer:
        model=Objective.create(course['kind'],scorer);params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=course['learning_rate'],weight_decay=course['weight_decay'],betas=tuple(course['betas']));scaler=torch.cuda.amp.GradScaler(init_scale=1024.)
        begin=a.segment*course['segment_steps'];steps=a.steps or course['segment_steps']
        if a.segment:
            prior=ROOT/'runs'/a.experiment/a.scope/f'segment{a.segment-1:02d}/weights.pt';saved=torch.load(prior,map_location='cpu',weights_only=False)
            assert saved['completed_updates']==begin and saved['course']==ref(ROOT/f'manifests/{a.experiment}_COURSE_V1.json')
            model.head.load_state_dict(saved['actor'],strict=False);opt.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
            state=saved['rank_rng'][a.rank];torch.set_rng_state(state['torch']);torch.cuda.set_rng_state(state['cuda']);np.random.set_state(state['numpy']);random.setstate(state['python'])
        ddp=DDP(model,device_ids=[0],broadcast_buffers=False) if a.world>1 else model
        model.train();model.head.old_policy.eval() if course['kind']=='GRPO' else None
        all_batches=batches(course,data,a.segment,steps);trace=[];updates=0;start=time.monotonic();domains=dict(REAL=0,SYNTHETIC=0);identities=[]
        if a.rank==0 and a.segment==0:save(run/'INITIALIZATION.json',dict(status='START_NATIVE_TRAINING',experiment=a.experiment,kind=course['kind'],seed=SEED,
          initial_actor_digest=model.initial_digest,source=read(ROOT/'manifests/SOURCE_AUDIT_V1.json')['IL_head'],
          trainable=[k for k,p in model.named_parameters() if p.requires_grad],trainable_parameters=sum(p.numel() for p in params),projector_trainable=True,VLM_frozen=True,
          reference_own_projector_frozen=course['kind']=='GRPO',course=ref(ROOT/f'manifests/{a.experiment}_COURSE_V1.json'),engineering_only=not a.scope.startswith('formal')))
        def load(step):
            rows=all_batches[step][a.rank::a.world]
            return rows,reader.batch(rows)
        with concurrent.futures.ThreadPoolExecutor(1) as executor:
            pending=executor.submit(load,0)
            for step in range(steps):
                rows,(h,aux,gt)=pending.result()
                if step+1<steps:pending=executor.submit(load,step+1)
                for row in rows:domains[row['domain']]+=1;identities.append(row['identity'])
                global_step=begin+step;rate=course['minimum_lr']+.5*(course['learning_rate']-course['minimum_lr'])*(1+math.cos(math.pi*min(global_step,course['total_updates'])/course['total_updates']))
                for group in opt.param_groups:group['lr']=rate
                for amp_attempt in range(12):
                    torch.manual_seed(SEED+global_step*1009+a.rank);opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.float16):loss=ddp(h.cuda(non_blocking=True),aux.cuda(non_blocking=True),gt.cuda(non_blocking=True),rows)
                    assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt)
                    gradient=float(torch.nn.utils.clip_grad_norm_(params,course['gradient_clip'],error_if_nonfinite=False));projection=float(model.head.feature_encoder.weight.grad.norm())
                    before=scaler.get_scale();scaler.step(opt);scaler.update();did_update=scaler.get_scale()>=before
                    if did_update:
                        assert math.isfinite(gradient) and math.isfinite(projection);break
                    save(run/f'rank{a.rank:02d}_AMP_SKIP_step{global_step:06d}_attempt{amp_attempt:02d}.json',dict(step=global_step+1,loss=float(loss.detach()),old_scale=before,new_scale=scaler.get_scale(),actual_update=False,never_applied_nonfinite_gradient=True))
                assert did_update,('AMP failed after12 retries',global_step)
                updates+=1
                entry=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),step=global_step+1,segment_step=step+1,loss=float(loss.detach()),gradient=gradient,projector_gradient=projection,lr=rate,actual_update=did_update,AMP_attempts=amp_attempt+1,loss_scale=scaler.get_scale(),seconds=time.monotonic()-start,**model.details)
                if step==0:save(run/f'rank{a.rank:02d}_FIRST_UPDATE.json',dict(entry,domains=domains.copy()))
                if a.rank==0 and (step%10==0 or step+1==steps):
                    trace.append(entry);save(run/'LIVE.json',dict(entry,total=steps,completed=step+1,scope=a.scope),replace=True);progress(step+1,steps,'native_'+a.experiment+'_segment'+str(a.segment))
        model.verify();state=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
        gathered=[None]*a.world
        if a.world>1:dist.all_gather_object(gathered,state)
        else:gathered=[state]
        actor=model.actor_state();state_digest=hashlib.sha256(b''.join(v.numpy().tobytes() for v in actor.values())).hexdigest()
        save(run/f'rank{a.rank:02d}_FINAL.json',dict(status='COMPLETE_NATIVE_RANK',digest=state_digest,actual_updates=updates,attempted_updates=steps,domain_exposure=domains,identities=identities,physical_device=os.getenv('NATIVE_PHYSICAL_DEVICE','DSW')))
        if a.world>1:dist.barrier()
        if a.rank==0:
            finals=[read(run/f'rank{j:02d}_FINAL.json') for j in range(a.world)];assert len({v['digest'] for v in finals})==1
            target=run/'weights.pt';assert not target.exists();temp=target.with_suffix('.tmp')
            torch.save(dict(actor=actor,optimizer=opt.state_dict(),scaler=scaler.state_dict(),rank_rng=gathered,completed_updates=begin+steps,course=ref(ROOT/f'manifests/{a.experiment}_COURSE_V1.json')),temp);os.link(temp,target);temp.unlink()
            save(run/'COMPLETE.json',dict(status='COMPLETE_NATIVE_TRAINING_SEGMENT',experiment=a.experiment,segment=a.segment,engineering_only=not a.scope.startswith('formal'),
               completed_updates=begin+steps,attempted_updates=steps,actual_updates=updates,all_rank_weights_equal=True,world=a.world,weights=ref(target),trace=trace,seconds=time.monotonic()-start,
               domain_exposure={k:sum(v['domain_exposure'][k] for v in finals) for k in domains},peak_GiB=torch.cuda.max_memory_allocated()/2**30,requires_full_TUNE_before_training_stop=True))
        if a.world>1:dist.barrier()
    if a.world>1:dist.destroy_process_group()

def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=ROOT/'launches'/a.experiment/a.scope/f'segment{a.segment:02d}';out.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    children=[]
    for rank0,device in enumerate(devices):
        log=(out/f'rank{rank0:02d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--experiment',a.experiment,'--scope',a.scope,'--segment',str(a.segment),'--rank',str(rank0),'--world','16','--steps',str(a.steps)]
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),NATIVE_PHYSICAL_DEVICE=device));children.append((child,log,rank0))
    errors=[]
    for child,log,r in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=r,returncode=rc))
    assert not errors,errors
    save(out/'COMPLETE.json',dict(status='COMPLETE_NATIVE_16CARD_LAUNCH',experiment=a.experiment,scope=a.scope,segment=a.segment))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['rank','pool']);p.add_argument('--experiment',required=True);p.add_argument('--scope',default='formal');p.add_argument('--segment',type=int,default=0);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--steps',type=int,default=0);a=p.parse_args();rank(a) if a.mode=='rank' else pool(a)
