"""Fixed TRAIN-only 128-case H/T trainability diagnosis; no model selection."""
from vp_common_v2 import *
import argparse,subprocess,socket,fcntl,math,contextlib

def rank(a):
    setup(f'minifit/{a.experiment}/{a.scope}/{a.rank}')
    import torch,numpy as np,torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from vp_model_v3 import Model,Reader,load_cached_projector
    from torch.nn import functional as F
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if a.world>1:dist.init_process_group('nccl',rank=a.rank,world_size=a.world,timeout=datetime.timedelta(minutes=30))
    torch.manual_seed(SEED);cfg=read(ROOT/'configs'/f'{a.experiment}.json');assert cfg['kind'] in ['H','T']
    cfg=dict(cfg,language_lr=cfg['language_lr']*a.lr_multiplier,head_lr=cfg['head_lr']*a.lr_multiplier)
    model=Model(cfg);ddp=DDP(model,device_ids=[0],broadcast_buffers=False) if a.world>1 else model
    model.frozen=[(p,p._version) for p,_ in model.frozen];model.verify()
    opt=torch.optim.AdamW(model.optimizer_groups(),betas=cfg['betas'],weight_decay=cfg['weight_decay'])
    scaler=torch.cuda.amp.GradScaler(init_scale=128.)
    panels=read(ROOT/'manifests/DIAGNOSTIC_PANELS_V1.json')['panels']['TRAIN']
    indices=panels['natural_512'][:64]+panels['extra_hard_S0_lt70'][:64];assert len(indices)==len(set(indices))==128
    if a.scope=='cal_dsw_v1':indices=indices[:4]
    meta=read(NV/'resources/DATA.json');reader=Reader();rows=[dict(meta['rows'][i],domain='REAL',identity='REAL|'+meta['rows'][i]['token']) for i in indices]
    folder=ROOT/'engineering/minifit'/a.experiment/a.scope;folder.mkdir(parents=True,exist_ok=True)
    local=rows[a.rank::a.world];assert local
    def evaluate(step):
        results=[]
        with torch.no_grad():
            for row in local:
                item=reader.one(row);hidden,_=model.hidden(item['features']);z=model.head.feature_encoder(hidden)
                z0=load_cached_projector(item['base'][None].cuda());target=z0+item['mask'][None,:,None].cuda()*item['teacher_delta'][None,None].cuda()
                pred=model.trajectory(hidden,item['aux'][None].cuda(),row['token'],0);plan=item['teacher_plans'][0].cuda()
                T=F.smooth_l1_loss(pred[:,:2]/pred.new_tensor([40.,10.]),plan[:,:2]/plan.new_tensor([40.,10.]))+.1*(1-torch.cos(pred[:,2]-plan[:,2])).mean()
                results.append(dict(index=row['global_index'],teacher_k=item['teacher_k'],H=float((z-target).square().mean()),T=float(T)))
        save(folder/f'rank{a.rank:02d}_step{step:04d}.json',dict(step=step,records=results))
    evaluate(0);started=time.monotonic();losses=[]
    for step in range(a.steps):
        # Exactly 16 different cases per global update; cycles cover all 128.
        row=local[step%len(local)];item=reader.one(row);opt.zero_grad(set_to_none=True)
        factor=(.1+.9*.5*(1+math.cos(math.pi*step/a.steps)))*(min(1.,(step+1)/a.warmup) if a.warmup else 1.)
        for group in opt.param_groups:group['lr']=group['initial_lr']*factor
        torch.manual_seed(SEED+1009*step+a.rank);loss=ddp(item,step%5);assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        grad=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True))
        old=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=old;model.verify()
        losses.append(float(loss.detach()))
        if (step+1)%32==0 or step+1==a.steps:
            evaluate(step+1)
            save(folder/f'rank{a.rank:02d}_LIVE.json',dict(completed=step+1,total=a.steps,loss=float(np.mean(losses[-32:])),gradient=grad,seconds=time.monotonic()-started),replace=True)
            if a.rank==0:progress(step+1,a.steps,'TRAIN_only_minifit_'+a.experiment)
    actor=model.actor_state();h=hashlib.sha256()
    for name,value in actor.items():h.update(name.encode());h.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    hashes=[None]*a.world
    if a.world>1:dist.all_gather_object(hashes,h.hexdigest())
    else:hashes=[h.hexdigest()]
    assert len(set(hashes))==1
    if a.rank==0:
        weight=folder/'ACTOR.pt';assert not weight.exists();torch.save(dict(actor=actor,config=cfg),weight)
        save(folder/'COMPLETE.json',dict(status='COMPLETE_TRAIN_ONLY_SMALL_PANEL_FIT',experiment=a.experiment,steps=a.steps,world=a.world,
             scenes=len(rows),indices=indices,weights=ref(weight),loss='H' if cfg['kind']=='H' else 'paired-five-noise-T',
             schedule='independent finite 256-update cosine; diagnosis only, not a full-data recipe',
             learning_rate_multiplier=a.lr_multiplier,warmup_updates=a.warmup,actual_config=cfg,
             no_TUNE_or_TEST_used=True,not_ordinary_population_result=True,time=stamp()))
    if a.world>1:dist.destroy_process_group()

def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=ROOT/'engineering/minifit'/a.experiment/a.scope/'launch';folder.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    children=[]
    for rankid,device in enumerate(devices):
        log=(folder/f'rank{rankid:02d}.log').open('x')
        command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--experiment',a.experiment,'--scope',a.scope,'--rank',str(rankid),'--world','16','--steps',str(a.steps),'--lr-multiplier',str(a.lr_multiplier),'--warmup',str(a.warmup)]
        children.append((subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port))),log))
    codes=[]
    for child,log in children:codes.append(child.wait());log.close()
    assert all(x==0 for x in codes),codes

def dsw(a):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);assert a.world==1 and a.scope=='cal_dsw_v1';rank(a)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['rank','pool','dsw']);p.add_argument('--experiment',choices=['S234','S236'],required=True)
    p.add_argument('--scope',default='actual16_v1');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--steps',type=int,default=256)
    p.add_argument('--lr-multiplier',type=float,default=1.);p.add_argument('--warmup',type=int,default=0)
    a=p.parse_args();globals()[a.mode](a)
