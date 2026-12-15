"""Actual16 native/batch throughput, gradient, RNG and real 53-valid tail gate."""
from b22_optsft_common_v1 import *
import argparse,concurrent.futures,contextlib,math,random,socket,subprocess

def rank(a):
    setup('optsft_real16/'+str(a.rank))
    import numpy as np,torch,torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from b22_optsft_model_v1 import Model,Reader,scalar_order_randoms
    from b22_model_v2 import Model as Native
    from b22_optsft_engineering_gates_v1 import limits
    from b22_schedule_v1 import batches
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(SEED+a.rank);np.random.seed(SEED+a.rank);random.seed(SEED+a.rank)
    dist.init_process_group('nccl',rank=a.rank,world_size=16,timeout=datetime.timedelta(minutes=45))
    class SwitchModel(Model):
        native=False
        def forward(self,item):return Native.forward(self,item) if self.native else super().forward(item)
    cfg=read(PARENT/'configs/B22-SFT-NAT/FORMAL_V1.json');reader=Reader('B22-SFT-NAT');model=SwitchModel(cfg,reader)
    panels={name:read(ROOT/'engineering'/('DSW_PANEL_'+name+'_V1.json'))['indices'] for name in ['NAT','BAL']}
    params=[p for p in model.parameters() if p.requires_grad];initial=model.actor_state()
    initial_rng=torch.cuda.get_rng_state();initial_cpu_rng=torch.get_rng_state()
    ddp=DDP(model,device_ids=[0],broadcast_buffers=False)
    folder=ROOT/'engineering/actual16_compare_v1'/f'rank{a.rank:02d}';folder.mkdir(parents=True,exist_ok=False)
    def reset(lr):
        model.restore(initial);model.zero_grad(set_to_none=True);model.frozen=[(p,p._version) for p,_ in model.frozen]
        optimizer=torch.optim.AdamW(params,lr=lr,betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
        scaler=torch.cuda.amp.GradScaler(init_scale=128.)
        torch.cuda.set_rng_state(initial_rng);torch.set_rng_state(initial_cpu_rng)
        return optimizer,scaler
    def fetch(step,sampling,tail=False):
        if tail:
            spec=dict(cfg,sampling=sampling);hard=read(PARENT/'cold_start/B22-SFT-BAL/hard_mining_v2/COMPLETE.json')['hard'] if sampling=='BAL' else None
            row=batches(spec,reader.meta,0,hard)[-1];slots=list(range(a.rank,64,16));ids=[row['indices'][j] for j in slots]
            return dict(ids=ids,valid=[j<row['valid_count'] for j in slots],global_valid=row['valid_count'],items=[reader.batch([i],GT=True) for i in ids])
        panel=panels[sampling]
        ids=[panel[(step*64+a.rank+16*j)%len(panel)] for j in range(4)]
        return dict(ids=ids,valid=[True]*4,global_valid=64,items=[reader.batch([i],GT=True) for i in ids])
    def update(value,mb,optimizer,scaler,capture=False):
        model.native=mb==0;optimizer.zero_grad(set_to_none=True);items=value['items'];good=value['valid'];losslist=[]
        if mb==0:
            for j,(item,valid) in enumerate(zip(items,good)):
                with (ddp.no_sync() if j<3 else contextlib.nullcontext()):
                    loss=ddp(item);finite=torch.isfinite(loss).to(torch.int32);dist.all_reduce(finite,op=dist.ReduceOp.MIN);assert finite.item()
                    scaler.scale(loss*(16/value['global_valid'] if valid else 0.)).backward()
                losslist.append(loss.detach())
        else:
            batch={k:torch.cat([v[k] for v in items]).cuda(non_blocking=True) for k in ['z','aux','GT']}
            noise,t=scalar_order_randoms(model.head,batch['GT']);batch.update(noise=noise,timesteps=t)
            for start in range(0,4,mb):
                with (ddp.no_sync() if start+mb<4 else contextlib.nullcontext()):
                    losses=ddp({k:v[start:start+mb] for k,v in batch.items()})
                    mask=torch.tensor(good[start:start+mb],device='cuda',dtype=losses.dtype)
                    scaler.scale((losses*mask).sum()*(16/value['global_valid'])).backward()
                losslist.extend(losses.detach().unbind())
        scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'])
        flags=torch.stack([torch.isfinite(torch.stack(losslist)).all(),torch.isfinite(norm)]).to(torch.int32)
        dist.all_reduce(flags,op=dist.ReduceOp.MIN);assert all(flags.cpu().tolist())
        gradients=[p.grad.detach().clone() for p in params] if capture else None
        scaler.step(optimizer);scaler.update();model.verify()
        if not capture:return
        return dict(loss=torch.stack(losslist),norm=norm.clone(),gradients=gradients,
            parameters=[p.detach().clone() for p in params],moments=[(optimizer.state[p]['exp_avg'].clone(),optimizer.state[p]['exp_avg_sq'].clone()) for p in params],
            RNG=torch.cuda.get_rng_state().clone(),CPU_RNG=torch.get_rng_state().clone(),scale=scaler.get_scale())
    def compare(x,y):
        def rel(p,q):return math.sqrt(sum(float((a.double()-b.double()).square().sum()) for a,b in zip(p,q))/max(1e-30,sum(float(a.double().square().sum()) for a in p)))
        peak=max(float(p.abs().max()) for p in x['gradients'])
        return dict(loss_max_abs=float((x['loss']-y['loss']).abs().max()),gradient_relative_L2=rel(x['gradients'],y['gradients']),
            gradient_max_abs_over_global_max=max(float((p-q).abs().max()) for p,q in zip(x['gradients'],y['gradients']))/max(peak,1e-30),
            clipped_norm_relative=float((x['norm']-y['norm']).abs())/max(float(x['norm'].abs()),1e-30),
            updated_parameter_max_abs=max(float((p-q).abs().max()) for p,q in zip(x['parameters'],y['parameters'])),
            Adam_first_moment_relative_L2=rel([v[0] for v in x['moments']],[v[0] for v in y['moments']]),
            Adam_second_moment_relative_L2=rel([v[1] for v in x['moments']],[v[1] for v in y['moments']]))
    checks=[];timing=[]
    for sampling in ['NAT','BAL']:
        reader=Reader('B22-SFT-'+sampling);lr=3e-6 if sampling=='NAT' else 1e-5
        for tail in [False,True]:
            value=fetch(0,sampling,tail);op,sc=reset(lr);base=update(value,0,op,sc,True)
            op,sc=reset(lr);repeat=update(value,0,op,sc,True);gate=limits(compare(base,repeat));del repeat
            for mb in [1,2,4]:
                op,sc=reset(lr);candidate=update(value,mb,op,sc,True);metrics=compare(base,candidate)
                same_rng=torch.equal(base['RNG'],candidate['RNG']) and torch.equal(base['CPU_RNG'],candidate['CPU_RNG'])
                passed=same_rng and base['scale']==candidate['scale'] and all(metrics[k]<=gate[k] for k in metrics)
                checks.append(dict(sampling=sampling,tail=tail,rank=a.rank,microbatch=mb,metrics=metrics,thresholds=gate,RNG_exact=same_rng,passed=passed,
                    global_valid=value['global_valid'],local_valid=sum(value['valid'])))
                del candidate
            del base,op,sc
        accepted=[]
        for mb in [1,2,4]:
            flag=torch.tensor(int(all(v['passed'] for v in checks if v['sampling']==sampling and v['microbatch']==mb)),device='cuda');dist.all_reduce(flag,op=dist.ReduceOp.MIN)
            if flag.item():accepted.append(mb)
        variants=[0]+accepted
        for repeat in range(3):
            order=variants[repeat%len(variants):]+variants[:repeat%len(variants)]
            for mb in order:
                op,sc=reset(lr);torch.cuda.reset_peak_memory_stats();begin=time.perf_counter();cpu=time.process_time();waiting=0.;reading=[0.]
                with concurrent.futures.ThreadPoolExecutor(1) as prefetch:
                    def load(step):
                        t=time.perf_counter();v=fetch(step,sampling);reading[0]+=time.perf_counter()-t;return v
                    pending=prefetch.submit(load,0)
                    for step in range(288):
                        t=time.perf_counter();value=pending.result();waiting+=time.perf_counter()-t
                        if step<287:pending=prefetch.submit(load,step+1)
                        update(value,mb,op,sc)
                        if step==31:torch.cuda.synchronize();dist.barrier();steady=time.perf_counter()
                    torch.cuda.synchronize();dist.barrier();wall=time.perf_counter()-steady
                result=dict(sampling=sampling,repeat=repeat,microbatch=mb,steady_seconds=wall,updates=256,
                    effective_global_samples=256*64,seconds_per_update=wall/256,global_samples_per_second=256*64/wall,
                    wall_with_warmup=time.perf_counter()-begin,CPU_seconds=time.process_time()-cpu,input_read_wall_seconds=reading[0],input_wait_wall_seconds=waiting,
                    peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                timing.append(result);save(folder/'LIVE.json',dict(time=stamp(),timing=timing),replace=True)
                if a.rank==0:progress(len(timing),24,'B22_optsft_actual16_engineering_comparison');print('ACTUAL16_TIMING',result,flush=True)
                del op,sc
    save(folder/'COMPLETE.json',dict(status='COMPLETE_ACTUAL16_ENGINEERING_RANK',time=stamp(),rank=a.rank,checks=checks,timing=timing,
        no_TUNE_TEST_quality_read=True,formal_weights_never_reused_from_engineering=True,actual_global64=True))
    dist.barrier();dist.destroy_process_group()

def pool(a):
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==16
    for sampling in ['NAT','BAL']:
        assert read(ROOT/'engineering'/('DSW_TIMING_'+sampling+'_V1.json'))['status'].startswith('PASS_')
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    folder=ROOT/'engineering/actual16_compare_v1';folder.mkdir(parents=True,exist_ok=False);children=[];begin=time.perf_counter()
    for i,device in enumerate(os.environ['CUDA_VISIBLE_DEVICES'].split(',')):
        f=(folder/f'rank{i:02d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank','--rank',str(i)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port)),stdout=f,stderr=subprocess.STDOUT);children.append((p,f))
    try:
        while any(p.poll() is None for p,_ in children):
            bad=[p.returncode for p,_ in children if p.poll() not in [None,0]]
            if bad:raise RuntimeError(('actual16_failed',bad))
            time.sleep(10)
        for p,f in children:assert p.wait()==0;f.close()
    finally:
        for p,f in children:
            if p.poll() is None:p.terminate()
        for p,f in children:
            try:p.wait(timeout=60)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            if not f.closed:f.close()
    records=[read(folder/f'rank{i:02d}/COMPLETE.json') for i in range(16)]
    chosen={};summary=[]
    for sampling in ['NAT','BAL']:
        accepted=[mb for mb in [1,2,4] if all(c['passed'] for r in records for c in r['checks'] if c['sampling']==sampling and c['microbatch']==mb)]
        for mb in [0]+accepted:
            times=[max(next(t['steady_seconds'] for t in r['timing'] if t['sampling']==sampling and t['microbatch']==mb and t['repeat']==rep) for r in records) for rep in range(3)]
            summary.append(dict(sampling=sampling,microbatch=mb,three_max_rank_seconds=times,mean_seconds_per_update=sum(times)/3/256))
        chosen[sampling]=min([r for r in summary if r['sampling']==sampling],key=lambda r:r['mean_seconds_per_update'])['microbatch']
    save(folder/'COMPLETE.json',dict(status='PASS_ACTUAL16_NUMERICAL_RNG_TAIL_AND_INTERLEAVED_THROUGHPUT',time=stamp(),chosen=chosen,
        rows=summary,source_rank_receipts=[ref(folder/f'rank{i:02d}/COMPLETE.json') for i in range(16)],
        actual_devices=16,wall_seconds=time.perf_counter()-begin,quality_scores_not_read=True,
        resume_short_course_gate_still_required=True))
    print('ACTUAL16_ENGINEERING_CHOSEN',chosen,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['rank','pool']);p.add_argument('--rank',type=int,default=0)
    a=p.parse_args();rank(a) if a.action=='rank' else pool(a)
