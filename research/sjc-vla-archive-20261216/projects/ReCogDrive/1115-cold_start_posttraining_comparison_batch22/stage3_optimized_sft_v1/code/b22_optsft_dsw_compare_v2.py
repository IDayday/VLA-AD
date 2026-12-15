"""DSW native vs equivalent batch1/2/4: correctness first, timed repeat second."""
from b22_optsft_common_v1 import *
import argparse,concurrent.futures,copy,math,random,resource

def ensure(path,value):
    if path.exists():
        prior=read(path);assert prior['indices']==value['indices'] and prior['source']==value['source']
    else:save(path,value)

def main(a):
    setup('optsft_DSW_compare')
    import torch,numpy as np
    from b22_optsft_model_v1 import Model,Reader,scalar_order_randoms
    from b22_model_v2 import Model as Native
    from b22_optsft_engineering_gates_v1 import limits
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert os.environ.get('COMPUTE_POOL_TASK') is None,'DSW only'
    source='B22-SFT-'+a.sampling;cfg=read(PARENT/'configs'/source/'FORMAL_V1.json')
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    reader=Reader(source);model=Model(cfg,reader);params=[p for p in model.parameters() if p.requires_grad]
    initial={k:v.clone() for k,v in model.actor_state().items()};rng=torch.cuda.get_rng_state();cpu_rng=torch.get_rng_state()
    assert all(m.p==0 for m in model.modules() if isinstance(m,torch.nn.Dropout))
    cases=read(PARENT/'stage2_s0_feedback_v1/manifests/CASES_S0_V1.json')['cases']
    bins=[[],[],[],[]]
    for i in reader.meta['indices']['TRAIN']:
        v=cases[i]['base_own'][0];bins[0 if v==0 else 1 if v<70 else 2 if v<=90 else 3].append(i)
    gen=np.random.default_rng(822);panel=[]
    for ids in bins:panel+=gen.choice(ids,min(32,len(ids)),replace=False).tolist()
    assert len(panel)>=64
    ensure(ROOT/'engineering'/('DSW_PANEL_'+a.sampling+'_V1.json'),dict(time=stamp(),indices=panel,
        stratum_counts=[len(v) for v in bins],rule='32 TRAIN scenes per Base S0 quality bin, no TUNE/TEST',
        fixed_seed=822,source=ref(PARENT/'stage2_s0_feedback_v1/manifests/CASES_S0_V1.json')))
    train_names=[n for n,p in model.named_parameters() if p.requires_grad]
    def reset():
        model.restore(initial);model.zero_grad(set_to_none=True)
        model.frozen=[(p,p._version) for p,_ in model.frozen]
        opt=torch.optim.AdamW(params,lr=cfg['initial_lr'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
        scaler=torch.cuda.amp.GradScaler(init_scale=128.)
        torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(rng)
        return opt,scaler
    def load(step,tail=False):
        ids=[panel[(step*4+j)%len(panel)] for j in range(4)]
        items=[reader.batch([i],GT=True) for i in ids]
        return dict(indices=ids,valid=[True,True,True,not tail],items=items)
    def update(value,mb,opt,scaler,capture=False):
        good=value['valid'];nvalid=sum(good);items=value['items'];loss_values=[]
        opt.zero_grad(set_to_none=True)
        if mb==0:
            for item,valid in zip(items,good):
                loss=Native.forward(model,item)
                assert torch.isfinite(loss).item()
                scaler.scale(loss/nvalid if valid else loss*0).backward()
                loss_values.append(loss.detach())
        else:
            batch={k:torch.cat([v[k] for v in items]).cuda(non_blocking=True) for k in ['z','aux','GT']}
            noise,t=scalar_order_randoms(model.head,batch['GT']);batch.update(noise=noise,timesteps=t)
            finite=torch.ones((),device='cuda',dtype=torch.bool)
            for start in range(0,4,mb):
                losses=model({k:v[start:start+mb] for k,v in batch.items()})
                mask=torch.tensor(good[start:start+mb],device='cuda',dtype=losses.dtype)
                scaler.scale((losses*mask).sum()/nvalid).backward()
                finite&=torch.isfinite(losses.detach()).all();loss_values.extend(losses.detach().unbind())
            assert finite.item()
        scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'])
        assert torch.isfinite(norm).item()
        gradients=[p.grad.detach().clone() for p in params] if capture else None
        scaler.step(opt);scaler.update();model.verify()
        return dict(losses=torch.stack(loss_values),norm=norm.detach().clone(),gradients=gradients,
            updated=[p.detach().clone() for p in params] if capture else None,
            moments=[(opt.state[p]['exp_avg'].clone(),opt.state[p]['exp_avg_sq'].clone()) for p in params] if capture else None,
            RNG=torch.cuda.get_rng_state().clone(),CPU_RNG=torch.get_rng_state().clone(),scale=scaler.get_scale())
    def compare(x,y):
        def rel(arr1,arr2):
            num=sum(float((p.double()-q.double()).square().sum()) for p,q in zip(arr1,arr2))
            den=sum(float(p.double().square().sum()) for p in arr1)
            return math.sqrt(num/max(den,1e-30))
        gg=max(float(p.abs().max()) for p in x['gradients'])
        return dict(loss_max_abs=float((x['losses']-y['losses']).abs().max()),
            gradient_relative_L2=rel(x['gradients'],y['gradients']),
            gradient_max_abs_over_global_max=max(float((p-q).abs().max()) for p,q in zip(x['gradients'],y['gradients']))/max(gg,1e-30),
            clipped_norm_relative=float((x['norm']-y['norm']).abs())/max(float(x['norm'].abs()),1e-30),
            updated_parameter_max_abs=max(float((p-q).abs().max()) for p,q in zip(x['updated'],y['updated'])),
            Adam_first_moment_relative_L2=rel([v[0] for v in x['moments']],[v[0] for v in y['moments']]),
            Adam_second_moment_relative_L2=rel([v[1] for v in x['moments']],[v[1] for v in y['moments']]))
    if a.timing_only:
        accepted=read(ROOT/'engineering'/('DSW_NUMERICAL_'+a.sampling+'_V1.json'))['accepted_microbatches']
    else:
        checks=[];accepted=[]
        for tail in [False,True]:
            value=load(0,tail);opt,scaler=reset();baseline=update(value,0,opt,scaler,True)
            opt,scaler=reset();repeat=update(value,0,opt,scaler,True);err=compare(baseline,repeat);gate=limits(err)
            for mb in [1,2,4]:
                opt,scaler=reset();candidate=update(value,mb,opt,scaler,True);delta=compare(baseline,candidate)
                same_rng=torch.equal(baseline['RNG'],candidate['RNG']) and torch.equal(baseline['CPU_RNG'],candidate['CPU_RNG'])
                passed=same_rng and candidate['scale']==baseline['scale'] and all(delta[k]<=gate[k] for k in delta)
                checks.append(dict(microbatch=mb,tail=tail,metrics=delta,thresholds=gate,native_repeat_error=err,
                    RNG_exact=same_rng,AMP_scale_equal=candidate['scale']==baseline['scale'],passed=passed))
                print('DSW_EQUIVALENCE',a.sampling,mb,tail,passed,delta,flush=True)
                del candidate
            del baseline,repeat,opt,scaler
        accepted=[mb for mb in [1,2,4] if all(r['passed'] for r in checks if r['microbatch']==mb)]
        save(ROOT/'engineering'/('DSW_NUMERICAL_'+a.sampling+'_V1.json'),dict(time=stamp(),
            status='PASS_DSW_NATIVE_BATCH_CANDIDATES' if accepted else 'NO_BATCH_CANDIDATE_PASSED',
            rows=checks,accepted_microbatches=accepted,names=train_names,not_formal_training=True))
    if a.correctness_only:return
    assert a.warmup>=32 and a.steps>=256 and a.repeats==3
    results=[];variants=[0]+accepted
    for rep in range(a.repeats):
        order=variants[rep%len(variants):]+variants[:rep%len(variants)]
        for mb in order:
            opt,scaler=reset();torch.cuda.reset_peak_memory_stats();readtime=0.;waiting=0.
            whole=time.monotonic();cpu=time.process_time()
            with concurrent.futures.ThreadPoolExecutor(1) as prefetch:
                def fetch(step):
                    nonlocal readtime
                    t=time.perf_counter();v=load(step);readtime+=time.perf_counter()-t;return v
                pending=prefetch.submit(fetch,0);steady=None
                for step in range(a.warmup+a.steps):
                    t=time.perf_counter();v=pending.result();waiting+=time.perf_counter()-t
                    if step+1<a.warmup+a.steps:pending=prefetch.submit(fetch,step+1)
                    update(v,mb,opt,scaler)
                    if step+1==a.warmup:torch.cuda.synchronize();steady=time.perf_counter()
                torch.cuda.synchronize();seconds=time.perf_counter()-steady
            row=dict(repeat=rep,microbatch=mb,seconds=seconds,updates=a.steps,seconds_per_update=seconds/a.steps,
                valid_samples_per_second=a.steps*4/seconds,CPU_seconds=time.process_time()-cpu,
                data_read_wall_seconds=readtime,data_wait_wall_seconds=waiting,
                total_including_warmup_seconds=time.monotonic()-whole,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                warmup_updates=a.warmup,DSW_single_GPU=True,cache='representative mmap panel; interleaved warm OS cache, initial reads separately in total')
            results.append(row);save(ROOT/'engineering/DSW_TIMING_LIVE_V1.json',dict(time=stamp(),sampling=a.sampling,rows=results),replace=True)
            print('DSW_TIMING',a.sampling,row,flush=True)
            del opt,scaler
    save(ROOT/'engineering'/('DSW_TIMING_'+a.sampling+'_V1.json'),dict(status='PASS_DSW_INTERLEAVED_THROUGHPUT_ONLY_NOT_REAL16',
        time=stamp(),rows=results,numerical_gate=ref(ROOT/'engineering'/('DSW_NUMERICAL_'+a.sampling+'_V1.json')),
        warmup=a.warmup,steps=a.steps,repeats=a.repeats,quality_scores_not_read=True,
        single_GPU_not_multi_GPU_gate=True,loading_and_save_outside_steady_comparison=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sampling',choices=['NAT','BAL'],default='NAT')
    p.add_argument('--correctness-only',action='store_true');p.add_argument('--timing-only',action='store_true');p.add_argument('--warmup',type=int,default=32)
    p.add_argument('--steps',type=int,default=256);p.add_argument('--repeats',type=int,default=3);main(p.parse_args())
