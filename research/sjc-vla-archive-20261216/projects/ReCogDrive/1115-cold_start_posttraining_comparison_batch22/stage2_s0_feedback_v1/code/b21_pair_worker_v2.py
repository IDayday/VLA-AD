"""Only S0 checkpoints needed by frozen pairing; no unused transfer trajectories."""
from b21_native_setup_v1 import *
import argparse,concurrent.futures,multiprocessing,resource

def metric_init():
    native_setup('GT_metric/'+str(os.getpid()),'v2')
    from b13_v2_metric import initialize
    initialize()

def metric(job):
    from b13_v2_metric import score
    return score(job)

def artifact(path,**arrays):
    import numpy as np
    path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists()
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('wb') as f:np.savez(f,**arrays)
    os.link(temp,path);temp.unlink();return ref(path)

def optimize(model,case,pool,out,warm=None):
    import torch,numpy as np
    if (out/'COMPLETE.json').exists():return read(out/'COMPLETE.json')
    begin=time.perf_counter();cpu=time.process_time();info=model.prepare(case)
    steps=24 if warm is None else 40;lr_factor=.25 if warm is None else .125
    requests={}
    if warm is not None:
        for cap in [.005,.02,.1]:
            prior=read(warm/f'cap{cap:g}/COMPLETE.json')
            requests[cap]=np.load(prior['selected_artifact']['path'])['request_delta']
    pending=[];records=[];gpu_seconds=0.;counts=dict(updates=0,forward_G5=1,backward_G5=0,scored_trajectories=0)
    for cap in [.005,.02,.1]:
        dest=out/f'cap{cap:g}';complete=dest/'COMPLETE.json'
        if complete.exists():records.append(read(complete));continue
        torch.cuda.synchronize();start=time.perf_counter()
        z=model.z;radius=cap*z[0,model.mask].norm().item()/float(model.mask.sum())**.5
        initial=torch.zeros(384,device='cuda') if warm is None else torch.tensor(requests[cap],device='cuda')
        delta=torch.nn.Parameter(initial)
        opt=torch.optim.Adam([delta],lr=max(radius/384**.5*lr_factor,1e-6))
        snapshots=[];plans=[];losses=[];gradients=[]
        for step in range(steps+1):
            opt.zero_grad(set_to_none=True);edited,stat=model.edit(delta,cap);plan=model.predict(edited,case['token'])
            if step==0 and warm is None:assert torch.equal(plan.detach(),info['native'])
            scale=plan.new_tensor([40.,10.])
            loss=torch.nn.functional.smooth_l1_loss(plan[:,:2]/scale,model.target[:,:2]/scale)+.1*(1-torch.cos(plan[:,2]-model.target[:,2])).mean()
            assert torch.isfinite(loss)
            counts['forward_G5']+=1
            if step%4==0 or step==steps:
                snapshots.append(delta.detach().cpu().numpy().copy());plans.append(plan.detach().cpu().numpy());losses.append(float(loss.detach()))
            if step<steps:
                loss.backward();assert delta.grad is not None and torch.isfinite(delta.grad).all()
                gradients.append(float(delta.grad.norm()));opt.step()
                with torch.no_grad():delta.mul_(torch.clamp(delta.new_tensor(radius)/delta.norm().clamp_min(1e-12),max=1.))
                counts['updates']+=1;counts['backward_G5']+=1
        torch.cuda.synchronize();gpu_seconds+=time.perf_counter()-start
        arrays=artifact(dest/'CANDIDATES.npz',parameters=np.asarray(snapshots),trajectories=np.asarray(plans),base_mean=z[0,model.mask].mean(0).cpu().numpy())
        jobs=[dict(arm=f'iteration{j*4}',noise=0,trajectory=p) for j,p in enumerate(plans)]
        if warm is not None:jobs.append(dict(arm='Base_reference',noise=0,trajectory=info['native'].cpu().numpy()))
        counts['scored_trajectories']+=len(jobs)
        pending.append((cap,dest,arrays,snapshots,plans,losses,gradients,pool.submit(metric,dict(case=case,records=jobs))))
    for cap,dest,arrays,parameters,plans,losses,gradients,future in pending:
        scores=future.result(timeout=1800)
        baseline=scores[0] if warm is None else scores[-1]
        assert abs(baseline['conditional_ePDMS']-case['baseline_ePDMS_S0'])<1e-8
        assert abs(baseline['population_marginal_scaled'])<1e-9
        chosen=max(range(len(parameters)),key=lambda j:(scores[j]['selection_objective'],-j))
        with torch.no_grad():
            delta=torch.tensor(parameters[chosen],device='cuda');edited,stat=model.edit(delta,cap)
            selected=artifact(dest/'SELECTED.npz',base_mean=model.z[0,model.mask].mean(0).cpu().numpy(),
                teacher_mean=edited[0,model.mask].mean(0).cpu().numpy(),effective_delta=stat['actual_delta_mean'].cpu().numpy(),
                request_delta=parameters[chosen],trajectory_S0=plans[chosen])
        row=dict(status='COMPLETE_B21_GT_S0_CAP',time=stamp(),global_index=case['global_index'],token=case['token'],cap=cap,steps=steps,
            selected_index=chosen,selected=scores[chosen],scores=scores,artifact=arrays,selected_artifact=selected,
            surrogate_losses=losses,gradient_norms=gradients,relative_edit=stat['relative_edit'],no_multi_noise_transfer=True)
        save(dest/'COMPLETE.json',row);records.append(row)
    records.sort(key=lambda r:r['cap']);best=max(records,key=lambda r:r['selected']['selection_objective'])
    model.verify()
    result=dict(status='COMPLETE_B21_GT_PAIRED_CASE',time=stamp(),global_index=case['global_index'],token=case['token'],
        best_cap=best['cap'],best=ref(out/f'cap{best["cap"]:g}/COMPLETE.json'),
        high_quality_S0=best['selected']['conditional_ePDMS']>90 and best['selected']['population_marginal_scaled']>0,
        caps=[ref(out/f'cap{r["cap"]:g}/COMPLETE.json') for r in records],
        seconds=time.perf_counter()-begin,worker_CPU_seconds=time.process_time()-cpu,
        optimizer_GPU_wall_seconds=gpu_seconds,counts=counts,native_error=info['native_error'],
        warm_source=str(warm) if warm is not None else None,only_S0_used_for_fitting=True,
        GPU_peak_bytes=torch.cuda.max_memory_allocated(),CPU_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(out/'COMPLETE.json',result);return result

def worker(a):
    native_setup('GT/'+a.scope+'/'+str(a.rank))
    import torch,numpy as np
    torch.set_num_threads(1);assert torch.cuda.device_count()==1
    from b21_pair_model_v1 import Model
    model=Model(a.conditions);cases=read(B13/'stage4_v2/pairs/CASES.json')['cases']
    if a.scope in ['DSW','real16']:cases=cases[:1 if a.scope=='DSW' else 16]
    cases=cases[a.shard::a.shards][a.rank::a.world]
    parent=ROOT/'engineering/GT'/a.scope if a.scope in ['DSW','real16'] else ROOT/'shared_prefix/GT_initial'
    root=parent/f'shard{a.shard:03d}' if a.scope=='formal' else parent
    total=len(cases);begin=time.perf_counter();rows=[]
    with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=metric_init) as pool:
        for case in cases:
            result=optimize(model,case,pool,root/'cases'/case['token']);rows.append(result)
            save(root/'workers'/f'rank{a.rank:03d}/LIVE.json',dict(time=stamp(),done=len(rows),total=total,last=case['token']),replace=True)
            # Only the parent reports pooled progress; rank totals may differ.
    save(root/'workers'/f'rank{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B21_GT_RANK',time=stamp(),scenes=total,seconds=time.perf_counter()-begin,
        global_indices=[r['global_index'] for r in rows],counts={k:sum(r['counts'][k] for r in rows) for k in ['updates','forward_G5','backward_G5','scored_trajectories']}))
    print('B21_GT_RANK_COMPLETE',a.rank,total,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',default='DSW');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--conditions');worker(p.parse_args())
