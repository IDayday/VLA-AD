"""Main-recipe three-cap 24-step synthetic GT optimization, with a bounded warm extension."""
from s215_common_v1 import *
import argparse,concurrent.futures,multiprocessing
PAIR=ROOT/'S216_targeted_build/pairing_v1'

def prepare(scope):
    import numpy as np
    if scope=='DSW':
        feedback=ROOT/'synthetic_feedback_v1/DSW/enterprise'
        generation=ROOT/'synthetic_generation_v1/DSW/enterprise'
        paths=sorted(feedback.glob('cases/*/COMPLETE.json'))[:1]
    else:
        feedback=ROOT/'synthetic_feedback_v1/enterprise'
        generation=ROOT/'synthetic_generation_v1/formal/enterprise'
        paths=[Path(r['path']) for r in read(feedback/'COMPLETE.json')['records']]
    cases=[]
    for index,path in enumerate(paths):
        d=read(path)
        if scope!='DSW' and d['Base_S0']>=70:continue
        token=d['token'];gpath=generation/'cases'/token/'COMPLETE.json'
        cache=ROOT/'synthetic_cache_v1'/('DSW' if scope=='DSW' else 'formal')/'enterprise'/token/'COMPLETE.json'
        assert read(gpath)['raw']==read(cache)['raw']
        score=np.load(d['arrays']['path'])['singleton_ePDMS'][0]
        cases.append(dict(token=token,population='TRAIN',domain='enterprise',global_index=115434+index,
            generation=ref(gpath),cache=ref(cache),feedback=ref(path),baseline_ePDMS_per_noise=score.tolist(),
            ancestor_variant_weight=read(gpath)['source_ancestry_weight']))
    if scope=='real16' and cases:
        cases=[dict(cases[i%len(cases)],engineering_slot=i) for i in range(16)]
    result=dict(status='READY_S216_CURRENT_IL_GT_PAIR_CASES',scope=scope,cases=cases,scenes=len(cases),
        criterion='current IL S0 official SYNTHETIC singleton ePDMS <70',
        caps=[.005,.02,.1],initial_updates=24,snapshots_every=4,initial_lr_factor=.25,
        warm_extension_updates=40,warm_lr_factor=.125,maximum_total_updates_per_cap=64,
        synthetic_isolated_EC_not_real_population_marginal=True,
        endpoint_criterion='S0 >90 and positive gain against same current IL Base',
        no_old_RL_or_IL_hidden_teachers=True,engineering_only=scope=='DSW')
    save(PAIR/scope/'CASES.json',result)
    print('S216_PAIR_CASES_READY',scope,len(cases),flush=True)

def optimize(model,case,pool,out,steps=24,initial=None,lr_factor=.25):
    import numpy as np,torch
    if (out/'COMPLETE.json').exists():return read(out/'COMPLETE.json')
    begin=time.monotonic();info=model.prepare(case);base=info['native'].cpu().numpy();saved=[];pending=[]
    for cap in [.005,.02,.1]:
        folder=out/f'cap{cap:g}'
        if (folder/'COMPLETE.json').exists():saved.append(read(folder/'COMPLETE.json'));continue
        radius=cap*float(model.z[0,model.mask].norm())/int(model.mask.sum())**.5
        delta=torch.nn.Parameter(torch.zeros(384,device='cuda') if initial is None else torch.tensor(initial[cap],device='cuda'))
        optimizer=torch.optim.Adam([delta],lr=max(radius/384**.5*lr_factor,1e-6))
        records=[];parameters=[];gradients=[]
        for step in range(steps+1):
            optimizer.zero_grad(set_to_none=True);edited,stat=model.edit(delta,cap);plan=model.predict(edited,case['token'])
            assert torch.isfinite(plan).all()
            if step==0 and initial is None:assert torch.equal(plan.detach(),info['native'])
            scales=plan.new_tensor([40.,10.])
            loss=torch.nn.functional.smooth_l1_loss(plan[:,:2]/scales,model.target[:,:2]/scales)+.1*(1-torch.cos(plan[:,2]-model.target[:,2])).mean()
            assert torch.isfinite(loss)
            if step%4==0 or step==steps:
                records.append(dict(arm=f'iteration{step}',noise=0,trajectory=plan.detach().cpu().numpy(),surrogate=float(loss.detach())))
                parameters.append(delta.detach().cpu().numpy().copy())
            if step<steps:
                loss.backward();assert delta.grad is not None and torch.isfinite(delta.grad).all()
                gradients.append(float(delta.grad.norm()));optimizer.step()
                with torch.no_grad():delta.mul_(torch.clamp(delta.new_tensor(radius)/delta.norm().clamp_min(1e-12),max=1.))
        folder.mkdir(parents=True,exist_ok=True);artifact=folder/'CANDIDATES.npz'
        assert not artifact.exists();np.savez(artifact,parameters=np.asarray(parameters),trajectories=np.asarray([r['trajectory'] for r in records]),
            GT=model.target.cpu().numpy(),base_mean=model.z[0,model.mask].mean(0).cpu().numpy())
        from s216_pair_metric_v1 import score
        jobs=records+[dict(arm='GT_geometry_not_executable',noise=0,trajectory=model.target.cpu().numpy()),dict(arm='Base_reference',noise=0,trajectory=base)]
        pending.append((folder,cap,records,parameters,gradients,artifact,pool.submit(score,dict(case=case,records=jobs))))
    for folder,cap,records,parameters,gradients,artifact,future in pending:
        scores=future.result(timeout=1800)
        assert abs(scores[-1]['gain_against_current_IL_Base'])<1e-8
        chosen=max(range(len(parameters)),key=lambda j:(scores[j]['selection_objective'],-j))
        with torch.no_grad():
            changed,stat=model.edit(torch.tensor(parameters[chosen],device='cuda'),cap)
            plans=np.asarray([model.predict(changed,case['token'],n).cpu().numpy() for n in range(5)])
            assert np.array_equal(plans[0],records[chosen]['trajectory'])
            selected=folder/'SELECTED.npz';assert not selected.exists()
            np.savez(selected,base_mean=model.z[0,model.mask].mean(0).cpu().numpy(),teacher_mean=changed[0,model.mask].mean(0).cpu().numpy(),
                effective_delta=stat['actual_delta_mean'].cpu().numpy(),request_delta=parameters[chosen],trajectories=plans)
        value=dict(status='COMPLETE_S216_GT_OPTIMIZED_CAP',cap=cap,steps=steps,gradients=gradients,
            selected=scores[chosen],selected_index=chosen,scores=scores,selected_artifact=ref(selected),artifact=ref(artifact),
            relative_edit=stat['relative_edit'],surrogate_losses=[r['surrogate'] for r in records],privileged=True,deployable=False)
        assert value['relative_edit']<=cap+1e-7
        save(folder/'COMPLETE.json',value);saved.append(value)
    model.verify();best=max(saved,key=lambda d:d['selected']['selection_objective'])
    from s216_pair_metric_v1 import score
    plans=np.load(best['selected_artifact']['path'])['trajectories']
    scores=pool.submit(score,dict(case=case,records=[dict(arm='fixed_S0_repair',noise=n,trajectory=plans[n]) for n in range(5)])).result(timeout=1800)
    assert abs(scores[0]['selection_objective']-best['selected']['selection_objective'])<1e-8
    value=dict(status='COMPLETE_S216_SYNTHETIC_PRIVILEGED_GT_PAIR',token=case['token'],global_index=case['global_index'],
        best_cap=best['cap'],best=ref(out/f'cap{best["cap"]:g}/COMPLETE.json'),caps=[ref(out/f'cap{x["cap"]:g}/COMPLETE.json') for x in saved],
        high_quality_S0=bool(scores[0]['synthetic_singleton_ePDMS']>90 and scores[0]['gain_against_current_IL_Base']>0),
        transfer_scores=scores,mean5=float(np.mean([r['synthetic_singleton_ePDMS'] for r in scores])),
        seconds=time.monotonic()-begin,initialization='zero' if initial is None else 'own initial cap best endpoint',
        gradient_steps=steps,lr_factor=lr_factor,native_error=info['native_error'],
        synthetic_isolated_EC_not_real_population_marginal=True,frame_type='SYNTHETIC',no_original_human_exemption=True,
        case=case,model_source=model.source,engineering_only=case.get('engineering_only',False))
    save(out/'COMPLETE.json',value);return value

def worker(a):
    from s216_pair_model_v1 import Model
    import numpy as np,torch
    assert torch.cuda.device_count()==1;model=Model();cases=read(PAIR/a.scope/'CASES.json')['cases'][a.rank::a.world]
    from s216_pair_metric_v1 import initialize
    records=[]
    with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        for case in cases:
            case=dict(case,engineering_only=a.scope!='formal')
            folder=PAIR/a.scope/'cases'/(case['token']+(f'_slot{case["engineering_slot"]:02d}' if a.scope=='real16' else ''))
            if (folder/'COMPLETE.json').exists():
                prior=read(folder/'COMPLETE.json');assert prior['token']==case['token']
                records.append(ref(folder/'COMPLETE.json'));continue
            first=optimize(model,case,pool,folder/'initial',steps=24 if a.scope=='formal' else 4)
            chosen=first;extension=None
            if a.scope=='formal' and not first['high_quality_S0']:
                requests={}
                for cap in [.005,.02,.1]:
                    capproof=read(folder/'initial'/f'cap{cap:g}/COMPLETE.json')
                    requests[cap]=np.load(capproof['selected_artifact']['path'])['request_delta'].copy()
                extension=optimize(model,case,pool,folder/'warm40',steps=40,initial=requests,lr_factor=.125)
                assert read(extension['best']['path'])['selected']['selection_objective']>=read(first['best']['path'])['selected']['selection_objective']-1e-8
                if extension['high_quality_S0']:chosen=extension
            save(folder/'COMPLETE.json',dict(status='COMPLETE_S216_BOUNDED_PAIRING_CASE',token=case['token'],
                initial=ref(folder/'initial/COMPLETE.json'),extension=ref(folder/'warm40/COMPLETE.json') if extension else None,
                chosen=ref(folder/('warm40' if chosen is extension else 'initial')/'COMPLETE.json'),
                high_quality_S0=chosen['high_quality_S0'],engineering_only=a.scope!='formal'))
            records.append(ref(folder/'COMPLETE.json'));progress(len(records),len(cases),'S216_synthetic_GT_pair_optimization')
    save(PAIR/a.scope/'workers'/f'rank{a.rank:03d}.json',dict(status='COMPLETE_S216_PAIR_WORKER',rank=a.rank,world=a.world,
                records=records,engineering_only=a.scope!='formal',physical_device=os.environ.get('S216_PHYSICAL_DEVICE','DSW')))

def child_environment(device):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,PYTHONDONTWRITEBYTECODE='1')
    env.pop('COMPUTE_POOL_RUN_DIR',None)
    return env

def launch(a):
    import subprocess
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    if a.scope=='formal':assert read(PAIR/'REAL16_ACCEPTANCE_V1.json')['status']=='PASS_S216_SYNTHETIC_GT_OPTIMIZATION_ACTUAL16'
    folder=PAIR/a.scope/f'launch{a.shard:02d}';folder.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for local,device in enumerate(devices):
            rank=16*a.shard+local;handle=(folder/f'rank{rank:03d}.log').open('x')
            command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,
                '--rank',str(rank),'--world',str(16*a.shards)]
            jobs.append((subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT,
                env=dict(child_environment(device),S216_PHYSICAL_DEVICE=device)),handle))
        while any(p.poll() is None for p,_ in jobs):
            assert all(p.poll() in [None,0] for p,_ in jobs),[p.poll() for p,_ in jobs]
            progress(sum(p.poll()==0 for p,_ in jobs),16,'S216_pair_workers_'+a.scope);time.sleep(15)
        assert all(p.returncode==0 for p,_ in jobs)
        save(folder/'COMPLETE.json',dict(status='COMPLETE_S216_PAIR_POOL',scope=a.scope,shard=a.shard,world=16*a.shards,
            one_optimization_process_per_GPU=True,no_same_GPU_training_overlap=True))
    finally:
        for p,_ in jobs:
            if p.poll() is None:p.terminate()
        for p,handle in jobs:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            handle.close()

def accept(a):
    import numpy as np
    cases=read(PAIR/a.scope/'CASES.json')['cases'];tokens=[];rows=[];hours=0.
    world=16 if a.scope=='real16' else 16*a.shards
    for rank in range(world):
        proof=read(PAIR/a.scope/'workers'/f'rank{rank:03d}.json')
        if a.scope=='real16':assert len(proof['records'])==1 and proof['engineering_only']
        for reference in proof['records']:
            assert ref(reference['path'])==reference
            result=read(reference['path']);chosen=read(result['chosen']['path']);tokens.append(chosen['global_index'])
            assert chosen['native_error']<2e-4 and chosen['frame_type']=='SYNTHETIC' and chosen['no_original_human_exemption']
            expected=4 if a.scope=='real16' else 24
            for stage,steps in [('initial',expected),('extension',40)]:
                if not result.get(stage):continue
                stageproof=read(result[stage]['path']);hours+=stageproof['seconds']/3600
                for reference_cap in stageproof['caps']:
                    cap=read(reference_cap['path']);assert cap['steps']==steps and len(cap['gradients'])==steps
                    assert np.isfinite(cap['gradients']).all() and cap['relative_edit']<=cap['cap']+1e-7
                    assert ref(cap['selected_artifact']['path'])==cap['selected_artifact']
            rows.append(dict(token=chosen['token'],index=chosen['global_index'],qualified=result['high_quality_S0'],
                selected=chosen['best'],source=reference,case=chosen['case'],transfer=chosen['transfer_scores'],mean5=chosen['mean5']))
    assert sorted(tokens)==sorted(c['global_index'] for c in cases)
    if a.scope=='formal':assert len(tokens)==len(set(tokens))
    path=PAIR/('REAL16_ACCEPTANCE_V1.json' if a.scope=='real16' else 'FULL_ACCEPTANCE_V1.json')
    save(path,dict(status='PASS_S216_SYNTHETIC_GT_OPTIMIZATION_ACTUAL16' if a.scope=='real16' else 'PASS_S216_FULL_SYNTHETIC_GT_PAIRING',
        cases=len(cases),qualified=sum(r['qualified'] for r in rows),rows=rows,approx_GPU_worker_hours=hours,
        engineering_only=a.scope=='real16',source_manifest=ref(PAIR/a.scope/'CASES.json'),
        identical_main_optimizer_budget=True,metric='official SYNTHETIC isolated-scene v2, valid-no-EC rule',
        not_real_population_conditional_EC=True))
    print('S216_PAIR_OPTIMIZATION_ACCEPTED',a.scope,len(rows),sum(r['qualified'] for r in rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','launch','accept']);p.add_argument('--scope',choices=['DSW','real16','formal'],default='DSW')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args()
    prepare(a.scope) if a.action=='prepare' else globals()[a.action](a)
