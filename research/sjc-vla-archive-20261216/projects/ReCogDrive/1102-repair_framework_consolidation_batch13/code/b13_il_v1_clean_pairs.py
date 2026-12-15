"""Clean official-IL/PDMS endpoints. Only exact prior IL/PDMS attempts are reusable."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=ROOT/'stage4_il_v1_clean'
OLD=ROOT/'stage4_il_v1'


def prepare():
    check_code();import numpy as np
    oldbase=read(OLD/'base/COMPLETE.json');meta=read(NV/'resources/DATA.json')
    values=np.load(oldbase['components_path'],mmap_mode='r')
    attempted=read(OLD/'pairs/FRESH_ACCEPTANCE.json')
    assert attempted['status']=='COMPLETE_B13_IL_V1_FRESH_GT_BACKFILL'
    reusable={r['index']:r['source'] for r in attempted['rows']}
    cases=[];new=[]
    for i in meta['indices']['TRAIN']:
        if values[i,0,0]>=.7:continue
        c=dict(meta['rows'][i],domain='REAL_REPLAY',identity='REAL|'+meta['rows'][i]['token'],baseline_PDMS_S0=float(values[i,0,0]*100))
        old='/mnt/sjc_workspace/ReCogDrive/'
        if c['metric_cache'].startswith(old):c['metric_cache']=str(W/c['metric_cache'][len(old):])
        if i in reusable:
            proof=reusable[i];d=read(proof['path']);assert sha(proof['path'])==proof['sha256']
            assert d['source']==ref(OLD/'base/COMPLETE.json') and d['index']==i and len(d['transfer'])==5
            for cap in [.005,.02,.1]:
                result=read(Path(proof['path']).parent/f'cap{cap:g}/COMPLETE.json')
                assert result['steps']==24 and result['base_native_error']<2e-4 and len(result['gradients'])==24
            c['prior_exact_IL_PDMS_attempt']=proof
        else:new.append(c)
        cases.append(c)
    assert len(cases)==4537 and len(new)==3666 and len(reusable)==871
    atomic(BASE/'base/COMPLETE.json',dict(oldbase,reused_exact_IL_PDMS_Base=ref(OLD/'base/COMPLETE.json')),True)
    np.random.default_rng(2026111379).shuffle(new)
    atomic(BASE/'pairs/CASES.json',dict(status='READY_B13_CLEAN_IL_PDMS_FAILURE_CASES',time=stamp(),cases=cases,scenes=len(cases),new_cases=new,new_scenes=len(new),exact_existing_attempts=871,source_IL_G=ref(RUN/'behavior_teacher/COMPLETE.json'),Base=ref(OLD/'base/COMPLETE.json'),caps=[.005,.02,.1],initial_steps=24,warm_additional_steps=40,old_RL_or_IL_v2_states_used=False),True)
    print('CLEAN_IL_V1_PAIRS_PREPARED',len(cases),len(new),flush=True)


def model():
    from b13_il_v1_pairs import Model
    return Model()


def initial_path(case):
    return Path(case['prior_exact_IL_PDMS_attempt']['path']) if 'prior_exact_IL_PDMS_attempt' in case else BASE/f'pairs/initial/cases/{case["global_index"]:06d}/COMPLETE.json'


def warm_optimize(m,case,scoring,folder,steps):
    import numpy as np,torch
    from b13_strength_collect import score
    if (folder/'COMPLETE.json').exists():return
    source=initial_path(case);initial=read(source);assert not initial['high_quality_S0']
    info=m.prepare(case);pending=[];saved=[];begin=time.monotonic()
    for cap in [.005,.02,.1]:
        oldcap=read(source.parent/f'cap{cap:g}/COMPLETE.json')
        z=np.load(oldcap['selected_artifact']['path'])
        out=folder/f'cap{cap:g}';out.mkdir(parents=True,exist_ok=True)
        delta=torch.nn.Parameter(torch.tensor(z['request_delta'],device='cuda'))
        radius=cap*m.z[0,m.mask].norm().item()/float(m.mask.sum())**.5
        opt=torch.optim.Adam([delta],lr=max(radius/384**.5*.125,1e-6))
        plans=[];parameters=[];gradients=[];losses=[]
        for step in range(steps+1):
            opt.zero_grad(set_to_none=True);edited,stat=m.edit(delta,cap);plan=m.predict(edited,case['token'])
            loss=torch.nn.functional.smooth_l1_loss(plan[:,:2]/plan.new_tensor([40.,10.]),m.target[:,:2]/plan.new_tensor([40.,10.]))+.1*(1-torch.cos(plan[:,2]-m.target[:,2])).mean()
            assert torch.isfinite(loss)
            if step==0:assert np.array_equal(plan.detach().cpu().numpy(),z['trajectories'][0])
            if step%4==0 or step==steps:
                plans.append(plan.detach().cpu().numpy());parameters.append(delta.detach().cpu().numpy().copy());losses.append(float(loss.detach()))
            if step<steps:
                loss.backward();assert torch.isfinite(delta.grad).all();gradients.append(float(delta.grad.norm()));opt.step()
                with torch.no_grad():delta.mul_(torch.clamp(delta.new_tensor(radius)/delta.norm().clamp_min(1e-12),max=1.))
        artifact=npz(out/'CANDIDATES.npz',parameters=np.array(parameters),trajectories=np.array(plans),GT=m.target.cpu().numpy(),base_mean=m.z[0,m.mask].mean(0).cpu().numpy())
        records=[dict(arm=f'warm_iteration{j*4}',seed_index=0,trajectory=p.tolist()) for j,p in enumerate(plans)]+[dict(arm='GT_reference_not_executable',seed_index=0,trajectory=m.target.cpu().numpy().tolist())]
        job=dict(token=case['token'],metric_cache=case['metric_cache'],metric_sha256=sha(case['metric_cache']),scoring=m.cfg['scoring'],records=records,row=case)
        pending.append((cap,out,parameters,plans,gradients,losses,artifact,oldcap,scoring.submit(score,job)))
    for cap,out,parameters,plans,gradients,losses,artifact,oldcap,future in pending:
        feedback=future.result(timeout=1800)
        assert abs(feedback[0]['score']['score']*100-oldcap['selected_PDMS'])<1e-8
        chosen=max(range(len(parameters)),key=lambda j:(feedback[j]['score']['score'],-j))
        with torch.no_grad():
            edited,stat=m.edit(torch.tensor(parameters[chosen],device='cuda'),cap)
            transfer=np.array([m.predict(edited,case['token'],n).cpu().numpy() for n in range(5)])
            assert np.array_equal(transfer[0],plans[chosen])
        selected=npz(out/'SELECTED.npz',base_mean=m.z[0,m.mask].mean(0).cpu().numpy(),teacher_mean=edited[0,m.mask].mean(0).cpu().numpy(),effective_delta=stat['actual_delta_mean'].cpu().numpy(),request_delta=parameters[chosen],trajectories=transfer)
        result=dict(status='COMPLETE_B13_CLEAN_IL_PDMS_WARM_CAP',time=stamp(),cap=cap,steps=steps,total_max_updates=24+steps,selected_PDMS=feedback[chosen]['score']['score']*100,selected=feedback[chosen],feedback=feedback,selected_artifact=selected,artifact=artifact,gradients=gradients,surrogate_losses=losses,relative_edit=stat['relative_edit'],base_native_error=info['native_error'],initial_cap=ref(initial_path(case).parent/f'cap{cap:g}/COMPLETE.json'))
        atomic(out/'COMPLETE.json',result,True);saved.append(result)
    m.verify();best=max(saved,key=lambda x:x['selected_PDMS'])
    plans=np.load(best['selected_artifact']['path'])['trajectories']
    job=dict(token=case['token'],metric_cache=case['metric_cache'],metric_sha256=sha(case['metric_cache']),scoring=m.cfg['scoring'],records=[dict(arm='fixed_S0_selected',seed_index=n,trajectory=p.tolist()) for n,p in enumerate(plans)],row=case)
    transfer=scoring.submit(score,job).result(timeout=1800)
    assert abs(transfer[0]['score']['score']*100-best['selected_PDMS'])<1e-8
    assert best['selected_PDMS']>=max(r['score']['score']*100 for r in initial['transfer'][:1])-1e-8
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_CLEAN_IL_PDMS_WARM_CASE',time=stamp(),index=case['global_index'],token=case['token'],best_cap=best['cap'],best=ref(folder/f'cap{best["cap"]:g}/COMPLETE.json'),high_quality_S0=best['selected_PDMS']>90,transfer=transfer,source_initial=ref(source),seconds=time.monotonic()-begin,source=ref(BASE/'base/COMPLETE.json'),privileged=True,deployable=False),True)


def worker(a):
    finished=BASE/f'pairs/{a.phase}/{a.scope}/workers/{a.rank:03d}/COMPLETE.json'
    if finished.exists():
        assert read(finished)['status']=='COMPLETE_B13_CLEAN_IL_PAIR_RANK'
        return
    environment(f'IL_v1_clean_pairs/{a.phase}/{a.scope}/{a.rank}');check_code();import torch
    import b13_newbase_pairs as kernel
    from b13_strength_collect import score_init
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    kernel.S6=BASE;manifest=read(BASE/'pairs/CASES.json' if a.phase=='initial' else BASE/'pairs/WARM_CASES.json')
    cases=manifest['new_cases'] if a.phase=='initial' else manifest['cases']
    cases=cases[:1] if a.scope=='DSW' else cases[:16] if a.scope=='real16' else cases
    cases=cases[a.rank::a.world];m=model();start=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring:
        for j,case in enumerate(cases):
            folder=BASE/f'pairs/{a.phase}/cases/{case["global_index"]:06d}' if a.scope=='formal' else BASE/f'pairs/{a.phase}/{a.scope}/cases/{case["global_index"]:06d}'
            if a.phase=='initial':kernel.optimize(m,case,scoring,folder,steps=24 if a.scope=='formal' else 4)
            else:warm_optimize(m,case,scoring,folder,steps=40 if a.scope=='formal' else 4)
            atomic(BASE/f'pairs/{a.phase}/{a.scope}/workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(cases),seconds=time.monotonic()-start))
    atomic(BASE/f'pairs/{a.phase}/{a.scope}/workers/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_CLEAN_IL_PAIR_RANK',time=stamp(),scenes=len(cases),phase=a.phase,scope=a.scope),True)


def pool(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=BASE/f'pairs/{a.phase}/{a.scope}/pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
    for j,device in enumerate(devices):
        rank=a.pool*16+j;log=(folder/f'rank{rank:03d}.log').open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--phase',a.phase,'--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,returncode=rc))
    assert not errors,errors
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_CLEAN_IL_PAIR_POOL',time=stamp(),phase=a.phase,scope=a.scope,pool=a.pool),True)


def audit(a):
    check_code();import numpy as np
    manifest=read(BASE/'pairs/CASES.json' if a.phase=='initial' else BASE/'pairs/WARM_CASES.json')
    cases=manifest['new_cases'] if a.phase=='initial' else manifest['cases']
    cases=cases[:1] if a.scope=='DSW' else cases[:16] if a.scope=='real16' else cases
    rows=[]
    for c in cases:
        p=BASE/f'pairs/{a.phase}/cases/{c["global_index"]:06d}/COMPLETE.json' if a.scope=='formal' else BASE/f'pairs/{a.phase}/{a.scope}/cases/{c["global_index"]:06d}/COMPLETE.json'
        d=read(p);assert d['index']==c['global_index'] and len(d['transfer'])==5
        for cap in [.005,.02,.1]:
            r=read(p.parent/f'cap{cap:g}/COMPLETE.json');steps=(24 if a.phase=='initial' else 40) if a.scope=='formal' else 4
            assert r['base_native_error']<2e-4 and r['relative_edit']<=cap+1e-7 and len(r['gradients'])==steps and np.isfinite(r['gradients']).all()
        rows.append(dict(index=c['global_index'],high_quality_S0=d['high_quality_S0'],source=ref(p)))
    path=BASE/f'pairs/{a.phase}/{a.scope}/ACCEPTANCE.json';value=dict(status='PASS_B13_CLEAN_IL_PAIR_'+a.phase.upper()+'_'+a.scope.upper(),time=stamp(),rows=rows,scenes=len(rows),qualified=sum(r['high_quality_S0'] for r in rows),exact_IL_G=True,official_PDMS=True)
    if path.exists():
        existing=read(path)
        assert {k:v for k,v in existing.items() if k!='time'}=={k:v for k,v in value.items() if k!='time'}
    else:atomic(path,value,True)
    print('CLEAN_IL_PAIR_ACCEPTED',a.phase,a.scope,len(rows),flush=True)


def prepare_warm():
    check_code();allcases=read(BASE/'pairs/CASES.json')['cases'];warm=[];qualified=0
    for c in allcases:
        d=read(initial_path(c));qualified+=d['high_quality_S0']
        if not d['high_quality_S0']:warm.append(c)
    atomic(BASE/'pairs/WARM_CASES.json',dict(status='READY_B13_CLEAN_IL_PDMS_A64_WARM',time=stamp(),cases=warm,scenes=len(warm),initial_qualified=qualified,only_current_IL_PDMS_endpoints=True,additional_updates=40,total_max_updates_per_cap=64,learning_rate_factor=.125),True)


def collect():
    check_code();import numpy as np
    rows=[];sources=[];F=[];D=[];newhigh=0
    manifest=read(BASE/'pairs/CASES.json')
    for c in manifest['cases']:
        p=initial_path(c);d=read(p)
        if not d['high_quality_S0']:
            p=BASE/f'pairs/warm/cases/{c["global_index"]:06d}/COMPLETE.json';d=read(p);newhigh+=d['high_quality_S0']
        if not d['high_quality_S0']:continue
        cap=read(d['best']['path']);assert cap['selected_PDMS']>90
        artifact=cap['selected_artifact'];assert sha(artifact['path'])==artifact['sha256'];z=np.load(artifact['path'])
        f=z['base_mean'].astype(np.float64);delta=z['effective_delta'].astype(np.float64)
        F.append(f);D.append(delta);rows.append(c);sources.append(ref(p))
    assert len(rows)>=64 and len({r['session'] for r in rows})>=8
    f=np.array(F);delta=np.array(D);out=BASE/'expert_fitting';artifact=npz(out/'PAIRS.npz',base=f,teacher=f+delta,delta=delta,indices=np.array([r['global_index'] for r in rows]))
    atomic(out/'PAIRS.json',dict(status='READY_B13_IL_V1_CLEAN_QUALIFIED_PAIRS',time=stamp(),pairs=len(rows),rows=rows,artifact=artifact,sources=sources,all_from_original_IL=True,all_qualified_actual_v1_PDMS=True,no_RL_states=True,no_IL_v2_qualified_states=True,initial_reused_exact_attempts=871,new_initial_attempts=3666,A64_added_qualified=newhigh,failure_manifest=ref(BASE/'pairs/CASES.json')),True)
    atomic(BASE/'pairs/FINAL_ACCEPTANCE.json',dict(status='PASS_B13_CLEAN_IL_PDMS_PAIRING_FULL_WORKFLOW',time=stamp(),failures=4537,qualified=len(rows),A64_added_qualified=newhigh,fit_data=ref(out/'PAIRS.json'),prior_cross_model_cross_metric_reuse_canceled=True),True)
    print('CLEAN_IL_PDMS_FULL_PAIRS_READY',len(rows),flush=True)


def dispatch():
    check_code();code=Path(__file__).resolve();tasks=[];prefix='b13_r079_clean_IL_v1'
    previous=[need(BASE/'pairs/CASES.json','READY_B13_CLEAN_IL_PDMS_FAILURE_CASES')]
    for phase in ['initial','warm']:
        if phase=='warm':previous=[need(BASE/'pairs/WARM_CASES.json','READY_B13_CLEAN_IL_PDMS_A64_WARM')]
        tasks.append(submit(prefix+'_'+phase+'_DSW',code,['worker','--phase',phase,'--scope','DSW','--world',1],gpu=1,cpu=8,needs=previous,priority=65))
        tasks.append(submit(prefix+'_'+phase+'_DSW_gate',code,['audit','--phase',phase,'--scope','DSW'],cpu=8,needs=[need(BASE/f'pairs/{phase}/DSW/workers/000/COMPLETE.json','COMPLETE_B13_CLEAN_IL_PAIR_RANK')],priority=63))
        tasks.append(submit(prefix+'_'+phase+'_real16',code,['pool','--phase',phase,'--scope','real16','--world',16],gpu=16,cpu=64,needs=[need(BASE/f'pairs/{phase}/DSW/ACCEPTANCE.json','PASS_B13_CLEAN_IL_PAIR_'+phase.upper()+'_DSW')],priority=66))
        tasks.append(submit(prefix+'_'+phase+'_real16_gate',code,['audit','--phase',phase,'--scope','real16'],cpu=16,needs=[need(BASE/f'pairs/{phase}/real16/pools/00/COMPLETE.json','COMPLETE_B13_CLEAN_IL_PAIR_POOL')],priority=63))
        for q in range(16):tasks.append(submit(prefix+'_'+phase+f'_formal{q:02d}',code,['pool','--phase',phase,'--pool',q,'--world',256],gpu=16,cpu=96,needs=[need(BASE/f'pairs/{phase}/real16/ACCEPTANCE.json','PASS_B13_CLEAN_IL_PAIR_'+phase.upper()+'_REAL16')],priority=67))
        tasks.append(submit(prefix+'_'+phase+'_formal_gate',code,['audit','--phase',phase],cpu=24,needs=[need(BASE/f'pairs/{phase}/formal/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_CLEAN_IL_PAIR_POOL') for q in range(16)],priority=63))
        if phase=='initial':tasks.append(submit(prefix+'_warm_prepare',code,['prepare_warm'],cpu=16,needs=[need(BASE/'pairs/initial/formal/ACCEPTANCE.json','PASS_B13_CLEAN_IL_PAIR_INITIAL_FORMAL')],priority=63))
    tasks.append(submit(prefix+'_collect',code,['collect'],cpu=24,needs=[need(BASE/'pairs/warm/formal/ACCEPTANCE.json','PASS_B13_CLEAN_IL_PAIR_WARM_FORMAL')],priority=63))
    atomic(ROOT/'resources/submissions/r079_clean_IL_v1_pairs.json',dict(time=stamp(),tasks=tasks,scope='User clean IL/PDMS rebuild; exactly871 native attempts retained,3666 fresh, matchedA64, no historical RL/v2 endpoints'),True)
    print('CLEAN_IL_PDMS_PAIR_GRAPH_SUBMITTED',len(tasks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','audit','prepare_warm','collect','dispatch']);p.add_argument('--phase',choices=['initial','warm'],default='initial');p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);p.add_argument('--pool',type=int,default=0);a=p.parse_args()
    {'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'audit':lambda:audit(a),'prepare_warm':prepare_warm,'collect':collect,'dispatch':dispatch}[a.action]()
