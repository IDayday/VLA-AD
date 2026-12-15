"""Optional constant-K/V reuse for the existing K32 full-feedback kernel.

No model, data, candidates, noise or numerical tolerance changes. Only use on
unclaimed shards after real-G numerical/metric and actual16-device parity gates.
"""
from b13_common import *
import argparse,shutil

BASE=ROOT/'stage8_multi_experts/IL_v1/run_v1'
ENG=BASE/'engineering_crosskv_v1'
CODE=ENG/'code'


def build(a):
    check_code();import numpy as np
    source=BASE/'code';proof=read(BASE/'CODE_BUILD.json')
    assert not CODE.exists();CODE.mkdir(parents=True)
    for name,digest in proof['files'].items():
        assert sha(source/name)==digest,name;shutil.copy2(source/name,CODE/name)
    path=CODE/'b13_feedback_batch_kernel.py'
    with path.open('a') as out:
        out.write('''\n# Engineering-only: all five noise streams share the same edited scene K/V.\n_b13_uncached_candidate_chains = candidate_chains\ndef candidate_chains(head,z,aux,mask,delta,token):\n from b11_e2e_runtime import CrossKV\n if not hasattr(head,'_b13_feedback_crosskv'):\n  head._b13_feedback_crosskv=CrossKV(head)\n cache=head._b13_feedback_crosskv\n cache.begin(True)\n try:\n  result=_b13_uncached_candidate_chains(head,z,aux,mask,delta,token)\n  head._b13_feedback_crosskv_last_hits=cache.hits\n  return result\n finally:\n  cache.end()\n''')
    path=CODE/'b13_mixed_library.py';text=path.read_text()
    needle='candidate_batching=True,original_five_noise_streams=True'
    assert text.count(needle)==1
    text=text.replace(needle,needle+",constant_cross_attention_KV_reused=True,crosskv_gate=str(ROOT/'stage8_multi_experts/IL_v1/run_v1/engineering_crosskv_v1/REAL16_GATE.json')")
    path.write_text(text)
    shutil.copy2(Path(__file__),CODE/Path(__file__).name)
    shutil.copy2(ROOT/'PLAN.md',CODE/'PLAN_SNAPSHOT.md')
    for path in CODE.glob('*.py'):compile(path.read_text(),str(path),'exec')
    meta=read(BASE/'DATA.json');truth=np.load(read(BASE/'base/behavior/COMPLETE.json')['components_path'],mmap_mode='r')
    training=set(meta['indices']['TRAIN']);groups=[[],[],[]];needed=[16,16,32];seen=set()
    completed=BASE/'library/K32/L15/full/workers'
    for receipt in sorted(completed.glob('*/chunks/*/COMPLETE.json')):
        done=read(receipt);payload=np.load(done['result']['path'])
        for offset,index in enumerate(payload['indices']):
            i=int(index)
            if i not in training or i in seen:continue
            value=100*truth[i,0,0];group=0 if value<70 else 1 if value<=90 else 2
            if len(groups[group])>=needed[group]:continue
            seen.add(i);groups[group].append(dict(index=i,offset=offset,chunk=ref(receipt)))
        if all(len(g)==n for g,n in zip(groups,needed)):break
    assert [len(g) for g in groups]==needed,[len(g) for g in groups]
    panel=groups[0]+groups[1]+groups[2]
    atomic(ENG/'PANEL.json',dict(status='FROZEN_CROSSKV_TRAIN_ENGINEERING_PANEL',time=stamp(),cases=panel,
        DSW_indices=list(range(2))+list(range(16,18))+list(range(32,36)),TRAIN_only=True,
        group_counts=needed,reference='already completed original-K32-L15 full-feedback chunks',
        candidates=32,noises=5,unchanged_Base_reused=True),True)
    atomic(ENG/'CODE_BUILD.json',dict(status='FROZEN_CROSSKV_ENGINEERING_CONTEXT',time=stamp(),
        source=ref(BASE/'CODE_BUILD.json'),files={p.name:sha(p) for p in CODE.glob('*.py')},
        same_scientific_context=True,only_inference_KV_reuse_and_provenance_changed=True),True)
    print('CROSSKV_CONTEXT_READY',len(panel),flush=True)


def worker(a):
    environment(f'crosskv_engineering/{a.scope}/{a.rank}');check_code()
    import torch,numpy as np,concurrent.futures,multiprocessing
    from b13_il_library import Inputs,head
    from b13_feedback_batch_kernel import candidate_chains,_b13_uncached_candidate_chains
    from b13_mixed_feedback import score,score_init,FIELDS
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    spec=read(ENG/'PANEL.json');rows=spec['cases']
    if a.scope=='DSW':rows=[rows[j] for j in spec['DSW_indices']]
    rows=rows[a.rank::a.world];model=head();reader=Inputs(BASE/'input_cache/COMPLETE.json')
    cases=read(BASE/'library/CASES.json')['cases'];checks=[];out=ENG/a.scope/f'workers/{a.rank:03d}'
    with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scorer:
        for number,item in enumerate(rows):
            receipt=read(item['chunk']['path']);saved=np.load(receipt['result']['path']);j=item['offset'];i=item['index']
            assert int(saved['indices'][j])==i;entry=reader.one(i)
            z=torch.tensor(entry['z'],device='cuda')[None];aux=torch.tensor(entry['aux'],device='cuda')[None]
            mask=torch.tensor(entry['mask'],device='cuda');delta=torch.tensor(saved['delta'][j,1:],device='cuda')
            assert delta.shape==(32,384);versions={name:p._version for name,p in model.named_parameters()}
            with torch.no_grad():
                if number==0:
                    _b13_uncached_candidate_chains(model,z,aux,mask,delta,cases[i]['token'])
                    candidate_chains(model,z,aux,mask,delta,cases[i]['token'])
                torch.cuda.synchronize();start=time.perf_counter()
                old_state,old_plan=_b13_uncached_candidate_chains(model,z,aux,mask,delta,cases[i]['token'])
                torch.cuda.synchronize();old_ms=1000*(time.perf_counter()-start)
                torch.cuda.synchronize();start=time.perf_counter()
                new_state,new_plan=candidate_chains(model,z,aux,mask,delta,cases[i]['token'])
                torch.cuda.synchronize();new_ms=1000*(time.perf_counter()-start)
            state_error=float((new_state-old_state).abs().max());plan_error=float((new_plan-old_plan).abs().max())
            actual=new_plan.cpu().numpy();reference=saved['trajectories'][j,1:];gold_error=float(abs(actual-reference).max())
            assert state_error<2e-5 and plan_error<2e-4 and gold_error<2e-4,(i,state_error,plan_error,gold_error)
            assert model._b13_feedback_crosskv_last_hits>0
            assert all(p._version==versions[name] for name,p in model.named_parameters())
            target_error=None
            if saved['is_teacher'][j]:
                target_error=float(abs(new_state[:,0].cpu().numpy()-saved['teacher_final'][j,1:]).max());assert target_error<2e-5,target_error
            case=cases[i]
            records=[dict(arm=str(k+1),seed_index=n,trajectory=actual[k,n].tolist()) for k in range(32) for n in range(5)]
            feedback=scorer.submit(score,dict(row=case,token=case['token'],metric_cache=case['metric_cache'],
                metric_sha256=sha(case['metric_cache']),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=records)).result(timeout=3600)
            values=np.zeros((32,5,7),np.float64)
            for record in feedback:values[int(record['arm'])-1,record['seed_index']]=[record['score'][field] for field in FIELDS]
            truth=saved['components'][j,1:];metric_error=100*float(abs(values[...,0]-truth[...,0]).max())
            assert metric_error<=.001 and np.array_equal(values[...,1:3],truth[...,1:3]),(i,metric_error)
            checks.append(dict(index=i,uncached_ms=old_ms,cached_ms=new_ms,speedup=old_ms/new_ms,
                cache_hits=model._b13_feedback_crosskv_last_hits,normalized_state_error=state_error,
                trajectory_error=plan_error,versus_existing_feedback_trajectory_error=gold_error,
                teacher_state_error=target_error,maximum_true_PDMS_error=metric_error,
                NC_DAC_exact=True,parameter_versions_unchanged=True))
            atomic(out/'LIVE.json',dict(time=stamp(),done=number+1,total=len(rows)))
    atomic(out/'COMPLETE.json',dict(status='COMPLETE_CROSSKV_PARITY_RANK',time=stamp(),scope=a.scope,
        rank=a.rank,world=a.world,checks=checks),True)


def pool(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=ENG/'real16/launch';folder.mkdir(parents=True,exist_ok=True);children=[]
    for rank in range(64):
        log=(folder/f'rank{rank:03d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope','real16','--rank',str(rank),'--world','64']
        children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank%16]),stdout=log,stderr=subprocess.STDOUT),log,rank))
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,returncode=rc))
    assert not errors,errors
    atomic(ENG/'real16/POOL_COMPLETE.json',dict(status='COMPLETE_CROSSKV_REAL16_POOL',time=stamp(),workers=64,devices=16),True)


def gate(a):
    check_code();import numpy as np
    world=1 if a.scope=='DSW' else 64;checks=[]
    for rank in range(world):
        done=read(ENG/a.scope/f'workers/{rank:03d}/COMPLETE.json');assert done['status']=='COMPLETE_CROSSKV_PARITY_RANK';checks+=done['checks']
    expected=8 if a.scope=='DSW' else 64
    assert len(checks)==expected and len({r['index'] for r in checks})==expected
    median=float(np.median([r['speedup'] for r in checks]));maximum=max(r['maximum_true_PDMS_error'] for r in checks)
    assert all(r['NC_DAC_exact'] and r['cache_hits']>0 and r['parameter_versions_unchanged'] for r in checks)
    atomic(ENG/(a.scope.upper()+'_GATE.json'),dict(status='PASS_CROSSKV_DSW_PARITY' if a.scope=='DSW' else 'PASS_CROSSKV_REAL16_PARITY',
        time=stamp(),cases=expected,workers=world,devices=1 if world==1 else 16,checks=checks,
        median_inference_speedup=median,maximum_true_PDMS_error=maximum,
        source_panel=ref(ENG/'PANEL.json'),code=ref(ENG/'CODE_BUILD.json'),
        switch_only_if_material_speedup=median>=1.15,no_scientific_changes=True),True)
    print('CROSSKV_GATE',a.scope,'cases',expected,'median speedup',median,'maxPDMS',maximum,flush=True)


def switch(a):
    check_code();from b13_queue_adjust import hold
    gate=read(ENG/'REAL16_GATE.json');assert gate['status']=='PASS_CROSSKV_REAL16_PARITY'
    if not gate['switch_only_if_material_speedup']:
        atomic(ENG/'SWITCH_DECISION.json',dict(status='NO_CROSSKV_SWITCH_MARGINAL_BENEFIT',time=stamp(),gate=ref(ENG/'REAL16_GATE.json')),True);return
    tasks=[];records=[]
    for label in ['L15','L1']:
        for q in range(16):
            old=f'b13_multi_IL_v1_K32_{label}_full{q}';original=read(POOL/'tasks'/f'{old}.json')
            if not hold(old,'Real16/64-worker constant-scene KV reuse passed unchanged trajectories, teacher states, truePDMS and material inference speedup; own unclaimed shard only'):continue
            new=f'b13_r115_crosskv_IL_v1_K32_{label}_full{q}'
            tasks.append(submit(new,CODE/'b13_il_v1_clean_library.py',original['arguments'],gpu=16,cpu=112,
                needs=original['requires']+[need(ENG/'REAL16_GATE.json','PASS_CROSSKV_REAL16_PARITY')],priority=150))
            records.append(dict(original=old,replacement=new,output_shard_unchanged=True,source_script=ref(original['script'])))
    atomic(ROOT/'resources/submissions/r115_crosskv_unclaimed_full_feedback.json',dict(time=stamp(),tasks=tasks,replacements=records,
        gate=ref(ENG/'REAL16_GATE.json'),no_running_tasks_stopped=True,no_scientific_inputs_or_scores_changed=True),True)
    atomic(ENG/'SWITCH_DECISION.json',dict(status='CROSSKV_UNCLAIMED_SHARDS_ONLY_SWITCHED',time=stamp(),tasks=tasks,
        source=ref(ROOT/'resources/submissions/r115_crosskv_unclaimed_full_feedback.json')),True)
    print('CROSSKV_NEW_SHARDS',len(tasks),flush=True)


def strict_switch(a):
    """A cache substitution need not change even auxiliary supervision labels."""
    check_code();gate=read(ENG/'REAL16_GATE.json')
    assert gate['status']=='PASS_CROSSKV_REAL16_PARITY' and gate['cases']==64 and gate['devices']==16
    code=read(ENG/'CODE_BUILD.json');assert ref(ENG/'CODE_BUILD.json')==gate['code']
    for name,digest in code['files'].items():assert sha(CODE/name)==digest,name
    exact=all(row['normalized_state_error']==0. and row['trajectory_error']==0.
        and row['versus_existing_feedback_trajectory_error']==0. and row['maximum_true_PDMS_error']==0.
        and row['teacher_state_error'] in [None,0.] for row in gate['checks'])
    atomic(ENG/'STRICT_SWITCH_DECISION.json',dict(status='PASS_STRICT_EXACT_CROSSKV_SWITCH_GUARD' if exact else 'NO_CROSSKV_SWITCH_NONEXACT_LABELS',
        time=stamp(),source=ref(ENG/'REAL16_GATE.json'),exact_trajectories_and_teacher_states_and_scores=exact,
        preserves_six_component_training_labels_by_exact_trajectory_identity=exact),True)
    if not exact:return
    result=subprocess.run([sys.executable,'-u','-B',str(CODE/Path(__file__).name),'switch'],cwd=W,env=os.environ.copy())
    assert result.returncode==0,result.returncode


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['build','worker','pool','gate','switch','strict_switch'])
    parser.add_argument('--scope',default='DSW');parser.add_argument('--rank',type=int,default=0);parser.add_argument('--world',type=int,default=1)
    args=parser.parse_args();globals()[args.action](args)
