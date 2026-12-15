"""Private optimized-SFT DAG, asynchronous full TUNE, independent budget freezes."""
from b22_optsft_common_v1 import *
from b22_optsft_submit_v2 import submit
from b22_optsft_early_v3 import check as early_science
import fcntl,traceback
POOL=Path('/mnt/workspace/compute-pool/pools/main')
STATE=ROOT/'resources/controller_v6'

def event(kind,data):
    row=json.dumps(dict(time=stamp(),event=kind,data=data),ensure_ascii=False)+'\n'
    for p in [STATE/'EVENTS.jsonl',PARENT/'resources/controller_v13/EVENTS.jsonl']:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('a',buffering=1) as f:f.write(row)
    print(row,end='',flush=True)

def complete(task):
    p=POOL/'results'/(task+'.json')
    return p.exists() and read(p)['status']=='COMPLETE'

def cost(task,until=None):
    s=read(POOL/'claims'/task/'STARTED.json')
    if until is None:
        e=read(POOL/'results'/(task+'.json'));assert e['status'] in ['COMPLETE','FAILED','LOST'];until=e['time']
    seconds=(datetime.datetime.fromisoformat(until)-datetime.datetime.fromisoformat(s['time'])).total_seconds();assert seconds>=0
    return len(s['allocation']['devices'])*seconds/3600

def closure(training=False):
    own=['b22_optsft_common_v1.py','b22_optsft_model_v1.py','b22_optsft_cost_v1.py','b22_optsft_train_v3.py'] if training else ['b22_optsft_common_v1.py','b22_optsft_evaluate_v2.py','b22_optsft_score_v1.py']
    parent=['b22_common_v1.py','b22_original_v3.py','b22_model_v1.py','b22_model_v2.py','b22_schedule_v1.py','b22_schedule_v2.py','b22_v2_cpu_v1.py']
    return [ROOT/'code'/n for n in own]+[PARENT/'code'/n for n in parent]+[PARENT/'manifests/ORIGINAL_MODELS_V1.json',ROOT/'manifests/DATA_V2.json',ROOT/'manifests/NEIGHBORS_V1.json']

def ensure_training():
    short=ROOT/'engineering/DSW_SHORT_UPDATES_AND_RESUME_V3.json';arithmetic=ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json'
    bench=ROOT/'engineering/actual16_compare_v1/COMPLETE.json'
    if not all(p.exists() for p in [short,arithmetic,bench]):return
    for p in [short,arithmetic,bench]:assert read(p)['status'].startswith('PASS_')
    resumed=ROOT/'acceptance/REAL16_SHORT_UPDATES_AND_RESUME_V3.json'
    ident=submit('b22_optsft_actual16_short_updates_and_resume_v3',
        ['{python}','-u','-B',ROOT/'code/b22_optsft_real16_resume_v3.py'],
        deps=['b22_optsft_actual16_batch_organization_benchmark_v1'],cpus=128,priority=-44,exclusive=True,
        files=closure(True)+[ROOT/'code/b22_optsft_real16_resume_v3.py',short,arithmetic,bench])
    if not resumed.exists():return
    assert read(resumed)['status'].startswith('PASS_ACTUAL16_')
    assert read(PARENT/'stage2_s0_feedback_v1/acceptance/STAGE2_DELIVERY_V2.json')['status'].startswith('PASS_')
    chosen=read(bench)['chosen']
    for group in GROUPS:
        graph=ROOT/'resources/FORMAL_GRAPHS'/(group+'.json')
        if graph.exists():continue
        cfg=ROOT/'configs'/group/'FORMAL_V1.json';d=read(cfg);sampling=d['sampling'];mb=chosen[sampling];backend='native' if mb==0 else 'optimized';mb=mb or 1
        execution=ROOT/'configs'/group/'EXECUTION_V1.json'
        if not execution.exists():save(execution,dict(time=stamp(),microbatch=mb,backend=backend,source=ref(bench),
            chosen_by_actual16_throughput_not_quality=True,initialization='published IL; fresh AdamW/scaler/RNG',configuration=ref(cfg)))
        task='b22_optsft_'+sampling.lower()+'_formal_continuous_v1'
        submit(task,['{python}','-u','-B',ROOT/'code/b22_optsft_train_v3.py','pool','--group',group,'--trial','FORMAL_V1',
            '--scope','formal','--microbatch',str(mb),'--backend',backend,'--recovery-interval','64'],
            deps=[ident],cpus=160,mem=640,priority=-42,files=closure(True)+[cfg,execution,short,arithmetic,resumed])
        save(graph,dict(time=stamp(),task=task,execution=ref(execution),initial_target=d['target_updates'],
            full_TUNE_async_not_epoch_barrier=True,cost_budgets_independent=True,not_stop_cap=True))
        event('B22_OPTSFT_FORMAL_CONTINUOUS_SUBMITTED',dict(group=group,task=task,microbatch=mb,backend=backend))

def checkpoint_rows(group):
    return sorted([read(p) for p in (ROOT/'runs'/group/'FORMAL_V1/formal/checkpoints').glob('*.json')],key=lambda p:p['completed_updates'])

def queue_evaluation(group,row,pop,name):
    spec=ROOT/'configs/evaluation'/group/(name+'.json')
    if not spec.exists():save(spec,dict(population=pop,indices=read(ROOT/'manifests/DATA_V2.json')['indices'][pop],
        weights=row['weights'],update=row['completed_updates'] if 'completed_updates' in row else row['update'],
        roles=row.get('roles',[]),no_TEST_control_of_model_selection=True))
    slug=group.rsplit('-',1)[-1].lower();infer='b22_optsft_'+slug+'_'+name+'_predictions_v1';score='b22_optsft_'+slug+'_'+name+'_scores_v1'
    extra=closure()+[spec]
    existed=(ROOT/'resources/submissions'/(infer+'.json')).exists()
    submit(infer,['{python}','-u','-B',ROOT/'code/b22_optsft_evaluate_v2.py','pool','--group',group,'--name',name,
        '--spec',spec,'--processes','4','--cache-scope','TEST_v2' if pop=='TEST' else 'formal'],
        cpus=128,mem=256,priority=-40 if pop=='TEST' else -30 if pop=='TUNE' else -20,files=extra)
    submit(score,['{python}','-u','-B',ROOT/'code/b22_optsft_score_v1.py','--group',group,'--name',name,'--workers','13'],
        deps=[infer],gpus=0,cpus=14,mem=96,priority=-41 if pop=='TEST' else -43 if pop=='TUNE' else -22,files=extra)
    if not existed:event('B22_OPTSFT_FULL_POPULATION_EVALUATION_SUBMITTED',dict(group=group,population=pop,name=name))
    return infer,score

def ready_metadata(group):
    rows=[]
    for ck in checkpoint_rows(group):
        u=ck['completed_updates'];name=f'FORMAL_U{u:08d}_TUNE';p=ROOT/'evaluation'/group/name/'official_v2/COMPLETE.json'
        slug=group.rsplit('-',1)[-1].lower()
        if not p.exists() or not complete('b22_optsft_'+slug+'_'+name+'_predictions_v1') or not complete('b22_optsft_'+slug+'_'+name+'_scores_v1'):break
        rows.append(dict(update=u,weights=ck['weights'],TUNE=ref(p),checkpoint=ck))
    return rows

def cost_qualifications(group,prefix,sufficient=False):
    if not prefix:return
    budgets=dict(S0COST=read(PARENT/'stage2_s0_feedback_v1/BUDGET_REFERENCE_S0_V1.json')['budget_GPU_hours'],G1COST=199.9400766488888)
    if sufficient:budgets['SUFFICIENT']=None
    for role,budget in budgets.items():
        qual=ROOT/'selection'/group/(role+'_QUALIFICATION_V1.json')
        if qual.exists():continue
        first=next((i for i,v in enumerate(prefix) if budget is not None and v['cumulative_construction_GPU_hours']>budget),None)
        if first is None and role!='SUFFICIENT' and not sufficient:continue
        points=prefix[:first+1] if first is not None else list(prefix)
        save(qual,dict(status='FROZEN_OPTSFT_COST_ONLY_ELIGIBILITY',time=stamp(),group=group,role=role,budget_GPU_hours=budget,
            points=points,first_over_update=points[-1]['update'] if first is not None else None,
            sufficient_finished_before_budget_boundary=budget is not None and first is None,
            read_TUNE_scores=False,read_TEST_scores=False,no_percentage_overrun_cap=True,
            candidate_frontier_depends_only_on_cost_updates_and_predeclared_stop=True,
            includes_all_prescribed_TUNE_actual_cost=True,old_budget_and_sufficient_rows_not_overwritten=True))

def ready_curve(group):
    import numpy as np
    rows=[]
    for ck in checkpoint_rows(group):
        u=ck['completed_updates'];name=f'FORMAL_U{u:08d}_TUNE';p=ROOT/'evaluation'/group/name/'official_v2/COMPLETE.json'
        if not p.exists():break
        d=read(p);assert d['status']=='PASS_B22_FULL_OFFICIAL_V2_POLICY_SCORES' and d['weights']==ck['weights'] and d['scenes']==17475
        a=np.load(d['scores']['path']);assert a['scores'].shape==(17475,5) and np.isfinite(a['scores']).all() and abs(float(a['scores'].mean())-d['mean_ePDMS'])<1e-9
        rows.append(dict(update=u,ePDMS=d['mean_ePDMS'],weights=ck['weights'],TUNE=ref(p),checkpoint=ck))
    return rows

def source_task(ck):return Path(ck['weights']['path']).stem.split('_',1)[1]

def costs_prefix(group,curve):
    source=read(ROOT/'configs'/group/'FORMAL_V1.json')['source_group']
    g=next(r for r in read(PARENT/'resources/INITIAL_TASK_GRAPH_V1.json')['routes'] if r['group']==source)
    prep=cost(g['cold_formal']);prefix=[];validation=0.;training=[]
    for p in (ROOT/'resources/submissions').glob('*.json'):
        t=read(p);args=t['argv']
        if '--group' in args and args[args.index('--group')+1]==group and '--scope' in args and args[args.index('--scope')+1]=='formal' and any(str(v).endswith('b22_optsft_train_v3.py') for v in args):
            sp=POOL/'claims'/p.stem/'STARTED.json'
            if sp.exists():training.append((read(sp)['time'],p.stem))
    training.sort()
    for r in curve:
        u=r['update'];infer='b22_optsft_'+group.rsplit('-',1)[-1].lower()+f'_FORMAL_U{u:08d}_TUNE_predictions_v1'
        assert complete(infer);validation+=cost(infer);ck=r['checkpoint'];task=source_task(ck)
        start=next(t for t,n in training if n==task);before=sum(cost(n) for t,n in training if t<start)
        receipt=ROOT/'runs'/group/'FORMAL_V1/formal/attempts'/task/'COMPLETE.json'
        end=read(receipt)['completed_updates'] if receipt.exists() else None
        tail=cost(task) if end==u and complete(task) else cost(task,ck['time'])
        prefix.append(dict(update=u,weights=r['weights'],preparation_GPU_hours=prep,training_prefix_GPU_hours=before+tail,
            all_prescribed_TUNE_prefix_GPU_hours=validation,cumulative_construction_GPU_hours=prep+before+tail+validation,
            cumulative_training_FLOPs=ck['cumulative_training_FLOPs'],TUNE=r['TUNE']))
    assert all(p['cumulative_construction_GPU_hours']<=q['cumulative_construction_GPU_hours']+1e-8 for p,q in zip(prefix,prefix[1:]))
    return prefix

def choose(rows):
    candidates=list(rows)+[dict(update=0,ePDMS=read(ROOT/'manifests/COMMON_IL_BASE_REFERENCE_V1.json')['scores']['TUNE'],weights=None,E0=True,cumulative_construction_GPU_hours=0.)]
    return min(candidates,key=lambda v:(-v['ePDMS'],v.get('cumulative_construction_GPU_hours',float('inf')),v['update']))

def freeze_and_terminal(group,curve,prefix,sufficient):
    if not curve:return
    cfg=read(ROOT/'configs'/group/'FORMAL_V1.json');budgets=dict(S0COST=read(PARENT/'stage2_s0_feedback_v1/BUDGET_REFERENCE_S0_V1.json')['budget_GPU_hours'],G1COST=199.9400766488888)
    if sufficient:budgets['SUFFICIENT']=None
    for role,budget in budgets.items():
        qual=ROOT/'selection'/group/(role+'_QUALIFICATION_V1.json');out=qual.with_name(role+'_SELECTION_V1.json')
        if not qual.exists():continue
        if not out.exists():
            q=read(qual);ix={v['update'] for v in q['points']};costs={v['update']:v['cumulative_construction_GPU_hours'] for v in q['points']}
            rows=[dict(update=v['update'],ePDMS=v['ePDMS'],weights=v['weights'],TUNE=v['TUNE'],cumulative_construction_GPU_hours=costs[v['update']]) for v in curve if v['update'] in ix]
            assert len(rows)==len(ix);selected=choose(rows)
            save(out,dict(status='FROZEN_OPTSFT_FULL_TUNE_REPRESENTATIVE',time=stamp(),group=group,role=role,qualification=ref(qual),selected=selected,
                best_updated=min(rows,key=lambda v:(-v['ePDMS'],v['cumulative_construction_GPU_hours'],v['update'])),TEST_used=False,
                budget_does_not_wait_for_sufficient_if_boundary_reached=True))
            event('B22_OPTSFT_REPRESENTATIVE_FROZEN',ref(out))
        d=read(out);r=d['selected']
        if r.get('weights'):
            for pop in ['TEST','TRAIN']:
                queue_evaluation(group,r,pop,'FINAL_'+r['weights']['sha256'][:12]+'_'+pop)

def review_course(group,curve):
    if not curve:return False
    final=ROOT/'selection'/group/'SUFFICIENCY_V1.json'
    if final.exists():return True
    allck=checkpoint_rows(group);last=allck[-1]
    if curve[-1]['update']!=last['completed_updates'] or not complete(source_task(last)):return False
    cfg=read(ROOT/'configs'/group/'FORMAL_V1.json');step=cfg['updates_per_epoch']
    assert {v['update'] for v in curve}==set(range(step,last['completed_updates']+1,step))
    sys.path.insert(0,str(PARENT/'code'));from b22_curve_rules_v2 import review
    ext=[read(p) for p in sorted((ROOT/'configs/continuations'/group).glob('*.json'))]
    result=review(cfg,curve,ext);snapshot=ROOT/'selection'/group/f"COURSE_REVIEW_U{last['completed_updates']:08d}.json"
    if not snapshot.exists():save(snapshot,dict(time=stamp(),group=group,decision=result,TEST_used=False))
    if result['action']['type']=='STOP_AFTER_ALL_REQUIRED_FULL_TUNE':
        save(final,dict(status='PASS_OPTSFT_ALL_PRESCRIBED_TUNE_AND_SUFFICIENCY',time=stamp(),last_update=last['completed_updates'],review=ref(snapshot),TEST_used=False));return True
    spec=ROOT/'configs/continuations'/group/f"AFTER_U{last['completed_updates']:08d}.json"
    execution=read(ROOT/'configs'/group/'EXECUTION_V1.json');action=result['action'];cursor=last['completed_updates'];blocks=[]
    for factor in action['factors']:
        blocks.append(dict(start_update=cursor,end_update=cursor+3*step,initial_LR_multiple=factor));cursor+=3*step
    if not spec.exists():save(spec,dict(time=stamp(),group=group,trial='FORMAL_V1',configuration=ref(ROOT/'configs'/group/'FORMAL_V1.json'),
        blocks=blocks,preserve_optimizer_RNG_sampling=True,TEST_used=False,prior_weights=last['weights'],decision=ref(snapshot)))
    submit('b22_optsft_'+cfg['sampling'].lower()+f"_extension_U{last['completed_updates']:08d}_v1",
        ['{python}','-u','-B',ROOT/'code/b22_optsft_train_v3.py','pool','--group',group,'--trial','FORMAL_V1','--scope','formal',
         '--resume',last['weights']['path'],'--target',str(cursor),'--microbatch',str(execution['microbatch']),'--backend',execution['backend'],
         '--extension-spec',spec,'--recovery-interval','64'],deps=[source_task(last)],cpus=160,mem=640,priority=-42,
         files=closure(True)+[ROOT/'configs'/group/'FORMAL_V1.json',execution,spec,ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json'])
    return False

def main():
    STATE.mkdir(parents=True,exist_ok=True);lock=(STATE/'LOCK').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seen={}
    while True:
        try:
            ensure_training()
            early_science(event)
            for group in GROUPS:
                for ck in checkpoint_rows(group):queue_evaluation(group,ck,'TUNE',f"FORMAL_U{ck['completed_updates']:08d}_TUNE")
                metadata=ready_metadata(group);prefix=costs_prefix(group,metadata) if metadata else []
                cost_qualifications(group,prefix)
                ready_updates={row['update'] for row in metadata}
                curve=[row for row in ready_curve(group) if row['update'] in ready_updates];sufficient=review_course(group,curve)
                if sufficient:cost_qualifications(group,prefix,True)
                freeze_and_terminal(group,curve,prefix,sufficient)
            for p in (ROOT/'resources/submissions').glob('*.json'):
                result=POOL/'results'/p.name;start=POOL/'claims'/p.stem/'STARTED.json';status=read(result)['status'] if result.exists() else 'RUNNING' if start.exists() else 'WAITING'
                if seen.get(p.stem)!=status:
                    event('B22_OPTSFT_TASK_TRANSITION',dict(task=p.stem,status=status));seen[p.stem]=status
                    if status in ['FAILED','INVALID','LOST']:event('B22_OPTSFT_SCIENCE_NEEDS_REVIEW',dict(task=p.stem,status=status))
            save(STATE/'LIVE.json',dict(status='ACTIVE_OPTSFT_INDEPENDENT_COURSES_AND_BUDGET_ADMIN',time=stamp(),pid=os.getpid(),
                own_tasks=len(seen),running=sum(v=='RUNNING' for v in seen.values()),no_original_training_interruption=True),replace=True)
        except Exception:
            error=traceback.format_exc();p=STATE/'ATTENTION.json'
            if not p.exists() or read(p)['traceback']!=error:
                save(p,dict(time=stamp(),traceback=error),replace=True);event('B22_OPTSFT_ADMIN_NEEDS_REVIEW',dict(traceback=error))
        time.sleep(30)

if __name__=='__main__':main()
