"""DSW administrative orchestration only; every GPU computation uses public pool."""
from b22_common_v1 import *
import fcntl,math,subprocess,traceback
POOL=Path('/mnt/workspace/compute-pool/pools/main')
STATE=ROOT/'resources/controller_v13';STATE.mkdir(parents=True,exist_ok=True)
CLI='/mnt/workspace/compute-pool/bin/pool'

def event(kind,data):
    with (STATE/'EVENTS.jsonl').open('a',buffering=1) as out:out.write(json.dumps(dict(time=stamp(),event=kind,data=data))+'\n')
    print(kind,json.dumps(data),flush=True)

def submit(ident,gpus,cpus,mem,priority,deps,args,code):
    target=ROOT/'resources/submissions'/(ident+'.json')
    if target.exists():return ident
    cmd=[CLI,'submit','--id',ident,'--group','b22_v1','--gpus',str(gpus),'--cpus',str(cpus),
         '--mem-gb',str(mem),'--priority',str(priority),'--cwd',str(ROOT),'--stall-seconds','1800',
         '--env','PYTHONDONTWRITEBYTECODE=1']
    for dep in deps:cmd+=['--after',dep]
    for p in code:cmd+=['--code',str(p)]
    receipt=json.loads(subprocess.check_output(cmd+['--']+list(map(str,args)),text=True));save(target,receipt)
    return ident

def early(ident,task,started):
    key=STATE/(ident+'_EARLY.json')
    age=time.time()-datetime.datetime.fromisoformat(started['time']).timestamp()
    if key.exists() or age<300:return
    prior=[p for p in (ROOT/'resources').glob('controller_v*/'+ident+'_EARLY.json') if p.parent!=STATE]
    if prior:
        original=min(prior,key=lambda p:read(p).get('time','9999'))
        save(key,dict(status='REUSED_PREVIOUS_PROGRESS_CHECK_NO_BACKDATED_EARLY_CLAIM',time=stamp(),source=ref(original)))
        return
    args=task['argv']
    if '--group' not in args:return
    group=args[args.index('--group')+1]
    checked=None
    if 'independent_cold_formal' in ident:
        import numpy as np
        folder=ROOT/'cold_start'/group/'formal';rows=[]
        for rank in range(16):
            p=folder/f'rank{rank:03d}';c=read(p/'COMMITTED.json');assert c['rows']>0
            z=np.load(p/'z.npy',mmap_mode='r');mask=np.load(p/'mask.npy',mmap_mode='r');aux=np.load(p/'aux.npy',mmap_mode='r')
            assert z.shape[1:]==(2800,384) and mask.shape[1:]==(2800,) and aux.shape[1:]==(24,)
            assert np.isfinite(z[0]).all() and np.isfinite(aux[0]).all()
            assert (p/'Base_S0.npy').exists()==group.endswith('BAL')
            rows.append(dict(rank=rank,committed=c['rows'],first_index=c['indices_prefix'][0]))
        checked=dict(prefix=rows,NAT_no_Base_mining=group.endswith('NAT'))
    elif 'pilot_train' in ident or 'formal_train' in ident or 'native_real16' in ident or 'native32_real16' in ident:
        trial=args[args.index('--trial')+1];scope=args[args.index('--scope')+1];folder=ROOT/'runs'/group/trial/scope/'attempts'/ident
        p=folder/'rank00_UPDATES.jsonl';lines=p.read_text().splitlines()
        assert lines,('no_scientific_updates_after_five_minutes',ident)
        r=json.loads(lines[-1]);assert math.isfinite(r['gradient']) and all(math.isfinite(d['loss']) for d in r['details'])
        cfg=read(folder/'INITIALIZATION.json');assert cfg['manifest']['trainable_parameters']==33739011
        allowed=set(read(ROOT/'manifests/DATA_V2.json')['indices']['TRAIN'])
        exposure=(folder/'rank00_EXPOSURE.jsonl').read_text().splitlines()[:4]
        assert all(set(json.loads(v)['indices']).issubset(allowed) for v in exposure)
        checked=dict(update=r['update'],gradient=r['gradient'],latest_losses=[v['loss'] for v in r['details']],only_TRAIN=True)
    if checked is not None:
        record=dict(status='PASS_B22_CONTENT_AND_PROTOCOL_PROGRESS',time=stamp(),task=ident,elapsed_seconds=age,
                    checkpoint_is_late_if_over_ten_minutes=age>600,evidence=checked)
        save(key,record);event('B22_SCIENTIFIC_PROGRESS_ACCEPTED',record)

def formal(group):
    selection=ROOT/'selection'/group/'LR_SELECTION_V1.json'
    if not selection.exists():return
    if 'GRPO' in group:
        for proof,status in [('SHARED_CPU_ANCHORS_NATIVE32_REAL16_V1.json','PASS_B22_SHARED_ANCHOR_CONTINUOUS_ACTUAL16_UPDATES'),('ROLLING_RECOVERY_REAL16_V1.json','PASS_B22_ACTUAL16_ROLLING_CHECKPOINT_RESTART_AND_UPDATE')]:
            path=ROOT/'acceptance'/proof
            if not path.exists():return
            assert read(path)['status']==status
    recipe=ROOT/'resources/formal_recipes'/group/'COMPLETE.json'
    if not recipe.exists():
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_formal_recipe_v7.py'),'--group',group],check=True)
    config=ROOT/'configs'/group/'FORMAL_V1.json';slug=group.lower().replace('-','_')
    mapping=read(ROOT/'resources/SUPERSEDED_TASKS_V6.json')['mapping']
    deps=[mapping.get(slug+'_six_LR_panel_scores_and_freeze_v1',slug+'_six_LR_panel_scores_and_freeze_v1')]
    if 'GRPO' in group:deps.append('b22_GRPO_policy_reference_signal_real16_v1')
    code=[ROOT/'code'/n for n in ['b22_common_v1.py','b22_original_v3.py','b22_model_v1.py','b22_model_v2.py',
        'b22_v2_cpu_v1.py','b22_cost_v1.py','b22_schedule_v1.py','b22_schedule_v2.py','b22_train_v6.py']]
    entry='b22_train_v14.py' if 'GRPO' in group else 'b22_train_v11.py'
    if 'GRPO' in group:
        code += [ROOT/'code'/n for n in ['b22_model_v3.py','b22_reward_shared_anchors_v1.py',entry]]
        code += [ROOT/'acceptance/SHARED_CPU_ANCHORS_NATIVE32_REAL16_V1.json']
        deps += ['b22_shared_CPU_anchors_native32_real16_v1','b22_rolling_recovery_restart_real16_v1']
        code += [ROOT/'acceptance/ROLLING_RECOVERY_REAL16_V1.json']
    code += [config,ROOT/'manifests/ORIGINAL_MODELS_V1.json',ROOT/'manifests/DATA_V2.json',ROOT/'manifests/NEIGHBORS_V1.json',
             ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json']
    ident=slug+'_formal_train_v1'
    if not (ROOT/'resources/submissions'/(ident+'.json')).exists():
        submit(ident,16,160,640,-70,deps,['{python}','-u','-B',ROOT/'code'/entry,'pool',
                '--group',group,'--trial','FORMAL_V1','--scope','formal']+(['--recovery-interval','64'] if 'GRPO' in group else []),code)
        event('B22_FORMAL_ORIGINAL_IL_COURSE_SUBMITTED',dict(group=group,task=ident,recipe=ref(recipe)))
    # A checkpoint's dependency is its atomic publication, not the still-running
    # complete training job. Immutable weight SHA and spec are frozen per task.
    for source in sorted((ROOT/'runs'/group/'FORMAL_V1/formal/checkpoints').glob('*.json')):
        rec=read(source);update=rec['completed_updates'];name=f'FORMAL_U{update:08d}_TUNE'
        spec=ROOT/'configs/evaluation'/group/(name+'.json')
        if not spec.exists():save(spec,dict(population='TUNE',indices=read(ROOT/'manifests/DATA_V2.json')['indices']['TUNE'],
                weights=rec['weights'],update=update,formal_configuration=ref(config),checkpoint=ref(source)))
        infer=slug+f'_formal_TUNE_U{update:08d}_predictions_v1';score=slug+f'_formal_TUNE_U{update:08d}_scores_v1'
        score=mapping.get(score,score)
        if not (ROOT/'resources/submissions'/(score+'.json')).exists():
            choices=[score[:-2]+'v3',score[:-2]+'v2'];score=next((v for v in choices if (ROOT/'resources/submissions'/(v+'.json')).exists()),choices[0])
        files=[ROOT/'code'/n for n in ['b22_common_v1.py','b22_original_v3.py','b22_model_v1.py','b22_v2_cpu_v1.py','b22_evaluate_v1.py','b22_score_v3.py']]
        files += [spec,ROOT/'manifests/DATA_V2.json',ROOT/'manifests/NEIGHBORS_V1.json']
        submit(infer,16,128,256,18,[],['{python}','-u','-B',ROOT/'code/b22_evaluate_v1.py','pool','--group',group,
            '--name',name,'--spec',spec,'--processes',str(read(ROOT/'acceptance/EVAL_CONCURRENCY_DSW_V1.json')['selected_processes'])],files)
        submit(score,0,14,96,17,[infer],['{python}','-u','-B',ROOT/'code/b22_score_v3.py','--group',group,'--name',name,'--workers','13'],files)

def main():
    lock=(STATE/'LOCK').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save(STATE/'IDENTITY.json',dict(pid=os.getpid(),time=stamp(),entry=ref(__file__),no_GPU_work_in_service=True),replace=True)
    last={}
    while True:
        changes=[];failed_groups=set()
        for p in sorted((ROOT/'resources/submissions').glob('*.json')):
            ident=p.stem
            if ident in read(ROOT/'resources/SUPERSEDED_TASKS_V6.json')['mapping']:continue
            result=POOL/'results'/(ident+'.json');invalid=POOL/'invalid'/(ident+'.json');started=POOL/'claims'/ident/'STARTED.json'
            status=read(result)['status'] if result.exists() else 'INVALID' if invalid.exists() else 'RUNNING' if started.exists() else 'WAITING'
            if last.get(ident)!=status:changes.append(dict(task=ident,status=status))
            last[ident]=status
            if status in ['FAILED','INVALID','LOST']:
                args=read(POOL/'tasks'/(ident+'.json'))['argv']
                if '--group' in args:failed_groups.add(args[args.index('--group')+1])
                notice=STATE/(ident+'_ATTENTION.json')
                if not notice.exists():
                    save(notice,dict(status='B22_TASK_NEEDS_REVIEW',time=stamp(),task=ident,outcome=status))
                    event('B22_TASK_NEEDS_REVIEW',dict(task=ident,status=status))
                continue
            if status=='RUNNING':
                try:early(ident,read(POOL/'tasks'/(ident+'.json')),read(started))
                except Exception:
                    error=traceback.format_exc();notice=STATE/(ident+'_CONTENT_ATTENTION.json')
                    if not notice.exists():
                        save(notice,dict(status='B22_CONTENT_CHECK_NEEDS_REVIEW',time=stamp(),task=ident,traceback=error))
                        event('B22_CONTENT_CHECK_NEEDS_REVIEW',dict(task=ident,traceback=error))
        if changes:event('B22_TASK_TRANSITIONS',changes)
        gate='b22_shared_CPU_anchors_native32_real16_v1'
        if (POOL/'results'/(gate+'.json')).exists() and read(POOL/'results'/(gate+'.json'))['status']=='COMPLETE':
            if not (ROOT/'acceptance/SHARED_CPU_ANCHORS_NATIVE32_REAL16_V1.json').exists():
                subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_anchor_native32_accept_v1.py')],check=True)
                event('B22_FAST_CPU_REWARD_BACKEND_QUALIFIED',ref(ROOT/'acceptance/SHARED_CPU_ANCHORS_NATIVE32_REAL16_V1.json'))
        for group in GROUPS:
            hold=ROOT/'resources/RL_LONG_COURSE_HOLD_USER_V1.json'
            if hold.exists() and group in read(hold)['groups']:continue
            if group in failed_groups:continue
            try:
                formal(group)
                from b22_course_review_v7 import main as review_course
                from b22_terminal_v2 import main as terminal
                review_course(group,submit,event)
                terminal(group,submit,event)
            except Exception:
                error=traceback.format_exc();notice=STATE/(group+'_ADMIN_ATTENTION.json')
                if not notice.exists() or read(notice)['traceback']!=error:
                    save(notice,dict(status='B22_ROUTE_ADMIN_NEEDS_REVIEW',time=stamp(),group=group,traceback=error),replace=True)
                    event('B22_ROUTE_ADMIN_NEEDS_REVIEW',dict(group=group,traceback=error))
        save(STATE/'LIVE.json',dict(status='B22_ADMIN_CONTROLLER_ACTIVE',time=stamp(),pid=os.getpid(),tasks=len(last),
            running=sum(v=='RUNNING' for v in last.values()),completed=sum(v=='COMPLETE' for v in last.values()),
            no_global_scheduler_or_inflight_changes=True),replace=True)
        time.sleep(30)

if __name__=='__main__':
    try:main()
    except Exception:
        save(STATE/'ATTENTION.json',dict(status='B22_CONTROLLER_NEEDS_REVIEW',time=stamp(),traceback=traceback.format_exc()),replace=True)
        raise
