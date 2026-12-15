"""Asynchronous full-TUNE review, cost-only budget qualification, explicit continuation."""
from b22_common_v1 import *
import subprocess
from b22_curve_rules_v2 import review as curve_review
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def choose(points,include_E0=True):
    common=read(ROOT/'manifests/COMMON_IL_BASE_REFERENCE_V1.json')
    candidates=list(points)
    if include_E0:candidates.append(dict(update=0,ePDMS=common['scores']['TUNE'],weights=None,E0=True,cumulative_construction_GPU_hours=0.))
    assert candidates
    return min(candidates,key=lambda p:(-p['ePDMS'],p.get('cumulative_construction_GPU_hours',float('inf')),p['update']))

def completed_curve(group):
    cfgpath=ROOT/'configs'/group/'FORMAL_V1.json'
    if not cfgpath.exists():return None
    cfg=read(cfgpath);run=ROOT/'runs'/group/'FORMAL_V1/formal';latest=run/'LATEST.json'
    if not latest.exists():return None
    checkpoints=sorted([read(p) for p in (run/'checkpoints').glob('*.json')],key=lambda p:p['completed_updates'])
    assert checkpoints and checkpoints[-1]['completed_updates']==read(latest)['completed_updates']
    last=checkpoints[-1];source_task=Path(last['weights']['path']).stem[10:]
    outcome=POOL/'results'/(source_task+'.json')
    if not outcome.exists() or read(outcome)['status']!='COMPLETE':return None
    mapping=read(ROOT/'resources/SUPERSEDED_TASKS_V5.json')['mapping']
    for p in (ROOT/'resources/submissions').glob('*.json'):
        if p.stem in mapping:continue
        task=read(POOL/'tasks'/p.name);args=task['argv']
        if all(k in args for k in ['--group','--trial','--scope']):
            if [args[args.index(k)+1] for k in ['--group','--trial','--scope']]==[group,'FORMAL_V1','formal']:
                if not (POOL/'results'/p.name).exists():return None
    rows=[]
    for checkpoint in checkpoints:
        update=checkpoint['completed_updates'];path=ROOT/'evaluation'/group/f'FORMAL_U{update:08d}_TUNE/official_v2/COMPLETE.json'
        if not path.exists():return None
        d=read(path)
        assert d['status']=='PASS_B22_FULL_OFFICIAL_V2_POLICY_SCORES' and d['scenes']==17475 and d['population']=='TUNE'
        assert d['weights']==checkpoint['weights'] and d['all_policy_neighbors_from_same_checkpoint_and_noise']
        assert checkpoint['world']==16
        rows.append(dict(update=update,ePDMS=d['mean_ePDMS'],weights=checkpoint['weights'],TUNE=ref(path)))
    expected=set(cfg['checkpoints'])|set(range(cfg['updates_per_epoch'],last['completed_updates']+1,cfg['updates_per_epoch']))
    expected={u for u in expected if u<=last['completed_updates']}
    assert expected=={r['update'] for r in rows}
    return cfg,rows,last,source_task

def main(group,submit,event):
    final=ROOT/'selection'/group/'FINAL_SELECTION_V1.json'
    if final.exists():return
    result=completed_curve(group)
    if result is None:return
    cfg,rows,last,task=result;end=last['completed_updates'];snapshot=ROOT/'analysis/full_TUNE_curves'/group/f'THROUGH_U{end:08d}.json'
    if not snapshot.exists():save(snapshot,dict(status='PASS_B22_ALL_PRESCRIBED_FULL_TUNE_THROUGH_UPDATE',time=stamp(),group=group,rows=rows,
        source_final_training_task=task,TEST_used=False,all_TUNE_policy_neighbors_consistent=True))
    extensions=[read(p) for p in sorted((ROOT/'configs/continuations'/group).glob('*.json'))]
    decision=curve_review(cfg,rows,extensions)
    eligibility=ROOT/'selection'/group/f'BUDGET_ELIGIBILITY_THROUGH_U{end:08d}.json'
    if not eligibility.exists():
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_budget_eligibility_v5.py'),'--group',group,'--output',str(eligibility)],check=True)
    qualified=read(eligibility);by_update={r['update']:r for r in rows};budget_points=[]
    for q in qualified['points']:
        if q['eligible']:budget_points.append(dict(by_update[q['update']],cumulative_construction_GPU_hours=q['cumulative_construction_GPU_hours']))
    budget=ROOT/'selection'/group/'BUDGET_REPRESENTATIVE_V1.json'
    freeze_budget=qualified['first_over_update'] is not None or decision['action']['type']=='STOP_AFTER_ALL_REQUIRED_FULL_TUNE'
    if not budget.exists() and freeze_budget:save(budget,dict(status='FROZEN_B22_BUDGET_TUNE_REPRESENTATIVE',time=stamp(),group=group,
        selected=choose(budget_points),best_updated=choose(budget_points,False),qualification=ref(eligibility),TEST_used=False,
        search_cost_excluded_but_separately_reported=True))
    record=ROOT/'selection'/group/f'COURSE_REVIEW_U{end:08d}.json'
    if not record.exists():save(record,dict(status='B22_TUNE_ONLY_COURSE_DECISION',time=stamp(),group=group,
        curve=ref(snapshot),decision=decision,TEST_used=False))
    action=decision['action'];slug=group.lower().replace('-','_')
    if action['type']=='STOP_AFTER_ALL_REQUIRED_FULL_TUNE':
        frozen=read(budget)
        save(final,dict(status='FROZEN_B22_BUDGET_AND_SUFFICIENT_REPRESENTATIVES',time=stamp(),group=group,
            budget_selected=frozen['selected'],budget_best_updated=frozen['best_updated'],
            sufficient_selected=choose(rows),sufficient_best_updated=choose(rows,False),
            budget_qualification=frozen['qualification'],full_TUNE_curve=ref(snapshot),sufficiency=ref(record),
            configuration=ref(ROOT/'configs'/group/'FORMAL_V1.json'),all_prescribed_full_TUNE_accepted=True,TEST_used_for_selection=False,
            same_physical_training_prefix_not_double_counted=True,public_E0_fallback_explicit=True))
        event('B22_BUDGET_AND_SUFFICIENT_MODELS_FROZEN_BEFORE_TEST',ref(final));return
    proof=ROOT/'acceptance/LOW_LR_EXTENSION_RESUME_DSW_V2.json'
    if not proof.exists():return
    assert read(proof)['status']=='PASS_B22_LR_CONTINUATION_STATE_WITH_MEASURED_ACCELERATOR_ROUNDOFF'
    count=action['epochs'];blocks=[];cursor=end;per=3*cfg['updates_per_epoch']
    for factor in action['factors']:
        blocks.append(dict(start_update=cursor,end_update=cursor+per,initial_LR_multiple=factor));cursor+=per
    assert cursor==end+count*cfg['updates_per_epoch']
    spec=ROOT/'configs/continuations'/group/f'AFTER_U{end:08d}.json'
    if not spec.exists():save(spec,dict(status='FROZEN_B22_FULL_TUNE_BASED_CONTINUATION_BEFORE_TEST',time=stamp(),group=group,
        trial='FORMAL_V1',configuration=ref(ROOT/'configs'/group/'FORMAL_V1.json'),blocks=blocks,
        preserve_optimizer_RNG_sampling=True,TEST_used=False,decision=ref(record),prior_weights=last['weights'],engineering=ref(proof)))
    recovery=ROOT/'acceptance/ROLLING_RECOVERY_REAL16_V1.json'
    if 'GRPO' in group and not recovery.exists():return
    entry='b22_train_v15.py' if 'GRPO' in group else 'b22_train_v9.py'
    ident=slug+f'_formal_train_extension_U{end:08d}_v1'
    files=[ROOT/'code'/n for n in ['b22_common_v1.py','b22_original_v3.py','b22_model_v1.py','b22_model_v2.py','b22_model_v3.py',
        'b22_reward_shared_anchors_v1.py','b22_v2_cpu_v1.py','b22_cost_v1.py','b22_schedule_v1.py','b22_schedule_v2.py',entry]]
    files += [spec,proof,ROOT/'configs'/group/'FORMAL_V1.json',ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json']
    if 'GRPO' in group:files.append(recovery)
    existed=(ROOT/'resources/submissions'/(ident+'.json')).exists()
    submit(ident,16,160,640,-70,[task],['{python}','-u','-B',ROOT/'code'/entry,'pool','--group',group,'--trial','FORMAL_V1',
        '--scope','formal','--target',str(cursor),'--resume',last['weights']['path'],'--extension-spec',spec]+(['--recovery-interval','64'] if 'GRPO' in group else []),files)
    if not existed:event('B22_SAME_STATE_TUNE_BASED_CONTINUATION_SUBMITTED',dict(group=group,task=ident,decision=action))

if __name__=='__main__':raise RuntimeError('Administrative helper called by the persistent controller; no standalone GPU execution')
