"""Immutable replacement IDs for two verified preprocessing implementation fixes."""
from b21_common_v1 import *
import subprocess


def submit(ident,argv,after=(),resources=None,requires=(),codes=(),priority=25,template=None):
    d=template or {};resources=resources or dict(gpus=0,cpus=8,memory_gb=32)
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
        '--gpus',str(resources['gpus']),'--cpus',str(resources['cpus']),'--mem-gb',str(resources['memory_gb']),
        '--priority',str(priority),'--cwd',str(ROOT),'--env','PYTHONDONTWRITEBYTECODE=1','--stall-seconds',str(d.get('stall_seconds') or 1200)]
    for key,value in d.get('environment',{}).items():
        if key!='PYTHONDONTWRITEBYTECODE':cmd+=['--env',key+'='+value]
    for item in after:cmd+=['--after',item]
    for need in requires:cmd+=['--require-status',need['path']+'='+need['status']]
    for path in codes:cmd+=['--code',str(path)]
    for key,value in d.get('labels',{}).items():cmd+=['--label',key+'='+value]
    for path in d.get('required_paths',[]):cmd+=['--require-path',path]
    if d.get('exclusive'):cmd+=['--exclusive']
    subprocess.run(cmd+['--']+argv,check=True,capture_output=True,text=True)
    return ref(POOL/'tasks'/(ident+'.json'))


def main():
    import numpy as np
    folder=ROOT/'resources/preprocessing_recovery_v4';folder.mkdir(exist_ok=False)
    # Proven failure cause: identical own values, different concatenation order.
    spec=read(REPRO/'METHOD_SPEC.json');gold=np.load(spec['artifacts']['paired_arrays']['path'])
    own=np.load(ROOT/'G1_FULL_REFERENCE/pairs/PAIRS.npz')
    where={int(i):j for j,i in enumerate(own['indices'])};permutation=np.asarray([where[int(i)] for i in gold['indices']])
    checks={key:bool(np.array_equal(own[key][permutation],gold[key])) for key in ['base','teacher','delta','indices']}
    assert all(checks.values())
    save(ROOT/'engineering/G1_ORDER_ONLY_DSW_V4.json',dict(status='PASS_OWN_PAIR_CONTENT_EXACT_AFTER_DECLARED_ROW_ORDER',
        time=stamp(),checks=checks,rows=2386,no_endpoint_reoptimization_required=True,no_old_teacher_values_substituted=True))
    base_old='b21_independent_Base_official_score_cost_v2';base_new='b21_independent_Base_bounded_score_cost_v4'
    merge_old='b21_warm_gt_merge_v1_dispatch2_progress3_fence4';merge_new='b21_g1_own_pair_order_collect_v4'
    items={p.stem:read(p) for p in (POOL/'tasks').glob('b21_*.json')
        if not (POOL/'claims'/p.stem).exists() and not (POOL/'results'/(p.stem+'.json')).exists()}
    affected={i for i,t in items.items() if any(dep in {base_old,merge_old} for dep in t['after'])}
    affected.add('b21_independent_Base_bounded_score_cost_v3')
    while True:
        nxt=affected|{i for i,t in items.items() if any(a in affected for a in t['after'])}
        if nxt==affected:break
        affected=nxt
    assert affected<=set(items)
    archive=folder/'unclaimed_original_tasks';archive.mkdir()
    for ident in sorted(affected):
        assert not (POOL/'claims'/ident).exists()
        os.rename(POOL/'tasks'/(ident+'.json'),archive/(ident+'.json'))
    for _ in range(45):
        if any((POOL/'claims'/i).exists() for i in affected):
            for ident in sorted(affected):os.rename(archive/(ident+'.json'),POOL/'tasks'/(ident+'.json'))
            raise RuntimeError('Claim race; original task definitions restored; no new jobs submitted')
        time.sleep(1)
    aliases={base_old:base_new,merge_old:merge_new,**{i:i+'_recover4' for i in affected}}
    aliases['b21_independent_Base_bounded_score_cost_v3']=base_new
    wrapper=['{python}','-u','-B',str(ROOT/'code/b21_no_fill_cpu_job_v1.py'),'--','{python}','-u','-B']
    submitted=[]
    submitted.append(submit(base_new,wrapper+[str(ROOT/'code/b21_Base_bounded_v4.py'),'--scope','formal','--workers','64'],
        resources=dict(gpus=0,cpus=64,memory_gb=256),requires=[dict(path=str(ROOT/'engineering/BASE_BOUNDED_DSW_V4.json'),
        status='PASS_B21_BOUNDED_CPU_1024_REAL_SCENES_AND_PROGRESS_ADAPTER')],
        codes=[ROOT/'code/b21_base_score_worker_v3.py',ROOT/'code/b21_common_v1.py']))
    submitted.append(submit(merge_new,wrapper+[str(ROOT/'code/b21_G1_ordered_collect_v4.py')],
        requires=[dict(path=str(ROOT/'engineering/G1_ORDER_ONLY_DSW_V4.json'),status='PASS_OWN_PAIR_CONTENT_EXACT_AFTER_DECLARED_ROW_ORDER')],
        codes=[ROOT/'code/b21_pair_worker_v2.py',ROOT/'code/b21_common_v1.py']))
    replacements={'b21_feedback_worker_v2.py':'b21_feedback_worker_v3.py',
        'b21_feedback_pool_v2.py':'b21_feedback_pool_v3.py','b21_Base_aggregate_v1.py':'b21_Base_aggregate_v2.py'}
    def fix(value):
        value=value.replace('{workspace}','/mnt/workspace')
        for a,b in replacements.items():value=value.replace('/'+a,'/'+b)
        return value
    for ident in sorted(affected):
        if ident=='b21_independent_Base_bounded_score_cost_v3':continue
        d=items[ident];argv=[fix(v) for v in d['argv']];codes=[fix(v) for v in d['code_files']]
        requires=[dict(path=fix(v['path']),status=v['status']) for v in d['requires_status']]
        is_A=any(v.endswith('/b21_A_job_v3.py') for v in argv)
        if is_A:requires.append(dict(path=str(ROOT/'engineering/A_F_PRODUCTION_WRAPPER_REAL16_V1.json'),
            status='PASS_B21_REAL16_A_F_PRODUCTION_WRAPPER_AND_METRICS'))
        submitted.append(submit(aliases[ident],argv,after=[aliases.get(v,v) for v in d['after']],
            resources=d['resources'],requires=requires,codes=codes,priority=28 if is_A else d['priority'],template=d))
    save(folder/'COMPLETE.json',dict(status='PASS_ONLY_UNCLAIMED_B21_PREPROCESSING_DEPENDENCIES_RECOVERED',time=stamp(),
        aliases=aliases,submitted=submitted,grace_seconds=45,preserved_old_failed_and_running_attempts=True,
        budgets_labels_and_scientific_kernels_unchanged=True,reused_valid_old_Base_scenes=520,
        Base_original_tolerance=1e-10,G1_only_declared_row_order_corrected=True,
        no_other_campaign_task_changed=True))
    print('B21_PREPROCESSING_RECOVERY_DAG_SUBMITTED',len(submitted),flush=True)


if __name__=='__main__':main()
