"""Own-library TRAIN labels, separate group DAGs, no direct device allocation."""
from b21_common_v1 import *
import subprocess


def submit(ident,script,args,gpus,cpus,memory,after=(),requires=(),code=()):
    task=POOL/'tasks'/(ident+'.json');receipt=ROOT/'resources/submissions'/(ident+'.json')
    if task.exists():
        assert read(task)['group']==GROUP
        return ident
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
        '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(memory),'--priority','30' if gpus else '25',
        '--cwd',str(ROOT),'--env','PYTHONDONTWRITEBYTECODE=1','--stall-seconds','1200']
    for dependency in after:cmd+=['--after',dependency]
    for path,status in requires:cmd+=['--require-status',str(path)+'='+status]
    for path in code:cmd+=['--code',str(ROOT/'code'/path)]
    argv=['{python}','-u','-B',str(ROOT/'code'/script)]+list(map(str,args))
    if not gpus:
        cmd+=['--code',str(ROOT/'code/b21_no_fill_cpu_job_v1.py')]
        argv=['{python}','-u','-B',str(ROOT/'code/b21_no_fill_cpu_job_v1.py'),'--']+argv
    subprocess.run(cmd+['--']+argv,check=True,capture_output=True,text=True,timeout=90)
    save(receipt,dict(id=ident,time=stamp(),task=ref(task)))
    return ident


def main():
    assert read(ROOT/'engineering/FEEDBACK_OWN_PREFIX_DSW_V1.json')['status']=='PASS_B21_OWN_RAW_PREFIX_AND_NATIVE_FEEDBACK_EQUIVALENCE'
    aliases=read(ROOT/'resources/no_fill_dispatch_v4/COMPLETE.json')['aliases'];rows=[]
    for group,key,fit_key in [('G1_FULL_REFERENCE','g1','b21_g1_full_reference_fit_v1'),('G2_INITIAL_ONLY','g2','b21_g2_initial_only_fit_v1')]:
        library=ROOT/group/'library/v1/COMPLETE.json';tasks=[]
        for shard in range(16):
            ident=f'b21_{key}_own_feedback_s{shard:02d}_v2'
            tasks.append(submit(ident,'b21_feedback_pool_v2.py',['--library',library,
                '--physical',ROOT/'resources/PHYSICAL_INPUTS_V1.json','--scope','formal',
                '--shard',shard,'--shards','16'],16,160,512,
                after=[aliases[fit_key],'b21_independent_Base_official_score_cost_v2','b21_feedback_actual16_v1'],
                requires=[(ROOT/'engineering/FEEDBACK_REAL16_V1.json','PASS_B21_ACTUAL16_OWN_CANDIDATES_OFFICIAL_FEEDBACK_AND_PARALLEL_PARITY'),
                    (library,'FROZEN_B21_FIXED_DIRECTION_K32_LIBRARY')],
                code=['b21_feedback_worker_v2.py','b21_native_setup_v1.py','b21_common_v1.py']))
        merge=submit(f'b21_{key}_own_feedback_merge_v2','b21_feedback_merge_v2.py',['--library',library],0,24,48,
            after=tasks,code=['b21_common_v1.py'])
        cfg=core_config(group) if False else dict(read(REPRO/'METHOD_SPEC.json')['config'])
        cfg.pop('engineering_recovery',None)
        cfg.update(name='B21_'+group,workflow_root=str(ROOT/group/'workflow_v1'),
            feedback=str(ROOT/group/'feedback/merged_v1/COMPLETE.json'),behavior_teacher=str(ROOT/group/'feedback/merged_v1/COMPLETE.json'),
            delta_path=str(ROOT/group/'feedback/merged_v1/delta.npy'),driver_conditions=str(ROOT/'shared_prefix/raw_v2/COMPLETE.json'))
        path=ROOT/'configs'/(group+'.json');save(path,cfg)
        rows.append(dict(group=group,library=str(library),feedback_tasks=tasks,merge=merge,config=ref(path)))
    save(ROOT/'resources/OWN_TRAIN_FEEDBACK_DAG_V1.json',dict(status='SUBMITTED_B21_SEPARATE_OWN_TRAIN_FEEDBACK_DAGS',
        time=stamp(),groups=rows,no_TEST_or_full_TUNE_candidate_table=True,only_TRAIN_labels=True,final_teacher_saved_in_same_generation=True))
    print('B21_OWN_TRAIN_FEEDBACK_SUBMITTED',len(rows),32,flush=True)


if __name__=='__main__':main()
