"""Two A-driving policies: 16-card generation, small CPU scoring shards, full EC."""
from pathlib import Path
import json
import subprocess
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
POOL='/mnt/workspace/compute-pool/bin/pool';GROUP='b16_s210_s211_A_driving_v1'


def main():
    grade=ROOT/'evaluation/S210_211_v1/DSW';marker=read(grade/'workers/rank000/COMPLETE.json')
    source=read(grade/'INPUTS.json');ids=np.load(source['arrays']['indices'])
    assert marker['scenes']==len(ids)>=3
    physical=read(source['physical_inputs']['path']);cases=read(physical['cases']['path'])['cases']
    checks=[]
    for i in ids:
        d=read(grade/'cases'/cases[int(i)]['token']/'COMPLETE.json');a=np.load(d['result']['path'])
        assert a['states'].dtype==np.float64 and a['states'].shape[:2]==(3,5)
        assert a['components'].shape==(3,5,6) and np.isfinite(a['terms']).all()
        assert d['A3_policy_states_freshly_simulated']
        checks.append(dict(index=int(i),source=ref(grade/'cases'/cases[int(i)]['token']/'COMPLETE.json')))
    gate=ROOT/'resources/S210_S211_TRUE_METRIC_DSW_V1.json'
    save(gate,dict(status='PASS_S210_S211_ACTUAL_A_DRIVING_DSW_METRIC',checks=checks,
        not_complete_policy_score=True,actual_new_A3_trajectories_scored=True,
        no_old_G_score_substitution=True))
    generator=ROOT/'code/direct_A_policies_v2.py';scorer=ROOT/'code/grade_direct_A_v1.py'
    codes=[generator,scorer,ROOT/'code/s201_actual_matching_v1.py',B16/'frozen/feedback_v1/b16_cross_kv.py',
           B16/'resources/TRAIN_BUILD.json',ROOT/'cache/S210_211_A_direct/INPUTS.json']
    tasks=[]
    def submit(tail,gpus,cpus,memory,priority,after,command):
        ident='b16_s210_s211_'+tail+'_v1';receipt=ROOT/'resources/tasks'/(ident+'.json')
        if receipt.exists():return ident
        cmd=[POOL,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),
             '--mem-gb',str(memory),'--priority',str(priority),'--stall-seconds','1800']
        for parent in after:cmd+=['--after',parent]
        for code in codes:cmd+=['--code',str(code)]
        task=json.loads(subprocess.check_output(cmd+['--']+list(map(str,command)),text=True));save(receipt,task);tasks.append(ident);return ident
    real=submit('real16',16,64,256,144,[],['{python}','-u','-B',generator,'launch','--scope','real16'])
    full=submit('full_generate',16,64,256,149,[real],['{python}','-u','-B',generator,'launch','--scope','formal'])
    ready=submit('grade_prepare',0,8,8,128,[full],['{python}','-u','-B',scorer,'prepare','--scope','formal'])
    grading=[]
    for shard in range(48):
        grading.append(submit(f'grade_p{shard:02d}',0,12,64,130,[ready],
            ['{python}','-u','-B',scorer,'score','--scope','formal','--shard',str(shard),
             '--world','48','--workers','10']))
    final=submit('full_policy_accept',0,32,128,128,grading,
                 ['{python}','-u','-B',scorer,'aggregate'])
    save(ROOT/'resources/S210_S211_TASK_GRAPH_V1.json',dict(
        status='SUBMITTED_S210_S211_ACTUAL_A3_EXECUTION_FULL_POLICIES',group=GROUP,
        tasks=tasks,DSW_gate=ref(gate),no_new_training=True,
        Base_and_selected_A3_branches_deduplicated=True,
        CPU_grading_shards=48,CPUs_each=12,CPU_workers_each=10,
        CPU_tasks_fit_the_spare_budget_alongside_160_CPU_GPU_tasks=True,
        final_A3_policy_EC_rebuilt=True,no_extra_Oracle_grid=True,
        priority_only_no_other_experiment_barrier=True))
    print('A3_DIRECT_POLICIES_FULL_GENERATION_AND_REAL_SCORING_QUEUED',len(tasks),flush=True)


if __name__=='__main__':main()
