"""Queue scientific arithmetic/metric reviews while raw timing continues."""
from ic_common_v2 import *
import subprocess

def main():
    graph=read(ROOT/'resources/PROFILE_DAG_V4.json');tasks=[]
    for mode,after in [('profiles',graph['tasks']),('timing',['b21_s2_infer_three_routes_fixed_formal_v2'])]:
        ident='b21_s2_infer_'+mode+'_scientific_review_v1'
        cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
            '--gpus','0','--cpus','16','--mem-gb','96','--priority','29','--exclusive',
            '--stall-seconds','1800','--cwd',str(W)]
        for dep in after:cmd+=['--after',dep]
        for code in [ROOT/'code/ic_common_v2.py',ROOT/'code/ic_accept_v1.py',ROOT/'code/ic_profile_review_v1.py',
                     SUP/'code/stage2_raw_cost_v3.py',B21/'code/b21_no_fill_cpu_job_v1.py']:
            cmd+=['--code',str(code)]
        cmd+=['--','{python}','-u','-B',str(B21/'code/b21_no_fill_cpu_job_v1.py'),'--',
            '{python}','-u','-B',str(ROOT/'code/ic_accept_v1.py'),mode]
        receipt=json.loads(subprocess.check_output(cmd,text=True));save(ROOT/'resources/tasks'/(ident+'.json'),receipt);tasks.append(ident)
    save(ROOT/'resources/SCIENTIFIC_AUDIT_DAG_V1.json',dict(status='SUBMITTED_B21_S2_TRUE_V2_AND_COVERAGE_AUDITS',
        time=stamp(),tasks=tasks,official_CPU_scoring_separate_from_measurement=True,
        no_full_TEST_inference_or_training=True,first_stage_unchanged=True))
    print('B21_S2_INDEPENDENT_AUDITS_QUEUED',flush=True)

if __name__=='__main__':main()
