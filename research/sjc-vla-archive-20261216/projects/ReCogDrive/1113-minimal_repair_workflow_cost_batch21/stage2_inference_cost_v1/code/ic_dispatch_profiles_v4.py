"""Use up to the other three available allocations for independent route profiles."""
from ic_common_v2 import *
import subprocess

def main():
    tasks=[]
    for route in ROUTES:
        ident='b21_s2_infer_'+route.lower()+'_profile_full128_v4'
        cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
            '--gpus','16','--cpus','128','--mem-gb','384','--priority','30','--exclusive',
            '--stall-seconds','1200','--cwd',str(W),
            '--after','b21_s2_infer_three_routes_real16_v2',
            '--require-status',str(ROOT/'acceptance/DSW_PROFILE_V4_ACCEPTED.json')+'=PASS_B21_S2_DSW_MATRIX_COVERAGE_SCALAR_ESTIMATES_EXPLICIT_SMALL_BOUND']
        code=[ROOT/'code/ic_common_v2.py',ROOT/'code/ic_profile_v4.py',B21/'code/b21_no_fill_cpu_job_v1.py',
            X/'code/runtime_perf.py',X/'code/affine_kv.py',SUP/'code/actual_candidate_runtime_v1.py',B16/'code/native_reference_runtime.py']
        code += [ROOT/f'code/b21_flop_counter_v{i}.py' for i in range(1,5)]
        for path in code:cmd+=['--code',str(path)]
        cmd+=['--','{python}','-u','-B',str(B21/'code/b21_no_fill_cpu_job_v1.py'),'--',
            '{python}','-u','-B',str(ROOT/'code/ic_profile_v4.py'),'launch','--scope','formal','--route',route]
        receipt=json.loads(subprocess.check_output(cmd,text=True));save(ROOT/'resources/tasks'/(ident+'.json'),receipt);tasks.append(ident)
    save(ROOT/'resources/PROFILE_DAG_V4.json',dict(status='SUBMITTED_THREE_EXCLUSIVE_REAL_RUNTIME_FULL128_PROFILE_TASKS',
        time=stamp(),tasks=tasks,priority=30,each_request_single_GPU=True,
        all_128_directly_profiled_not_single_shape_multiplied=True,
        total_and_stage_runs_separate_from_formal_latency=True,no_fixed_node_binding=True,fill_forbidden=True))
    print('B21_S2_THREE_FULL128_PROFILES_QUEUED',flush=True)

if __name__=='__main__':main()
