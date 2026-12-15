"""Queue exclusive fixed-variant timing; no node binding or global control."""
from ic_common_v2 import *
import subprocess

def submit(ident,gpus,cpus,mem,after,args,needs=()):
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
        '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority','30',
        '--exclusive','--stall-seconds','1800','--cwd',str(W)]
    for dep in after:cmd+=['--after',dep]
    for path,status in needs:cmd+=['--require-status',str(path)+'='+status]
    code=[ROOT/'code/ic_common_v2.py',ROOT/'code/ic_benchmark_v2.py',X/'code/runtime_perf.py',X/'code/affine_kv.py',
        SUP/'code/actual_candidate_runtime_v1.py',B16/'code/native_reference_runtime.py',
        B21/'code/b21_no_fill_cpu_job_v1.py']
    for p in code:cmd+=['--code',str(p)]
    cmd+=['--','{python}','-u','-B',str(B21/'code/b21_no_fill_cpu_job_v1.py'),'--','{python}','-u','-B',*map(str,args)]
    result=json.loads(subprocess.check_output(cmd,text=True));save(ROOT/'resources/tasks'/(ident+'.json'),result)
    return ident

def main():
    gate=submit('b21_s2_infer_three_routes_real16_v2',16,128,384,[],
        [ROOT/'code/ic_benchmark_v2.py','launch','--scope','REAL16'],
        [(ROOT/'acceptance/THREE_DSW_RAW_GATES_V1.json','PASS_B21_S2_ALL_THREE_DSW_RAW_GATES')])
    formal=submit('b21_s2_infer_three_routes_fixed_formal_v2',16,128,384,[gate],
        [ROOT/'code/ic_benchmark_v2.py','launch','--scope','formal'])
    save(ROOT/'resources/TIMING_DAG_V2.json',dict(status='SUBMITTED_B21_S2_EXCLUSIVE_THREE_ROUTE_FIXED_TIMING',
        time=stamp(),tasks=[gate,formal],priority=30,scientific_gate_required_before_formal=True,
        one_allocation_same_card_three_routes=True,fill_forbidden=True,
        no_running_training_interrupted=True,no_node_binding=True))
    print('B21_S2_FIXED_TIMING_DAG_SUBMITTED',flush=True)

if __name__=='__main__':main()
