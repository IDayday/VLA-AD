"""Four independent highest-priority route chains; never pins a node or preempts."""
from b22_common_v1 import *
import subprocess
CLI='/mnt/workspace/compute-pool/bin/pool'

def submit(ident,gpus,cpus,mem,priority,deps,args,requires=()):
    target=ROOT/'resources/submissions'/(ident+'.json')
    if target.exists():return ident
    cmd=[CLI,'submit','--id',ident,'--group','b22_v1','--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),'--cwd',str(ROOT),'--stall-seconds','1800','--env','PYTHONDONTWRITEBYTECODE=1']
    for dep in deps:cmd+=['--after',dep]
    for path,status in requires:cmd+=['--require-status',str(path)+'='+status]
    for name in ['b22_common_v1.py','b22_original_v3.py','b22_cold_pool_v2.py','b22_cold_job_v1.py','b22_cold_accept_v1.py']:cmd+=['--code',str(ROOT/'code'/name)]
    for path in [ROOT/'manifests/ORIGINAL_MODELS_V1.json',ROOT/'manifests/DATA_V2.json',*sorted((ROOT/'frozen/counters').glob('*.py'))]:cmd+=['--code',str(path)]
    if gpus and 'real16' in ident:cmd+=['--no-fill']
    out=json.loads(subprocess.check_output(cmd+['--']+list(map(str,args)),text=True));save(target,out);return ident

def main():
    routes=[]
    for group in GROUPS:
        slug=group.lower().replace('-','_');gate=submit(slug+'_cold_real16_v1',16,160,640,-110,[],['{python}','-u','-B',ROOT/'code/b22_cold_job_v1.py','--group',group,'--scope','real16'],
            [(ROOT/'acceptance/COLD_DSW_V4.json','PASS_B22_FRESH_RAW_PUBLIC_IL_DSW_WITH_GRAPH_COUNTS'),(ROOT/'acceptance/COLD_CONCURRENCY_DSW_V1.json','PASS_B22_ACTUAL_RAW_2_3_4_SINGLE_CARD')])
        accept=submit(slug+'_cold_real16_accept_v1',0,8,48,-111,[gate],['{python}','-u','-B',ROOT/'code/b22_cold_accept_v1.py','--group',group,'--scope','real16'])
        cold=submit(slug+'_independent_cold_formal_v1',16,160,640,-100,[accept],['{python}','-u','-B',ROOT/'code/b22_cold_job_v1.py','--group',group,'--scope','formal'])
        final=submit(slug+'_cold_formal_accept_v1',0,8,64,-101,[cold],['{python}','-u','-B',ROOT/'code/b22_cold_accept_v1.py','--group',group,'--scope','formal'])
        routes.append(dict(group=group,real16=gate,real16_accept=accept,cold_formal=cold,cold_accept=final))
    save(ROOT/'resources/INITIAL_TASK_GRAPH_V1.json',dict(status='SUBMITTED_FOUR_HIGHEST_PRIORITY_INDEPENDENT_COLD_CHAINS',time=stamp(),routes=routes,
        one_GPU_task_per_route_at_a_time=True,max_four_route_GPU_tasks=True,remaining_resources_for_B16_S255=True,
        no_inflight_jobs_interrupted=True,formal_long_training_not_yet_submitted=True))
    print('B22_FOUR_INITIAL_HIGHEST_PRIORITY_CHAINS_SUBMITTED',flush=True)
if __name__=='__main__':main()
