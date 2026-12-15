"""One active GPU chain per route: native16 gate then equal-opportunity pilots."""
from b22_common_v1 import *
import subprocess
CLI='/mnt/workspace/compute-pool/bin/pool'

def submit(ident,gpus,cpus,mem,priority,deps,args,requires=()):
    target=ROOT/'resources/submissions'/(ident+'.json')
    if target.exists():return ident
    cmd=[CLI,'submit','--id',ident,'--group','b22_v1','--gpus',str(gpus),'--cpus',str(cpus),
         '--mem-gb',str(mem),'--priority',str(priority),'--cwd',str(ROOT),'--stall-seconds','1800',
         '--env','PYTHONDONTWRITEBYTECODE=1']
    for dep in deps:cmd+=['--after',dep]
    for p,status in requires:cmd+=['--require-status',str(p)+'='+status]
    names=['b22_common_v1.py','b22_original_v3.py','b22_model_v1.py','b22_model_v2.py','b22_schedule_v1.py',
           'b22_v2_cpu_v1.py','b22_mining_v1.py','b22_cost_v1.py','b22_train_v3.py','b22_native_gate_accept_v1.py',
           'b22_counter_v1.py','b22_counter_v2.py']
    for n in names:cmd+=['--code',str(ROOT/'code'/n)]
    for p in [ROOT/'manifests/ORIGINAL_MODELS_V1.json',ROOT/'manifests/DATA_V2.json',ROOT/'manifests/NEIGHBORS_V1.json',
              ROOT/'manifests/NATIVE_REWARD_DISPATCH_V1.pkl.xz',ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json',
              *sorted((ROOT/'configs').glob('*/LR*_R8.json')),*sorted((ROOT/'frozen/counters').glob('*.py'))]:cmd+=['--code',str(p)]
    if gpus and 'real16' in ident:cmd+=['--no-fill']
    out=json.loads(subprocess.check_output(cmd+['--']+list(map(str,args)),text=True));save(target,out);return ident

def main():
    initial=read(ROOT/'resources/INITIAL_TASK_GRAPH_V1.json');routes=[]
    for row in initial['routes']:
        group=row['group'];slug=group.lower().replace('-','_');deps=[row['cold_accept']]
        if group.endswith('BAL'):
            mining=submit(slug+'_own_Base_hard_mining_v1',0,8,64,-101,deps,
                ['{python}','-u','-B',ROOT/'code/b22_mining_v1.py','--group',group])
            deps=[mining]
        gate=submit(slug+'_native_real16_v1',16,160,640,-90,deps,
            ['{python}','-u','-B',ROOT/'code/b22_train_v3.py','pool','--group',group,'--trial','LR1_R8','--scope','real16','--target','3'],
            [(ROOT/'acceptance/TRAIN_LOOP_DSW_V2.json','PASS_B22_ACTUAL_TRAIN_LOOP_DSW'),
             (ROOT/'acceptance/NATIVE_TRAINING_DSW_V3.json','PASS_B22_NATIVE_SFT_GRPO_DSW_UPDATES_AND_RESUME')])
        accept=submit(slug+'_native_real16_accept_v1',0,8,32,-91,[gate],
            ['{python}','-u','-B',ROOT/'code/b22_native_gate_accept_v1.py','--group',group,'--trial','LR1_R8','--task',gate])
        pilots=[];last=accept
        for k in [1,2,3]:
            last=submit(slug+f'_LR{k}_pilot_train_v1',16,160,640,-90,[last],
                ['{python}','-u','-B',ROOT/'code/b22_train_v3.py','pool','--group',group,'--trial',f'LR{k}_R8','--scope','pilot'])
            pilots.append(last)
        routes.append(dict(group=group,native_gate=gate,native_accept=accept,pilot_tasks=pilots,
                           per_route_GPU_chain_serial=True,formal_starts_from_original_after_LR_selection=True))
    save(ROOT/'resources/TRAINING_TASK_GRAPH_V1.json',dict(status='SUBMITTED_FOUR_NATIVE_GATES_AND_TWELVE_LR_PILOTS',time=stamp(),routes=routes,
        max_simultaneous_B22_GPU_route_jobs=4,no_NAT_hard_mining=True,LR_search_cost_separate=True,no_inflight_work_interrupted=True))
    print('B22_FOUR_NATIVE_TRAIN_CHAINS_SUBMITTED',flush=True)

if __name__=='__main__':main()
