"""Hosted conditional dispatch after observed legal failure count; no node pinning."""
from s215_common_v1 import *
import subprocess
PAIR=ROOT/'S216_targeted_build/pairing_v1'
GROUP='b16_s216_enterprise_build_v2'

def submit(ident,gpu,cpu,mem,args,deps,codes):
    command=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
        '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),
        '--priority',str(read(ROOT/'resources/SYN_LOWEST_PRIORITY_V1.json')['priority']),
        '--stall-seconds','2400']
    for dep in deps:command+=['--after',dep]
    for code in codes:command+=['--code',str(code)]
    receipt=json.loads(subprocess.check_output(command+['--','{python}','-u','-B']+list(map(str,args)),text=True))
    save(ROOT/'resources/tasks'/f'{ident}.json',receipt)
    return ident

def main():
    manifest=PAIR/'formal/CASES.json'
    while not manifest.exists() or not (ROOT/'resources/S216_PAIR_PREP_DEPENDENCY_V2.json').exists():time.sleep(60)
    proof=read(manifest)
    if not proof['cases']:
        save(PAIR/'NO_ELIGIBLE_FAILURES_V1.json',dict(status='NO_CURRENT_IL_ENTERPRISE_S0_FAILURES',source=ref(manifest),
            no_pairs_fabricated=True,no_retraining_of_identical_main_library=True))
        print('S216_NO_ELIGIBLE_FAILURES_STOP_NEW_LIBRARY_CONSTRUCTION',flush=True);return
    codes=[ROOT/'code'/name for name in ['s215_common_v1.py','s216_pair_worker_v2.py','s216_pair_model_v1.py','s216_pair_metric_v1.py']]
    codes += [B16/'frozen/train_v1/b13_common.py',B16/'frozen/train_v1/b13_il_library.py',
        W/'1031-latent_selection_bottleneck_batch10/code/b10_driver_teacher.py',
        W/'1018-representation_repair_batch2/code/r2_counterfactual.py']
    worker=ROOT/'code/s216_pair_worker_v2.py';dep=read(ROOT/'resources/S216_PAIR_PREP_DEPENDENCY_V2.json')['task_id']
    gate=submit('b16_s216_pairs_real16_v2',16,80,512,[worker,'launch','--scope','real16'],[dep],codes)
    accept=submit('b16_s216_pairs_real16_accept_v2',0,12,64,[worker,'accept','--scope','real16'],[gate],codes)
    formal=[]
    for shard in range(4):
        formal.append(submit(f'b16_s216_pairs_p{shard:02d}_v2',16,80,512,
            [worker,'launch','--scope','formal','--shard',shard,'--shards','4'],[accept],codes))
    final=submit('b16_s216_pairs_full_accept_v2',0,12,64,[worker,'accept','--scope','formal','--shards','4'],formal,codes)
    save(ROOT/'resources/S216_PAIR_TASK_GRAPH_V2.json',dict(status='SUBMITTED_CURRENT_IL_ENTERPRISE_PAIRING',
        tasks=[gate,accept]+formal+[final],cases=proof['scenes'],source=ref(manifest),
        no_static_node_assignment=True,actual16_before_formal=True,one_optimization_per_GPU=True,
        priority=read(ROOT/'resources/SYN_LOWEST_PRIORITY_V1.json')['priority']))
    print('S216_BOUNDED_PAIR_TASKS_SUBMITTED',proof['scenes'],flush=True)
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','watch','--group',GROUP],check=True)

if __name__=='__main__':main()
