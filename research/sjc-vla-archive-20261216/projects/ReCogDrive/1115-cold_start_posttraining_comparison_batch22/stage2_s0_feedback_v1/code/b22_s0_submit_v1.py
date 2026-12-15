"""Stage-private public-pool submissions; no global scheduling or running-task changes."""
from b21_common_v1 import *
import subprocess


def submit(ident,args,deps=(),gpus=16,cpus=128,mem=512,priority=-60,exclusive=False):
    assert ident.startswith('b22_s0_')
    out=ROOT/'resources/submissions'/(ident+'.json')
    if out.exists():return ident
    files=[p for folder in ['code','frozen/main_train_v1','frozen/feedback_v1'] for p in (ROOT/folder).iterdir() if p.is_file() and p.suffix=='.py']
    files += [ROOT/'frozen/main_runtime_v1.py',ROOT/'configs/RAW_BASE_V1.json']
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b22_s0_v1',
        '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),
        '--cwd',str(ROOT),'--no-fill','--stall-seconds','1800',
        '--env','PYTHONDONTWRITEBYTECODE=1','--env','OPENBLAS_NUM_THREADS=1','--env','OMP_NUM_THREADS=1']
    if exclusive:cmd+=['--exclusive']
    for dep in deps:cmd+=['--after',dep]
    for p in files:cmd+=['--code',str(p)]
    value=json.loads(subprocess.check_output(cmd+['--']+list(map(str,args)),text=True))
    save(out,value);return ident


if __name__=='__main__':
    proof=read(ROOT/'engineering/PREFIX_DSW_V1.json')
    assert proof['status']=='PASS_B22_S0_RAW_PREFIX_DSW' and proof['TRAIN_Base_only_S0']
    gate=submit('b22_s0_prefix_actual16_gate_v1',
        ['{python}','-u','-B',ROOT/'code/b22_s0_prefix_gate_v1.py','real16'],priority=-82,exclusive=True)
    tasks=[]
    for shard in range(4):
        tasks.append(submit(f'b22_s0_raw_TRAIN_TUNE_shard{shard:02d}_v1',
            ['{python}','-u','-B',ROOT/'code/b22_s0_prefix_v1.py','pool','--scope','formal',
             '--shard',str(shard),'--shards','4','--processes','2'],deps=[gate],exclusive=True))
    merge=submit('b22_s0_raw_TRAIN_TUNE_merge_v1',
        ['{python}','-u','-B',ROOT/'code/b22_s0_prefix_v1.py','merge','--scope','formal','--shards','4','--processes','2'],
        deps=tasks,gpus=0,cpus=32,mem=64,priority=-61)
    save(ROOT/'resources/PREFIX_TASK_GRAPH_V1.json',dict(time=stamp(),DSW=ref(ROOT/'engineering/PREFIX_DSW_V1.json'),
        actual16_gate=gate,formal_shards=tasks,merge=merge,
        only_free_nodes_claim_dynamically=True,no_binding_no_running_training_interruption=True,
        all_measurement_tasks_disable_fill=True,TRAIN_Base_G5_noises=1,TUNE_Base_G5_calls=0))
    print('B22_S0_PREFIX_GATE_AND_FOUR_SHARDS_QUEUED',gate,tasks,flush=True)
