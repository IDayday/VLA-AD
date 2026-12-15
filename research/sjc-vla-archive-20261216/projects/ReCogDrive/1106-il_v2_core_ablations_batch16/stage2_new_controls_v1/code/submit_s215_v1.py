"""Urgent native Nav2 TEST first; scientific dependencies only, no assigned node."""
from s215_common_v1 import *
import subprocess
POOL='/mnt/workspace/compute-pool/bin/pool'

def submit(ident,gpu,cpu,mem,needs,args):
    codes=list((ROOT/'code').glob('s215_*_v1.py'))
    cmd=[POOL,'submit','--id',ident,'--group','b16_s215_native_nav2_v1',
        '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority','-200',
        '--stall-seconds','1800']
    for dep in needs:cmd+=['--after',dep]
    for p in codes:cmd+=['--code',str(p)]
    result=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B']+list(map(str,args)),text=True))
    save(ROOT/'resources/tasks'/f'{ident}.json',result);return ident

def main():
    assert read(OUT/'DSW_ACCEPTANCE_V1.json')['status']=='PASS_S215_RAW_FULL_MODEL_DSW'
    assert read(OUT/'metric/DSW/worker00/COMPLETE.json')['scenes']==2
    save(OUT/'DSW_METRIC_ACCEPTANCE_V1.json',dict(status='PASS_S215_REAL_V2_SCORING_DSW_TWO_NATIVE_PLANS',
        source=ref(OUT/'metric/DSW/worker00/COMPLETE.json'),engineering_only=True))
    real=submit('b16_s215_native_real16_v1',16,64,384,[],[ROOT/'code/s215_infer_v1.py','launch','--scope','real16'])
    formal=submit('b16_s215_native_TEST_generation_v1',16,64,384,[real],[ROOT/'code/s215_infer_v1.py','launch','--scope','formal'])
    metrics=[]
    for shard in range(4):
        metrics.append(submit(f'b16_s215_native_TEST_metric_p{shard:02d}_v1',0,12,96,[formal],
            [ROOT/'code/s215_metric_v1.py','worker','--scope','formal','--shard',shard,'--shards',4,'--workers',8]))
    accepted=submit('b16_s215_native_TEST_accept_v1',0,12,96,metrics,[ROOT/'code/s215_metric_v1.py','merge'])
    save(ROOT/'resources/S215_TASK_GRAPH_V1.json',dict(status='SUBMITTED_NATIVE_DRIVOR_NAV2_TEST_FIRST',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),priority=-200,real16=real,
        generation=formal,metrics=metrics,acceptance=accepted,
        deadline_UTC='2026-11-08T14:10:30+00:00',no_TRAIN_or_TUNE_dependency=True,
        no_fixed_node=True,codes=[ref(p) for p in (ROOT/'code').glob('s215_*_v1.py')]))
    print('S215_SEVEN_HIGHEST_PRIORITY_TASKS_SUBMITTED',flush=True)

if __name__=='__main__':main()
