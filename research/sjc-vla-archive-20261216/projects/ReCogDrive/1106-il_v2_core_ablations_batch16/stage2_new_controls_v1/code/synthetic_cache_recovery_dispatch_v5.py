"""Select actual successful or safely resumed cache parts; no forged dependency."""
from synthetic_progress_recovery_v5 import submit,result
from s215_common_v1 import *

def main():
 proof=ROOT/'resources/cache_worker_recovery_v4/DSW_IO_SCORES_ACCEPTANCE_V4.json';assert read(proof)['status'].startswith('PASS')
 gate=submit('b16_synthetic_metric_map_io_DLC_probe_v4',0,12,64,
  [ROOT/'code/synthetic_cache_io_probe_v1.py'],[],[ROOT/'code/synthetic_cache_io_probe_v1.py',ROOT/'code/synthetic_cache_v1.py'])
 domains={}
 while len(domains)<2:
  for short,domain in [('s216','enterprise'),('s217','SimScale')]:
   if short in domains:continue
   selected=[];waiting=False
   for index in range(4):
    old=f'b16_{short}_metric_cache_p{index:02d}_v1';r=result(old)
    if not r:waiting=True;break
    if r['status']=='COMPLETE':selected.append(old);continue
    assert r['status']=='FAILED'
    prior=f'b16_{short}_metric_cache_p{index:02d}_v3';task=Path('/mnt/workspace/compute-pool/pools/main/tasks')/(prior+'.json')
    if task.exists():
     state=result(prior)
     if not state or state['status']=='COMPLETE':selected.append(prior);continue
     assert state['status']=='FAILED';failed=prior
    else:failed=old
    new=f'b16_{short}_metric_cache_p{index:02d}_v4'
    selected.append(submit(new,0,12,64,[ROOT/'code/synthetic_cache_v4.py','worker','--domain',domain,
      '--shard',index,'--shards','4','--workers','2','--failed-task',failed],
      [gate,f'b16_{short}_authoritative_source_eligibility_v2'],[ROOT/'code/synthetic_cache_v4.py',ROOT/'code/synthetic_cache_v1.py']))
    print('ACTUAL_IO_RECOVERY_PART',domain,index,failed,new,flush=True)
   if waiting:continue
   merged=submit(f'b16_{short}_metric_cache_merge_v4',0,12,64,
    [ROOT/'code/synthetic_cache_v4.py','merge','--domain',domain,'--shards','4'],selected,[ROOT/'code/synthetic_cache_v4.py'])
   value=dict(status='DECLARED_ONE_DOMAIN_CACHE_IO_RECOVERY',domain=domain,merge=merged,parts=selected,
    io_probe=gate,DSW_score_parity=ref(proof),no_samples_removed=True,official_builder_unchanged=True)
   save(ROOT/'resources'/f'SYNTHETIC_CACHE_DOMAIN_{short.upper()}_V4.json',value);domains[short]=value
  if len(domains)<2:time.sleep(30)
 save(ROOT/'resources/SYNTHETIC_CACHE_TASKS_ACTIVE_V4.json',dict(status='DECLARED_CACHE_RECOVERY_ACTUAL_DEPENDENCIES',
  domains=domains,no_failed_task_forged_complete=True,no_global_environment_change=True))
 print('BOTH_ACTUAL_CACHE_IO_RECOVERY_DAGS_READY',flush=True)
if __name__=='__main__':main()
