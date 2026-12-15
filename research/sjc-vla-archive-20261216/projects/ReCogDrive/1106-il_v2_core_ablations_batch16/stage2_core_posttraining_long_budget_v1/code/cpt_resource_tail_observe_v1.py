"""Read-only foreground bridge for individual resource closeout and idle gaps."""
from cpt_common_v1 import *
import fcntl

S=W/'1110-posttrained_base_repair_workflow_batch19/stage2'
SETS=[S/'resources/replacement_nodes_v1',ROOT/'resources/new_nodes_lifecycle_v1',ROOT/'resources/additional_nodes_lifecycle_v1']
IDS={'dlc1w6i1ajtowkel','dlc3t5n2jigvd2dv','dlcs6ix3fc8s2qd8','dlcyu96a3b10d9qe','dlc11xxbm3ynxl7w','dlc1n1uk23b5iyuu'}


def safe(p):
 for attempt in range(4):
  try:return json.loads(p.read_text())
  except (OSError,ValueError):
   if attempt==3:raise
   time.sleep(.05*2**attempt)


def main():
 folder=ROOT/'resources/resource_tail_foreground_v1';folder.mkdir(parents=True,exist_ok=True)
 lock=(folder/'lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 previous=None;idle_since={};last_error=None
 while True:
  try:
   rows=[];issues=[];retired=[];gate_closed=[];all_complete=True
   for group in SETS:
    metric=safe(group/'utilization_watch/LIFETIME_LATEST_V1.json')
    all_complete=all_complete and (group/'acceptance/RESOURCE_RELEASE_V1.json').exists()
    for r in metric['rows']:
     ident=r['job'];assert ident in IDS;node=ident+'-master-0'
     ended=(group/'resource_release_v1'/ident/'RETIRED.json').exists()
     if ended:retired.append(ident)
     live=safe(Path('/mnt/workspace/compute-pool/pools/main/nodes')/node/'LIVE.json')
     gpu=[v['id'] for v in live.get('tasks',[]) if v['allocation'].get('devices')]
     ready=r['ready_for_release_mean_guard']
     if ready:gate_closed.append(ident)
     if not ended:
      age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(live['time'])).total_seconds()
      if age>120:issues.append(dict(job=ident,reason='PUBLIC_NODE_HEARTBEAT_STALE',age_seconds=age))
      if not gpu:
       idle_since.setdefault(ident,time.time())
       if time.time()-idle_since[ident]>90:issues.append(dict(job=ident,reason='NO_GPU_TASK_LONGER_THAN_90_SECONDS',seconds=time.time()-idle_since[ident]))
      else:idle_since.pop(ident,None)
     rows.append(dict(job=ident,retired=ended,lifetime_mean=r['utilization']['util_low'],coverage=r['utilization']['coverage'],ready_for_release=ready,GPU_tasks=gpu,source_measurement_time=metric['time']))
   fill=S/'auxiliary_gpu_fill_v1'
   if not all_complete:
    if (fill/'DISABLED').exists():issues.append(dict(reason='FILL_DISABLED_REQUIRES_REVIEW',proof=str(fill/'DISABLED')))
    ctl=safe(fill/'CONTROL.json')
    if time.time()-ctl['updated_epoch']>90:issues.append(dict(reason='FILL_CONTROL_STALE',age_seconds=time.time()-ctl['updated_epoch']))
   signature=json.dumps(dict(retired=sorted(retired),eligible=sorted(gate_closed),issues=issues,all_complete=all_complete),sort_keys=True)
   value=dict(event='RESOURCE_TAIL_STAGE',status='COMPLETE' if all_complete else 'MONITORING_PER_NODE_LIFETIME_AND_FILL',time=stamp(),pid=os.getpid(),rows=rows,issues=issues,retired=sorted(retired),all_resource_acceptances_complete=all_complete)
   save(folder/'LIVE.json',value,replace=True)
   if signature!=previous:print(json.dumps(value,ensure_ascii=False),flush=True);previous=signature
   if all_complete:
    assert set(retired)==IDS
    save(folder/'COMPLETE.json',dict(status='PASS_ALL_SIX_RESOURCE_RELEASES_AND_LIFETIME_RECORDS_OBSERVED',time=stamp(),sources=[ref(g/'acceptance/RESOURCE_RELEASE_V1.json') for g in SETS]));return
   last_error=None
  except Exception as error:
   message=(type(error).__name__,str(error)[-400:])
   if message!=last_error:print(json.dumps(dict(event='RESOURCE_TAIL_ATTENTION',error=message)),flush=True);last_error=message
  time.sleep(60)


if __name__=='__main__':main()
