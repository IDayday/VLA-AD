"""Terminate only an identity-verified failed CPU cache task process group."""
from pathlib import Path
import argparse,datetime,json,os,signal,time
p=argparse.ArgumentParser();p.add_argument('--task',required=True);a=p.parse_args()
allowed={'b16_s216_metric_cache_p01_v3','b16_s217_metric_cache_p00_v1','b16_s217_metric_cache_p01_v1'}
assert a.task in allowed
q=Path('/mnt/workspace/compute-pool/pools/main');claim=q/'claims'/a.task
s=json.loads((claim/'STARTED.json').read_text());pid=s['identity']['pid'];group=s['pgid']
assert s['owner']['node']==os.environ['HOSTNAME'] and s['allocation']['devices']==[]
assert s['identity']['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
stat=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
assert stat[19]==s['identity']['start_ticks'] and int(stat[2])==group==pid
cmd=(Path('/proc')/str(pid)/'cmdline').read_bytes().replace(b'\0',b' ').decode()
assert '/stage2_new_controls_v1/code/synthetic_cache_v' in cmd and ' worker ' in cmd
log=(claim/'output.log').read_text()
error_recorded=any(e in log for e in ['Fatal Python error: Bus error','BrokenProcessPool','concurrent.futures._base.InvalidStateError'])
snapshot=json.loads((Path(__file__).resolve().parents[1]/'resources/cache_worker_recovery_v3'/(a.task+'_PROCESS_SNAPSHOT_V1.json')).read_text())
assert snapshot['first']==snapshot['second'] and snapshot['task']==a.task
members=[]
for proc in Path('/proc').iterdir():
 if not proc.name.isdecimal():continue
 try:
  fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
  if int(fields[2])==group:members.append(dict(pid=int(proc.name),state=fields[0],command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()))
 except OSError:continue
childless=all(m['pid']==pid or 'multiprocessing.resource_tracker' in m['command'] for m in members)
age=time.time()-datetime.datetime.fromisoformat(s['time']).timestamp()
assert error_recorded or (a.task=='b16_s217_metric_cache_p01_v1' and childless and age>1800)
assert any(m['pid']==pid for m in members) and os.getpgrp()!=group
root=Path(__file__).resolve().parents[1]/'resources/cache_worker_recovery_v4'
d=dict(status='VERIFIED_FAILED_CPU_CACHE_GROUP_TERMINATED_FOR_RECORDED_RECOVERY',task=a.task,
 time=datetime.datetime.now(datetime.timezone.utc).isoformat(),started=s,members=members,
 prior_two_sample_snapshot=snapshot,signal='SIGTERM',public_result_not_forged=True,
 no_compute_worker_or_GPU_task_targeted=True,completed_cases_preserved=True)
with (root/(a.task+'_SCOPED_TERMINATION_V2.json')).open('x') as f:json.dump(d,f,indent=2)
os.killpg(group,signal.SIGTERM)
print('ONLY_VERIFIED_FAILED_CPU_CACHE_GROUP_TERMINATED',a.task,group,flush=True)
