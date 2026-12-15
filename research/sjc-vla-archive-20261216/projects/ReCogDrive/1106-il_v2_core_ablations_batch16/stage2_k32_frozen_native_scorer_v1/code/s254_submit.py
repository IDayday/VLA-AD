from s254_common import *
from poollib.common import Pool
from poollib.queue import submit
r=read(ROOT/'inference/DSW/rank00/COMPLETE.json');assert r['outputs'][0]['TUNE_replay']['different_choices']==0
pool=Pool('/mnt/workspace/compute-pool/pools/main');codes=[str(p) for p in (ROOT/'code').glob('s254_*.py') if p.name!='s254_submit.py']
tasks=[]
for ident,gpu,cpu,mem,deps,action,priority in [('b16_s254_real16_v1',16,96,384,[],'real16',0),('b16_s254_real16_accept_v1',0,8,32,['b16_s254_real16_v1'],'accept16',0),('b16_s254_formal_v1',16,96,384,['b16_s254_real16_accept_v1'],'formal',1)]:
 t=submit(pool,['{python}','-u','-B',str(ROOT/'code/s254_job.py'),action],cpu,mem,gpu,ident,'b16_s254_v1',priority,cwd=str(ROOT),code_files=codes,timeout_seconds=1800)
 atomic(ROOT/'resources/submissions'/(ident+'.json'),t);tasks.append(ident)
atomic(ROOT/'resources/TASK_GRAPH.json',dict(status='SUBMITTED_S254_FROZEN_SCORE_INFERENCE',time=stamp(),tasks=tasks,then='CPU exact policy aggregation, diagnostic, independent acceptance, report',priority_only_no_whole_experiment_barrier=True))
print('S254_SUBMITTED',tasks,flush=True)
