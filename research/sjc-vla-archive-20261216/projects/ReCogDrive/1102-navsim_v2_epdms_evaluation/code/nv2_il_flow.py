"""Finite conditional evaluation graph, with task/compute scheduling decoupled."""
from nv2_il_common import *
import argparse

def gpu_pool(a):
 setup('IL_gpu_pool/'+a.population+'/'+a.scope+'/'+str(a.pool));check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=IL/'gpu_pools'/a.population/a.scope/f'pool{a.pool:02d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 running=[];failed=[];completed=[];base=Path(__file__).parent
 if a.with_test_score:
  live=IL/f'score_workers/TEST/formal/shard{a.pool:03d}/LIVE.json';done=live.with_name('COMPLETE.json');args=[sys.executable,'-u','-B',str(base/'nv2_supervise.py'),'--script','nv2_il_score.py','--live',str(live),'--done',str(done),'--','worker','--population','TEST','--shard',str(a.pool),'--shards','6','--workers','16'];log=(out/'CPU_TEST.log').open('x');p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT);running.append(dict(name='CPU_TEST',child=p,log=log))
 for j,device in enumerate(devices):
  rank=a.pool*16+j;args=[sys.executable,'-u','-B',str(base/'nv2_il_model.py'),'worker','--population',a.population,'--rank',str(rank),'--world',str(a.world),'--scope',a.scope]
  if a.smoke:args+=['--limit','1']
  log=(out/f'rank{rank:03d}.log').open('x');p=subprocess.Popen(args,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);running.append(dict(name=str(rank),child=p,log=log));time.sleep(.1)
 while running:
  remain=[]
  for item in running:
   code=item['child'].poll()
   if code is None:remain.append(item);continue
   item['log'].close();(completed if code==0 else failed).append(dict(name=item['name'],returncode=code))
  running=remain;atomic(out/'LIVE.json',dict(time=stamp(),completed=completed,failed=failed,running=[i['name'] for i in running]));time.sleep(2)
 assert not failed,failed;atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_ORIGINAL_IL_GPU_POOL',time=stamp(),population=a.population,engineering_only=a.smoke,completed=completed),True);print('IL_GPU_POOL_COMPLETE',a.population,a.pool,flush=True)

def requirements(path,status):return dict(path=str(path),status=status)

def score_tasks(pop,shards,needs,version,priority):
 code=Path(__file__).parent;tasks=[];points=[]
 for shard in range(shards):
  live=IL/f'score_workers/{pop}/formal/shard{shard:03d}/LIVE.json';done=live.with_name('COMPLETE.json');t=submit(f'nv2_il_{version}_{pop}_score{shard:02d}',code/'nv2_supervise.py',['--script','nv2_il_score.py','--live',live,'--done',done,'--','worker','--population',pop,'--shard',shard,'--shards',shards,'--workers',32],cpu=64,needs=needs,priority=priority);tasks.append(t);points.append(requirements(done,'COMPLETE_NV2_ORIGINAL_IL_METRIC_SHARD'))
 tasks.append(submit(f'nv2_il_{version}_{pop}_merge',code/'nv2_il_score.py',['merge','--population',pop],cpu=8,needs=points,priority=priority-10));tasks.append(submit(f'nv2_il_{version}_{pop}_audit',code/'nv2_il_score.py',['audit','--population',pop],cpu=8,needs=[requirements(IL/f'summary/{pop}/COMPLETE.json','COMPLETE_NV2_ORIGINAL_IL_POPULATION')],priority=priority-20));return tasks

def conditional_train():
 setup('IL_conditional_train');check_code();d=read(IL/'audit/TEST/COMPLETE.json');assert d['status']=='PASS_NV2_ORIGINAL_IL_FULL_POPULATION';run=d['IL']>d['RL'];record=dict(status='COMPLETE_NV2_ORIGINAL_IL_TRAIN_DECISION',time=stamp(),TEST_IL=d['IL'],TEST_RL=d['RL'],delta=d['delta'],run_train=run,rule='strictly higher full TEST S0-S4 mean ePDMS; predetermined',no_broad_exploration=True);atomic(IL/'resources/TRAIN_DECISION.json',record,True)
 if not run:
  atomic(IL/'resources/TRAIN_SIDE_COMPLETE.json',dict(status='COMPLETE_NV2_ORIGINAL_IL_TRAIN_SIDE',time=stamp(),skipped=True,reason='IL full TEST not above RL Base'),True);print('IL_TRAIN_NOT_TRIGGERED',flush=True);return
 code=Path(__file__).parent;version=code.name;tasks=[];points=[]
 for pool in range(6):
  t=submit(f'nv2_il_{version}_TRAIN_SIDE_gpu{pool}',code/'nv2_il_flow.py',['gpu_pool','--population','TRAIN_SIDE','--pool',pool],gpu=16,cpu=64,needs=[requirements(IL/'resources/REAL_GPU_GATE.json','PASS_NV2_ORIGINAL_IL_REAL16')],priority=-10000);tasks.append(t);points.append(requirements(IL/f'gpu_pools/TRAIN_SIDE/formal/pool{pool:02d}/COMPLETE.json','COMPLETE_NV2_ORIGINAL_IL_GPU_POOL'))
 for pop,shards in [('TUNE',12),('TRAIN',36)]:tasks+=score_tasks(pop,shards,points,version,-9500 if pop=='TUNE' else -9000)
 tasks.append(submit(f'nv2_il_{version}_TRAIN_SIDE_complete',code/'nv2_il_flow.py',['train_complete'],cpu=4,needs=[requirements(IL/f'audit/{p}/COMPLETE.json','PASS_NV2_ORIGINAL_IL_FULL_POPULATION') for p in ['TRAIN','TUNE']],priority=-11000));atomic(IL/'resources/TRAIN_SUBMISSION.json',dict(time=stamp(),tasks=tasks,conditional_on_complete_TEST=True),True);print('IL_TRAIN_TRIGGERED',len(tasks),flush=True)

def train_complete():
 check_code();rows=[read(IL/f'audit/{p}/COMPLETE.json') for p in ['TRAIN','TUNE']];atomic(IL/'resources/TRAIN_SIDE_COMPLETE.json',dict(status='COMPLETE_NV2_ORIGINAL_IL_TRAIN_SIDE',time=stamp(),skipped=False,rows=rows),True)

def finish():
 setup('IL_final_acceptance');check_code();model=read(IL/'resources/MODEL.json');assert sha(model['checkpoint']['path'])==model['checkpoint']['sha256'];decision=read(IL/'resources/TRAIN_DECISION.json');populations=['TEST','NAVHARD']+(['TRAIN','TUNE'] if decision['run_train'] else []);rows=[read(IL/f'audit/{p}/COMPLETE.json') for p in populations];assert all(r['status']=='PASS_NV2_ORIGINAL_IL_FULL_POPULATION' for r in rows);assert read(IL/'resources/REAL_GPU_GATE.json')['status']=='PASS_NV2_ORIGINAL_IL_REAL16';assert read(IL/'resources/TRAIN_SIDE_COMPLETE.json')['skipped']==(not decision['run_train']);atomic(IL/'ACCEPTANCE.json',dict(status='PASS_NV2_ORIGINAL_IL_CONDITIONAL_EVALUATION',time=stamp(),model=ref(IL/'resources/MODEL.json'),populations=rows,train_decision=decision,independent_task_not_research_batch=True,report_merged_with_RL=True),True);print('ORIGINAL_IL_FULL_EVALUATION_ACCEPTED',[(r['population'],r['IL'],r['RL']) for r in rows],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['gpu_pool','conditional_train','train_complete','finish']);p.add_argument('--population',default='NAVHARD');p.add_argument('--scope',default='formal');p.add_argument('--pool',type=int,default=0);p.add_argument('--world',type=int,default=96);p.add_argument('--smoke',action='store_true');p.add_argument('--with-test-score',action='store_true');a=p.parse_args();{'gpu_pool':lambda:gpu_pool(a),'conditional_train':conditional_train,'train_complete':train_complete,'finish':finish}[a.action]()
