from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"frozen/train_v1"))
from b13_common import *
import argparse,socket,random
def launch(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');world=len(devices);assert world==16
 ephemeral=tuple(map(int,Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split()))
 port=None
 for candidate in random.SystemRandom().sample(range(15000,25000),500):
  if ephemeral[0]<=candidate<=ephemeral[1]:continue
  try:
   with socket.socket() as listener:listener.bind(('127.0.0.1',candidate))
   port=candidate;break
  except OSError:pass
 assert port is not None,'No free task-local port outside ephemeral range'
 cfg=read(a.config);workflow=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'));out=workflow/'launches'/cfg['name']/a.scope;out.mkdir(parents=True,exist_ok=True);workers=[]
 atomic(out/'PORT_BINDING.json',dict(port=port,ephemeral_range=ephemeral,chosen_outside_ephemeral=True),True)
 for rank,device in enumerate(devices):
  log=(out/f'rank{rank:02d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve().parents[2]/'frozen/train_v1/b13_v1_train.py'),'--config',a.config,'--scope',a.scope,'--rank',str(rank),'--world',str(world)]
  if a.steps:cmd+=['--steps',str(a.steps)]
  child=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port)),stdout=log,stderr=subprocess.STDOUT);workers.append((rank,child,log))
 remaining=workers;failed=[]
 while remaining:
  wait=[]
  for rank,child,log in remaining:
   rc=child.poll()
   if rc is None:wait.append((rank,child,log))
   else:log.close();failed.extend([dict(rank=rank,returncode=rc)] if rc else [])
  if failed:
   # Only exact child handles created above; stop a failed DDP group before it hangs.
   for _,child,_ in wait:child.terminate()
   for _,child,log in wait:
    try:child.wait(timeout=30)
    except subprocess.TimeoutExpired:child.kill();child.wait()
    log.close()
   atomic(out/'FAILED.json',dict(status='FAILED_B13_CORE_DDP',time=stamp(),ranks=failed),True);raise RuntimeError(failed)
  remaining=wait;time.sleep(2)
 done=workflow/'runs'/cfg['name']/a.scope/'COMPLETE.json';assert read(done)['status']=='COMPLETE_B13_CORE_COURSE';atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_CORE_LAUNCH',time=stamp(),result=ref(done)),True)
def gate():
 check_code();checks=[]
 for course in ['DIRECT3','TWO_TO_THREE']:
  run=ROOT/'stage1_workflow/runs'/f'{course}_S20261026'/'real16'
  for epoch in range(1,5):
   d=read(run/f'epoch{epoch}/COMPLETE.json');assert d['engineering_only'];rows=[read(run/f'epoch{epoch}/rank{r:02d}_FINAL.json') for r in range(16)];assert len({r['weights_sha256'] for r in rows})==1
   exposure=[read(run/f'epoch{epoch}/rank{r:02d}_EXPOSURE.json') for r in range(16)];assert len(set(i for r in exposure for i in r['indices']))==32;checks.append(dict(course=course,epoch=epoch,calls=d['calls'],paired_global_batch=32,all_rank_weights_equal=True))
 for epoch in range(1,5):
  left=[read(ROOT/f'stage1_workflow/runs/DIRECT3_S20261026/real16/epoch{epoch}/rank{r:02d}_EXPOSURE.json')['indices'] for r in range(16)];right=[read(ROOT/f'stage1_workflow/runs/TWO_TO_THREE_S20261026/real16/epoch{epoch}/rank{r:02d}_EXPOSURE.json')['indices'] for r in range(16)];assert left==right
 atomic(ROOT/'stage1_workflow/REAL16_GATE.json',dict(status='PASS_B13_V1_TWO_COURSES_REAL16',time=stamp(),checks=checks,matched_exposure=True,no_historical_learned_initialization=True),True);print('B13_CORE_REAL16_PASS',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['launch','gate']);p.add_argument('--config');p.add_argument('--scope',default='formal');p.add_argument('--steps',type=int,default=0);a=p.parse_args();launch(a) if a.action=='launch' else gate()
