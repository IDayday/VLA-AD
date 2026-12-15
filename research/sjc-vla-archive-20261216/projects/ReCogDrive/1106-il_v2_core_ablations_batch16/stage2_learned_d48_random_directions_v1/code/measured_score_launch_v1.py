"""Synchronous actual-16 scorer training, same global64 batches/optimizer budget."""
from pathlib import Path
import os,sys,json,time,socket,subprocess,argparse
ROOT=Path('/mnt/workspace/ReCogDrive/1106-il_v2_core_ablations_batch16')
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.monitor import progress
def read(p):
 for attempt in range(8):
  try:return json.loads(p.read_text())
  except (OSError,json.JSONDecodeError):
   if attempt==7:raise
   time.sleep(min(4,.2*2**attempt))
def main(a):
 cfg=read(Path(a.config));devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
 out=Path(cfg['workflow_root'])/'score_launches'/cfg['name']/a.scope;out.mkdir(parents=True,exist_ok=False)
 with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
 jobs=[]
 try:
  for rank,device in enumerate(devices):
   log=(out/f'rank{rank:02d}.log').open('x');cmd=[sys.executable,'-u','-B','/mnt/workspace/ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_learned_d48_random_directions_v1/code/measured_kernel_v1.py','--kernel','/mnt/workspace/ReCogDrive/1106-il_v2_core_ablations_batch16/code/score_ddp.py','--config',a.config,'--scope',a.scope,'--rank',str(rank),'--world','16']
   if a.steps:cmd+=['--steps',str(a.steps)]
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),PYTHONPATH=str(ROOT/'frozen/train_v1'),PYTHONDONTWRITEBYTECODE='1')
   jobs.append((subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log,rank))
  while any(p.poll() is None for p,_,_ in jobs):
   failed=[dict(rank=r,returncode=p.returncode) for p,_,r in jobs if p.poll() not in [None,0]]
   if failed:raise RuntimeError(failed)
   live=Path(cfg['workflow_root'])/'scorers'/cfg['name']/a.scope/'LIVE.json';total=4*(a.steps or 1341);done=0
   if live.exists():
    d=read(live);done=(d['epoch']-1)*(a.steps or 1341)+min(d['step']+1,a.steps or 1341)
   progress(done,total,'k32_scorer_ddp');time.sleep(15)
  assert all(p.returncode==0 for p,_,_ in jobs),[(r,p.returncode) for p,_,r in jobs]
  donefile=Path(cfg['workflow_root'])/'scorers'/cfg['name']/a.scope/'COMPLETE.json';assert donefile.exists()
  progress(total,total,'k32_scorer_ddp');(out/'COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_K32_SCORER_16',result=str(donefile),global_batch=64,world=16))+'\n')
 finally:
  for child,_,_ in jobs:
   if child.poll() is None:child.terminate()
  for child,log,_ in jobs:
   try:child.wait(timeout=30)
   except subprocess.TimeoutExpired:child.kill();child.wait()
   log.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scope',default='formal');p.add_argument('--steps',type=int,default=0);main(p.parse_args())
