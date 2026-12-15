"""Run unchanged scientific kernels through the new public task interface."""
from pathlib import Path
import os,sys,json,time,subprocess,argparse,hashlib,atexit
ROOT=Path('/mnt/workspace/ReCogDrive/1106-il_v2_core_ablations_batch16');CODE=ROOT/'frozen/train_v1'
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.monitor import progress as public_progress
def progress(done,total,phase):
 if os.environ.get('COMPUTE_POOL_RUN_DIR'):public_progress(done,total,phase)
def cleanup(child):
 if child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()

def load(p):
 for n in range(8):
  try:return json.loads(Path(p).read_text())
  except (OSError,json.JSONDecodeError):
   if n==7:raise
   time.sleep(min(4,.2*2**n))
def main(a):
 build=load(ROOT/'resources/TRAIN_BUILD.json')
 for name,entry in build['files'].items():assert hashlib.sha256((CODE/name).read_bytes()).hexdigest()==entry['sha256'],name
 cfg=load(a.config);workflow=Path(cfg['workflow_root']);scope=a.scope
 if a.stage=='train':
  if a.single:
   cmd=[sys.executable,'-u','-B','/mnt/workspace/ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_learned_d48_random_directions_v1/code/measured_kernel_v1.py','--kernel','/mnt/workspace/ReCogDrive/1106-il_v2_core_ablations_batch16/frozen/train_v1/b13_v1_train.py','--config',a.config,'--scope',scope,'--world','1']
  else:cmd=[sys.executable,'-u','-B','/mnt/workspace/ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_learned_d48_random_directions_v1/code/measured_a3_launch_v1.py','launch','--config',a.config,'--scope',scope]
  if a.steps:cmd+=['--steps',str(a.steps)]
  donefile=workflow/'runs'/cfg['name']/scope/'COMPLETE.json';progressroot=donefile.parent
 elif a.stage=='predict':
  cmd=[sys.executable,'-u','-B',str(CODE/'b13_v1_prediction.py'),'pool','--config',a.config,'--scope',scope,'--training-scope',scope]
  donefile=workflow/'predictions'/cfg['name']/scope/'COMPLETE.json';progressroot=donefile.parent
 else:
  cmd=[sys.executable,'-u','-B',str(CODE/'b13_il_score.py'),'--config',a.config,'--scope',scope,'--prediction-scope',scope]
  donefile=workflow/'scorers'/cfg['name']/scope/'COMPLETE.json';progressroot=donefile.parent
 if donefile.exists():return
 logs=Path(cfg['workflow_root']).parent/'logs'/cfg['name'];logs.mkdir(parents=True,exist_ok=True)
 with (logs/f'{scope}_{a.stage}.log').open('x') as out:
  child=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT)
  atexit.register(cleanup,child)
  while child.poll() is None:
   if a.stage=='train':
    total=4*(a.steps or 1024);done=0
    for epoch in range(1,5):
     final=progressroot/f'epoch{epoch}/COMPLETE.json';live=progressroot/f'epoch{epoch}/LIVE.json'
     if final.exists():done+=a.steps or 1024
     elif live.exists():done+=load(live)['step']
   elif a.stage=='predict':
    total=115434;done=0
    for rank in range(16):
     p=progressroot/f'rank{rank:02d}/LIVE.json';final=progressroot/f'rank{rank:02d}/COMPLETE.json'
     if final.exists():done+=load(final)['scenes']
     elif p.exists():done+=load(p)['done']
   else:
    total=4*1341;done=0;live=progressroot/'LIVE.json'
    if live.exists():
     r=load(live);done=(r['epoch']-1)*1341+r['step']
   progress(min(done,total),total,'k32_'+a.stage)
   time.sleep(15)
  assert child.returncode==0,(child.returncode,cmd,str(logs))
 assert donefile.exists(),donefile
 progress(total,total,'k32_'+a.stage)
 print('K32_STAGE_COMPLETE',a.stage,cfg['name'],donefile,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','predict','score']);p.add_argument('--config',required=True);p.add_argument('--scope',default='formal');p.add_argument('--steps',type=int,default=0);p.add_argument('--single',action='store_true');main(p.parse_args())
