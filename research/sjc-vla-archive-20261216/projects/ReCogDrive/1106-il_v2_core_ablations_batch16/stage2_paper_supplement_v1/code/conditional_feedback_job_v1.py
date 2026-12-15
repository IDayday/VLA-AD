"""Bounded public-queue shards, actual original G and official v2 scoring."""
from pathlib import Path
import os,sys,json,time,argparse,subprocess,hashlib
R=Path(__file__).resolve().parents[2];F=Path(__file__).resolve().parents[1]/'frozen/feedback_v3';C=R/'frozen/train_v1'
def read(p):
 for n in range(8):
  try:return json.loads(Path(p).read_text())
  except (OSError,json.JSONDecodeError):
   if n==7:raise
   time.sleep(min(4,.2*2**n))
def main(a):
 lib=read(a.library);K=lib['K'];base=R/'feedback'/lib['branch']/lib['variant'];env=dict(os.environ,B16_LIBRARY_PATH=str(Path(a.library).resolve()),PYTHONPATH=os.pathsep.join([str(F),str(C)]),PYTHONDONTWRITEBYTECODE='1');sys.path.insert(0,'/mnt/workspace/compute-pool');from poollib.monitor import progress
 if a.action in ['merge','mixed_gate']:
  cmd=[sys.executable,'-u','-B',str(F/'b16_feedback_merge.py'),a.action];child=subprocess.Popen(cmd,env=env)
  try:
   while child.poll() is None:
    p=base/f'K{K}/merged/v1/LIVE.json'
    if p.exists():d=read(p);progress(d['done'],d['total'],'B16_merge')
    time.sleep(15)
   assert child.returncode==0
  finally:
   if child.poll() is None:child.terminate();child.wait()
  return
 devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;world=64 if a.scope=='real16' else a.world;offset=0 if a.scope=='real16' else a.pool*64;task=os.environ['COMPUTE_POOL_TASK'];out=base/f'K{K}/{a.scope}/launches'/task;out.mkdir(parents=True,exist_ok=False);jobs=[];count=128 if a.scope=='real16' else lib.get('evaluation_count',115434);target=sum(len(range(r,count,world)) for r in range(offset,offset+64))
 try:
  for j in range(64):
   rank=offset+j;device=devices[j%16];log=(out/f'rank{rank:04d}.log').open('x');cmd=[sys.executable,'-u','-B',str(F/'b16_feedback_worker.py'),'--scope',a.scope,'--rank',str(rank),'--world',str(world)];jobs.append((subprocess.Popen(cmd,env=dict(env,CUDA_VISIBLE_DEVICES=device,K32_PHYSICAL_DEVICE=device),stdout=log,stderr=subprocess.STDOUT),log,rank))
  while any(p.poll() is None for p,_,_ in jobs):
   failures=[dict(rank=r,rc=p.returncode) for p,_,r in jobs if p.poll() not in [None,0]]
   if failures:raise RuntimeError(failures)
   done=0
   for _,_,rank in jobs:
    folder=base/f'K{K}/{a.scope}/workers/rank{rank:03d}'
    if (folder/'COMPLETE.json').exists():done+=read(folder/'COMPLETE.json')['scenes']
    elif (folder/'LIVE.json').exists():done+=read(folder/'LIVE.json')['done']
   progress(min(done,target),target,'B16_feedback_'+a.scope);time.sleep(15)
  assert all(p.returncode==0 for p,_,_ in jobs)
  if a.scope=='real16':
   rows=[read(base/f'K{K}/real16/workers/rank{j:03d}/COMPLETE.json') for j in range(64)];assert len({x['physical_device'] for x in rows})==16 and all(x['scenes']==2 for x in rows)
  (out/'COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_B16_FEEDBACK_PUBLIC_SHARD',scope=a.scope,pool=a.pool,world=world,devices=16,workers=64,library=str(Path(a.library).resolve())))+'\n');progress(target,target,'B16_feedback_'+a.scope)
 finally:
  for p,_,_ in jobs:
   if p.poll() is None:p.terminate()
  for p,log,_ in jobs:
   try:p.wait(timeout=30)
   except subprocess.TimeoutExpired:p.kill();p.wait()
   log.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['pool','merge','mixed_gate']);p.add_argument('--library',required=True);p.add_argument('--scope',choices=['real16','formal'],default='formal');p.add_argument('--pool',type=int,default=0);p.add_argument('--world',type=int,default=1024);main(p.parse_args())
