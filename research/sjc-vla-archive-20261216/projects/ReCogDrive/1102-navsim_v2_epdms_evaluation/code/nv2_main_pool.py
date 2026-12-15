from nv2_common import *
from nv2_main_assets import MAIN
import argparse
def main(a):
 setup('gpu_pool/'+str(a.pool));check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');jobs=list(range(a.pool*16,(a.pool+1)*16));out=MAIN/'gpu_pools'/a.scope/f'pool{a.pool:02d}';out.mkdir(parents=True,exist_ok=True);running=[];done=[];failed=[]
 if (out/'COMPLETE.json').exists():return
 while jobs or running:
  for device in [d for d in devices if d not in [r['device'] for r in running]]:
   if not jobs or failed:break
   rank=jobs.pop(0);log=(out/f'rank{rank:03d}.log').open('x');args=[sys.executable,'-u','-B',str(Path(__file__).parent/'nv2_main_raw.py'),'worker','--rank',str(rank),'--world','96','--scope',a.scope]
   if a.smoke:args+=['--limit','1']
   p=subprocess.Popen(args,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);running.append(dict(rank=rank,device=device,child=p,log=log));time.sleep(.25)
  remains=[]
  for r in running:
   code=r['child'].poll()
   if code is None:remains.append(r);continue
   r['log'].close();(done if code==0 else failed).append(dict(rank=r['rank'],returncode=code))
  running=remains;atomic(out/'LIVE.json',dict(time=stamp(),done=done,failed=failed,running=[r['rank'] for r in running],pending=jobs))
  if failed and not running:raise RuntimeError(failed)
  time.sleep(2)
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_NON_CEM_GPU_POOL',time=stamp(),done=done,engineering_only=a.smoke),True);print('NON_CEM_GPU_POOL_DONE',a.pool,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pool',type=int,default=0);p.add_argument('--scope',default='formal');p.add_argument('--smoke',action='store_true');main(p.parse_args())
