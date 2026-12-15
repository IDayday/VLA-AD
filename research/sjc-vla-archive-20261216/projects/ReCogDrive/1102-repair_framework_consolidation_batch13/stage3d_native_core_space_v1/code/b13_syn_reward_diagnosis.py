"""Source-held synthetic reward vs complete real TUNE after pure synthetic continuation."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=ROOT/'stage5_synthetic_rl';OUT=BASE/'diagnosis/segment00_SYN_HELD'
def init():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('syn_reward_diag_score/'+str(os.getpid()))
def worker(a):
 environment('syn_reward_diag/'+str(a.rank));check_code();import torch,numpy as np
 from b10_driver_teacher import load_head,sample_chain
 from b13_syn_rl_input import case_folder,reward_group
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;rows=read(BASE/'resources/source_v2/DATA32.json')['SYN_HELD'];head=load_head().requires_grad_(False);source=read(BASE/'runs/formal/segment00/COMPLETE.json');head.load_state_dict(torch.load(source['weights']['path'],map_location='cuda',weights_only=False)['head']);take=rows[a.rank::a.world];start=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=init) as scorer,concurrent.futures.ThreadPoolExecutor(1) as writer:
  pending=[]
  def commit(row,future):
   d=future.result(timeout=1200);assert len(d)==2;path=OUT/'cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]/'COMPLETE.json';atomic(path,dict(status='COMPLETE_B13_SYN_HELD_REWARD_CASE',time=stamp(),sample_id=row['sample_id'],baseline=d[0],new=d[1],actor=source['weights'],noise='S0',not_standard_PDMS=True),True)
  for j,row in enumerate(take):
   p=OUT/'cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]/'COMPLETE.json'
   if p.exists():continue
   d=read(case_folder(row)/'COMPLETE.json');z=np.load(d['result']['path']);token=d['identity']['token']
   with torch.no_grad():plan=sample_chain(head,torch.tensor(z['z'],device='cuda')[None],torch.tensor(z['aux'],device='cuda')[None],token,noise=0)[1].cpu().numpy()
   pending.append(writer.submit(commit,row,scorer.submit(reward_group,dict(row=row,trajectories=[z['base_plan'],plan]))))
   if len(pending)>=2:pending.pop(0).result()
   if j%10==0:atomic(OUT/f'workers/rank{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(take),seconds=time.monotonic()-start))
  for f in pending:f.result()
 atomic(OUT/f'workers/rank{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_SYN_HELD_REWARD_RANK',time=stamp(),scenes=len(take)),True)
def pool():
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=OUT/'launcher';out.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  log=(out/f'rank{j:03d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--rank',str(j),'--world','64'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,j))
 errors=[]
 for p,log,j in children:
  rc=p.wait();log.close()
  if rc:errors.append(dict(rank=j,returncode=rc))
 assert not errors,errors
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_SYN_HELD_REWARD_POOL',time=stamp()),True)
def accept():
 check_code();import numpy as np
 rows=read(BASE/'resources/source_v2/DATA32.json')['SYN_HELD'];values=[]
 for row in rows:
  d=read(OUT/'cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]/'COMPLETE.json');values.append([d['baseline']['score']*100,d['new']['score']*100])
 z=np.array(values);tune=read(BASE/'evaluation/segment00/formal/TUNE/COMPLETE.json');result=npz(OUT/'RESULTS.npz',values=z);atomic(OUT/'ACCEPTANCE.json',dict(status='PASS_B13_SYNTHETIC_VS_REAL_REWARD_DIAGNOSIS',time=stamp(),source_held_scenes=len(rows),original_observed4s_reward=float(z[:,0].mean()),new_observed4s_reward=float(z[:,1].mean()),synthetic_reward_delta=float((z[:,1]-z[:,0]).mean()),real_TUNE_PDMS_delta=tune['delta'],same_objective_and_population=False,result=result,interpretation='diagnosis separates source-held synthetic reward response from real full-TUNE performance; neither alone proves forgetting'),True);print('B13_SYN_REWARD_DIAGNOSED',z.mean(0),tune['delta'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool','accept']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);a=p.parse_args();{'worker':lambda:worker(a),'pool':pool,'accept':accept}[a.action]()
