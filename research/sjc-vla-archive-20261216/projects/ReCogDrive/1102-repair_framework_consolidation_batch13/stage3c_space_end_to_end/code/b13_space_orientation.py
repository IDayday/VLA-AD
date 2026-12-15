"""Matched-norm random-space control; tests direction orientation, not refitted random operators."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=ROOT/'stage3_ablations/SPACE_ORIENTATION'
def prepare():
 check_code();import numpy as np
 selection=read(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json');a=read(ROOT/'stage0_sources/EXPERT_SOURCE_AUDIT.json');bank=read(a['bank']['path']);space=read(bank['space']['path']);original=np.load(space['decoder']['path'])['basis_float64'];assert original.shape==(384,48);meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');ids=sorted(meta['indices']['TUNE']+meta['indices']['TEST']);seeds=[202611131,202611132,202611133];bases=[]
 for seed_value in seeds:
  q,_=np.linalg.qr(np.random.default_rng(seed_value).normal(size=(384,48)));assert np.linalg.norm(q.T@q-np.eye(48))<1e-10;bases.append(q)
 artifact=npz(BASE/'BASES.npz',original=original,random=np.stack(bases));atomic(BASE/'CASES.json',dict(status='READY_B13_MATCHED_NORM_RANDOM_SPACE',time=stamp(),selection=ref(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'),lambda_fixed=selection['lambda_fixed'],indices=ids,engineering_panel=meta['indices']['TUNE'][:64],seeds=seeds,bases=artifact,fit_scope='random bases independent of all scene outcomes; original operators and coefficients held fixed',claim='random orientation of exactly the same candidate correction coordinates and amplitude; does not test optimally refitted random-space operators',no_online_selector_training=True),True)
def rotate(delta,original,random_basis):
 import torch
 coeff=delta@original;result=coeff@random_basis.T;norm=delta.norm(dim=-1,keepdim=True);result=result*norm/result.norm(dim=-1,keepdim=True).clamp_min(1e-20);assert torch.allclose(norm,result.norm(dim=-1,keepdim=True),atol=2e-5,rtol=2e-6);assert result[:,0].abs().max()==0;return result
def worker(a):
 environment(f'space_orientation/{a.scope}/{a.rotation}/{a.rank}');check_code();import torch,numpy as np
 from b13_v1_core import Data,B8
 from b10_driver_teacher import load_head,sample_chain
 from b13_strength_collect import score,FIELDS,score_init
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;manifest=read(BASE/'CASES.json');data=Data();head=load_head().requires_grad_(False);basis=np.load(manifest['bases']['path']);original=torch.tensor(basis['original'],device='cuda',dtype=torch.float32);random=torch.tensor(basis['random'][a.rotation],device='cuda',dtype=torch.float32);ids=manifest['engineering_panel'][:1] if a.scope=='DSW' else manifest['engineering_panel'] if a.scope=='real16' else manifest['indices'];ids=ids[a.rank::a.world];ordinary=read(B8/'manifests/ORDINARY.json')['rows'];root=BASE/f'R{a.rotation}'/a.scope;raw=np.load(B8/'analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');begin=time.monotonic();count=0
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scorer,concurrent.futures.ThreadPoolExecutor(1) as writer:
  pending=[]
  def commit(i,plans,shifts,future):
   values=np.array(raw[i],copy=True);feedback=future.result(timeout=1800)
   for k in range(1,9):
    for n in range(5):values[k,n]=[feedback[(k-1)*5+n]['score'][f] for f in FIELDS]
   assert np.isfinite(values).all();folder=root/f'cases/{i:06d}';artifact=npz(folder/'OUTPUTS.npz',trajectories=plans,components=values,delta=shifts);atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_RANDOM_ORIENTATION_CASE',time=stamp(),index=i,rotation=a.rotation,arrays=artifact,lambda_fixed=manifest['lambda_fixed'],selection=manifest['selection']),True)
  for i in ids:
   if (root/f'cases/{i:06d}/COMPLETE.json').exists():count+=1;continue
   e={k:v.cuda() for k,v in data.batch([i]).items()};shifts=rotate(e['delta']*manifest['lambda_fixed'],original,random);plans=np.array(data.plans[i],copy=True);row=dict(ordinary[i]);metric=row['metric_cache'];legacy='/mnt/sjc_workspace/ReCogDrive/'
   if metric.startswith(legacy):metric=str(W/metric[len(legacy):])
   with torch.no_grad():
    for k in range(1,9):
     z=e['z']+e['mask'].float()[...,None]*shifts[:,k,None]
     for n in range(5):plans[k,n]=sample_chain(head,z,e['aux'],row['token'],noise=n)[1].cpu().numpy()
   job=dict(token=row['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=[dict(arm=str(k),seed_index=n,trajectory=plans[k,n].tolist()) for k in range(1,9) for n in range(5)]);pending.append(writer.submit(commit,i,plans,shifts[0].cpu().numpy(),scorer.submit(score,job)))
   if len(pending)>=2:pending.pop(0).result()
   count+=1
   if count%5==0:atomic(root/f'workers/rank{a.rank:03d}/LIVE.json',dict(time=stamp(),done=count,total=len(ids),seconds=time.monotonic()-begin))
  for f in pending:f.result()
 atomic(root/f'workers/rank{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_RANDOM_ORIENTATION_RANK',time=stamp(),scenes=len(ids),rank=a.rank,world=a.world),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;root=BASE/f'R{a.rotation}'/a.scope/f'pools/{a.pool:02d}';root.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  rank=a.pool*64+j;log=(root/f'rank{rank:03d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--rotation',str(a.rotation),'--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,rank))
 errors=[]
 for p,log,rank in children:
  rc=p.wait();log.close()
  if rc:errors.append(dict(rank=rank,returncode=rc))
 assert not errors,errors
 atomic(root/'COMPLETE.json',dict(status='COMPLETE_B13_RANDOM_ORIENTATION_POOL',time=stamp(),rotation=a.rotation,pool=a.pool,scope=a.scope),True)
def gate():
 check_code();import numpy as np
 manifest=read(BASE/'CASES.json')
 for i in manifest['engineering_panel']:
  d=read(BASE/f'R0/real16/cases/{i:06d}/COMPLETE.json');z=np.load(d['arrays']['path']);assert z['trajectories'].shape==(9,5,8,3) and z['components'].shape==(9,5,7) and np.isfinite(z['components']).all()
 atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_RANDOM_SPACE_REAL16',time=stamp(),scenes=64,same_amplitude_asserted_each_case=True),True)
def accept():
 check_code();import numpy as np
 manifest=read(BASE/'CASES.json');meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');selection=read(manifest['selection']['path']);model=next(m for m in selection['models'] if m['dose']==selection['chosen_dose']);cfg=read(model['config']['path']);original=np.load(cfg.get('components_path',str(W/'1028-drivor_trajectory_selection_batch8/analysis/true_feedback/D_C8_original/COMPONENTS.npy')),mmap_mode='r');rows=[]
 for rotation in range(3):
  ids=np.array(manifest['indices']);values=[]
  for i in ids:
   d=read(BASE/f'R{rotation}/formal/cases/{i:06d}/COMPLETE.json');assert d['selection']==manifest['selection'];values.append(np.load(d['arrays']['path'])['components'])
  values=np.stack(values);artifact=npz(BASE/f'R{rotation}/RESULTS.npz',indices=ids,components=values)
  for pop in ['TUNE','TEST']:
   take=np.isin(ids,meta['indices'][pop]);r=values[take,...,0].mean(2)*100;baseline=original[ids[take],:,:,0].mean(2)*100;assert np.max(abs(r[:,0]-baseline[:,0]))<1e-10
   rows.append(dict(rotation=rotation,population=pop,scenes=int(take.sum()),Base_PDMS=float(r[:,0].mean()),matched_original_Oracle=float(baseline.max(1).mean()),random_space_Oracle=float(r.max(1).mean()),random_uniform_expert_change=float((r[:,1:].mean(1)-r[:,0]).mean()),original_uniform_expert_change=float((baseline[:,1:].mean(1)-baseline[:,0]).mean()),artifact=artifact))
 atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_RANDOM_ORIENTATION_BEHAVIOR',time=stamp(),rows=rows,claim=manifest['claim'],no_ordinary_routing_gain_claim=True),True);print('B13_SPACE_ORIENTATION_ACCEPTED',rows,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','accept']);p.add_argument('--rotation',type=int,default=0);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=256);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':gate,'accept':accept}[a.action]()
