"""Session-held paired-teacher compression before accepting shared IL/v2 experts."""
from b13_common import *
import argparse,pickle,concurrent.futures,multiprocessing
FIT=RUN/'expert_fitting/v2';BASE=RUN/'projection_retention/v1';ARMS=['P32','P48','P64','P48_norm_matched']
def prepare():
 environment('IL_projection_prepare','v2');check_code();import numpy as np
 from b13_expert_fit import modules
 geo,_=modules();pack=read(FIT/'PAIRS.json');z=np.load(pack['artifact']['path']);folds=[];which=np.full(len(pack['rows']),-1,np.int64)
 for k in range(5):
  fit=pickle.loads(Path(read(FIT/f'fold{k}/COMPLETE.json')['artifact']['path']).read_bytes());take=fit['fit_indices'];held=fit['held_indices'];assert (which[held]<0).all();which[held]=k;f=z['base'][take];s=z['teacher'][take];rms=np.sqrt(np.square(z['delta'][take]).mean(1));space=geo.fit_space(f,s,rms,'D','valid_shared384',64);B=space['basis'];assert space['status']=='VALID_SPACE';error=float(np.max(abs(B[:,:48]@B[:,:48].T-fit['basis']@fit['basis'].T)));assert error<1e-8;folds.append(B)
 assert (which>=0).all();artifact=npz(BASE/'SPACES.npz',basis=np.stack(folds),fold=which);atomic(BASE/'CASES.json',dict(status='READY_B13_IL_HELD_TEACHER_PROJECTION',time=stamp(),pack=ref(FIT/'PAIRS.json'),spaces=artifact,arms=ARMS,scenes=len(pack['rows']),fit_rule='Each scene uses basis fitted without its session; original per-scene state only provides counterfactual target',conditional_not_joint_policy=True),True)
def worker(a):
 environment(f'IL_projection/{a.scope}/{a.rank}');check_code();import torch,numpy as np
 from b13_il_model import Model
 from b13_v2_metric import initialize,score
 torch.set_num_threads(1);model=Model();manifest=read(BASE/'CASES.json');pack=read(manifest['pack']['path']);spaces=np.load(manifest['spaces']['path']);pairs=np.load(pack['artifact']['path']);ids=np.arange(len(pack['rows']));ids=ids[:1] if a.scope=='DSW' else ids[:64] if a.scope=='real16' else ids;ids=ids[a.rank::a.world];root=BASE/a.scope;begin=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as scoring:
  for j,p in enumerate(ids):
   case=pack['rows'][int(p)];folder=root/'cases'/case['token']
   if (folder/'COMPLETE.json').exists():continue
   source=read(pack['sources'][int(p)]['path']);cap=read(source['best']['path']);state=np.load(cap['selected_artifact']['path']);model.prepare(case);B=spaces['basis'][int(spaces['fold'][int(p)])];delta=state['effective_delta'].astype(np.float64);records=[];norms=[]
   with torch.no_grad():
    original,_=model.edit(torch.tensor(state['request_delta'],device='cuda'),cap['cap']);plan=model.predict(original,case['token'],0);assert np.array_equal(plan.cpu().numpy(),state['trajectories'][0])
    for arm,dim,matched in [('P32',32,False),('P48',48,False),('P64',64,False),('P48_norm_matched',48,True)]:
     d=(delta@B[:,:dim])@B[:,:dim].T
     if matched:d*=np.linalg.norm(delta)/max(float(np.linalg.norm(d)),1e-20)
     changed,stat=model.edit(torch.tensor(d,device='cuda',dtype=torch.float32),cap['cap']);norms.append(dict(arm=arm,retained_delta_norm=float(np.linalg.norm(d)/np.linalg.norm(delta)),relative_edit=stat['relative_edit']));assert stat['relative_edit']<=cap['cap']+1e-7
     for n in range(5):records.append(dict(arm=arm,noise=n,trajectory=model.predict(changed,case['token'],n).cpu().numpy()))
   result=scoring.submit(score,dict(case=case,records=records)).result(timeout=1800);source_transfer=read(Path(pack['sources'][int(p)]['path']).parent/'TRANSFER.json');atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_PROJECTION_CASE',time=stamp(),token=case['token'],index=case['global_index'],fold=int(spaces['fold'][int(p)]),scores=result,norms=norms,full_teacher_transfer=source_transfer,source=pack['sources'][int(p)],privileged=True),True)
   atomic(root/f'workers/rank{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(ids),seconds=time.monotonic()-begin))
 atomic(root/f'workers/rank{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_IL_PROJECTION_RANK',time=stamp(),scenes=len(ids)),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;root=BASE/a.scope/f'pools/{a.pool:02d}';root.mkdir(parents=True,exist_ok=True);children=[]
 for j in range(64):
  rank=a.pool*64+j;log=(root/f'rank{rank:03d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,rank))
 errors=[]
 for p,log,j in children:
  rc=p.wait();log.close()
  if rc:errors.append(dict(rank=j,returncode=rc))
 assert not errors,errors
 atomic(root/'COMPLETE.json',dict(status='COMPLETE_B13_IL_PROJECTION_POOL',time=stamp(),pool=a.pool,scope=a.scope),True)
def gate():
 check_code();pack=read(read(BASE/'CASES.json')['pack']['path'])
 for case in pack['rows'][:64]:assert len(read(BASE/'real16/cases'/case['token']/'COMPLETE.json')['scores'])==20
 atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_IL_PROJECTION_REAL16',time=stamp(),scenes=64,dimensions=[32,48,64],native_S0_full_teacher_replayed=True),True)
def accept():
 check_code();import numpy as np
 pack=read(read(BASE/'CASES.json')['pack']['path']);baseline=[];full=[];values={arm:[] for arm in ARMS};own={arm:[] for arm in ARMS};norms={arm:[] for arm in ARMS}
 for case in pack['rows']:
  d=read(BASE/'formal/cases'/case['token']/'COMPLETE.json');full.append(d['full_teacher_transfer']['marginal_mean5']);baseline.append(np.mean([s['baseline_ePDMS'] for s in d['full_teacher_transfer']['scores']]))
  for arm in ARMS:
   scores=[r for r in d['scores'] if r['arm']==arm];assert len(scores)==5;values[arm].append(np.mean([r['population_marginal_scaled'] for r in scores]));own[arm].append(np.mean([r['conditional_ePDMS'] for r in scores]));norms[arm].append(next(r['retained_delta_norm'] for r in d['norms'] if r['arm']==arm))
 rows=[dict(arm=arm,scenes=len(full),full_teacher_marginal_mean=float(np.mean(full)),projected_marginal_mean=float(np.mean(values[arm])),conditional_marginal_retention=float(np.sum(values[arm])/np.sum(full)),conditional_own_ePDMS_mean=float(np.mean(own[arm])),positive_marginal_fraction=float((np.array(values[arm])>0).mean()),delta_norm_retention_mean=float(np.mean(norms[arm]))) for arm in ARMS]
 atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_IL_SESSION_HELD_TEACHER_PROJECTION',time=stamp(),rows=rows,qualification_population='2386 S0-high conditional teacher states',not_ordinary_or_joint_Oracle=True),True);print('IL_PROJECTION_ACCEPTED',rows,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','accept']);p.add_argument('--scope',default='formal');p.add_argument('--pool',type=int,default=0);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=256);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':gate,'accept':accept}[a.action]()
