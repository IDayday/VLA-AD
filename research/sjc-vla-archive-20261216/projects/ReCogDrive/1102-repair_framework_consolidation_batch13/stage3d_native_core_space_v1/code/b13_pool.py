from b13_common import *
import argparse
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=RUN/f'pool/{a.scope}/{a.pool:02d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 running=[];complete=[];failed=[]
 for j,device in enumerate(devices):
  rank=a.pool*16+j;action='smoke' if a.scope=='real16' else 'worker';command=[sys.executable,'-u','-B',str(Path(__file__).parent/'b13_pair_worker.py'),action,'--scope',a.scope,'--rank',str(rank),'--world',str(a.world)];log=(out/f'rank{rank:03d}.log').open('x');child=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);running.append((rank,child,log));time.sleep(.1)
 while running:
  remain=[]
  for rank,child,log in running:
   code=child.poll()
   if code is None:remain.append((rank,child,log))
   else:log.close();(complete if code==0 else failed).append(dict(rank=rank,code=code))
  running=remain;atomic(out/'LIVE.json',dict(time=stamp(),complete=complete,failed=failed,running=[r for r,_,_ in running]));time.sleep(2)
 assert not failed,failed
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_IL_GPU_POOL',time=stamp(),scope=a.scope,pool=a.pool,complete=complete),True)
def gate():
 check_code();rows=[]
 for rank in range(16):
  d=read(RUN/f'engineering/real16/rank{rank:03d}/COMPLETE.json');assert d['status']=='PASS_B13_IL_GRADIENT_SMOKE' and d['native_error']<2e-4 and d['gradient']>0;rows.append(d)
 atomic(RUN/'engineering/REAL16_GATE.json',dict(status='PASS_B13_IL_REAL16',time=stamp(),rows=rows),True)
def audit_pilot():
 check_code();import numpy as np
 cases=read(RUN/'pairs/CASES.json')['pilot_cases'];rows=[]
 for case in cases:
  done=RUN/'pairs/cases'/case['token']/'COMPLETE.json';d=read(done);assert d['status']=='COMPLETE_B13_IL_V2_PAIRED_CASE' and d['global_index']==case['global_index'];assert len(d['caps'])==3
  for r in d['caps']:
   assert sha(r['path'])==r['sha256'];cap=read(r['path']);assert cap['base_native_error']<2e-4 and cap['relative_edit']<=cap['cap']+1e-7 and len(cap['gradients'])==24 and np.isfinite(cap['gradients']).all()
   for key in ['artifact','selected_artifact']:assert sha(cap[key]['path'])==cap[key]['sha256']
   z=np.load(cap['selected_artifact']['path']);assert z['trajectories'].shape==(5,8,3) and np.isfinite(z['trajectories']).all()
  rows.append(d)
 atomic(RUN/'pairs/PILOT_ACCEPTANCE.json',dict(status='PASS_B13_IL_OPTIMIZATION_PILOT',time=stamp(),scenes=len(rows),high_quality_S0=sum(r['high_quality_S0'] for r in rows),all_three_caps_and_five_transfer_trajectories_saved=True,transfer_scoring_pending=True,rows=rows),True)
 print('B13_PILOT_ACCEPTED',len(rows),sum(r['high_quality_S0'] for r in rows),flush=True)
def gate_single():
 check_code();import numpy as np
 case=read(RUN/'pairs/CASES.json')['cases'][0];d=read(RUN/'pairs/cases'/case['token']/'COMPLETE.json');assert d['status']=='COMPLETE_B13_IL_V2_PAIRED_CASE' and len(d['caps'])==3
 for r in d['caps']:
  c=read(r['path']);assert c['selected']['selection_objective']>=c['scores'][0]['selection_objective']-1e-10;assert c['relative_edit']<=c['cap']+1e-7 and c['base_native_error']<2e-4;assert np.isfinite(c['gradients']).all()
 atomic(RUN/'engineering/SINGLE_SCORE_GATE.json',dict(status='PASS_B13_IL_SINGLE_SCORE_GATE',time=stamp(),case=d,real_TRAIN_failure=case['baseline_ePDMS_S0']),True)
def audit_full():
 check_code();import numpy as np
 cases=read(RUN/'pairs/CASES.json')['cases'];assert len({c['token'] for c in cases})==len(cases);rows=[]
 for case in cases:
  folder=RUN/'pairs/cases'/case['token'];d=read(folder/'COMPLETE.json');assert d['global_index']==case['global_index'] and d['status']=='COMPLETE_B13_IL_V2_PAIRED_CASE';t=read(folder/'TRANSFER.json');assert t['status']=='COMPLETE_B13_IL_PAIRED_TRANSFER' and t['S0_selection_unchanged'] and len(t['scores'])==5
  for r in d['caps']:
   assert sha(r['path'])==r['sha256'];c=read(r['path']);assert c['relative_edit']<=c['cap']+1e-7 and c['base_native_error']<2e-4 and len(c['gradients'])==24 and np.isfinite(c['gradients']).all();assert c['selected']['selection_objective']>=c['scores'][0]['selection_objective']-1e-10
   for key in ['artifact','selected_artifact']:assert sha(c[key]['path'])==c[key]['sha256']
   a=np.load(c['artifact']['path']);s=np.load(c['selected_artifact']['path']);assert np.array_equal(a['trajectories'][c['selected_index']],s['trajectories'][0]);assert s['trajectories'].shape==(5,8,3) and np.isfinite(s['trajectories']).all()
  rows.append(dict(token=case['token'],index=case['global_index'],S0_high=d['high_quality_S0'],mean5_conditional=t['conditional_ePDMS_mean5'],mean5_marginal=t['marginal_mean5'],source=ref(folder/'COMPLETE.json'),transfer=ref(folder/'TRANSFER.json')))
 atomic(RUN/'pairs/FULL_ACCEPTANCE.json',dict(status='PASS_B13_IL_FULL_INITIAL_PAIRING',time=stamp(),scenes=len(rows),high_quality_S0=sum(r['S0_high'] for r in rows),rows=rows,all_TRAIN_only=True,all_caps_and_five_noise_transfer_scored=True,conditional_independent_replacements_not_joint_Oracle=True),True);print('B13_FULL_PAIRING_ACCEPTED',len(rows),sum(r['S0_high'] for r in rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['pool','gate','audit_pilot','gate_single','audit_full']);p.add_argument('--scope',default='real16');p.add_argument('--pool',type=int,default=0);p.add_argument('--world',type=int,default=16);a=p.parse_args();{'pool':lambda:pool(a),'gate':gate,'audit_pilot':audit_pilot,'gate_single':gate_single,'audit_full':audit_full}[a.action]()
