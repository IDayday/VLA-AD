from nv2_common import *
from nv2_oracle_common import ORACLE,bank_indices,FIELDS
import argparse
def adjacent():
 for job in read(ROOT/'resources/TEST_LOGS.json')['jobs']:
  ordered=sorted(job['rows'],key=lambda r:r['frame_index'])
  for past,now in zip(ordered,ordered[1:]):
   if now['frame_index']-past['frame_index']==1:return past,now
 raise AssertionError('No actual adjacent pair')

def record(meta,z,expert,noise):
 import numpy as np
 from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as I
 from nv2_oracle_math import endpoints
 c=z['components'][expert,noise];end=endpoints(z['trajectories'][expert:expert+1],meta['initial_pose'])[0,noise];weighted=np.zeros(len(I));weighted[I.PROGRESS]=c[5];weighted[I.TTC]=c[4];weighted[I.LANE_KEEPING]=c[6];weighted[I.HISTORY_COMFORT]=c[7]
 return dict(token=meta['token'],log_name=meta['log_name'],start_time=meta['start_time'],ego_simulated_states=z['states'][expert,noise],weighted_metrics=weighted,weighted_metrics_array=np.array([5,5,2,2,2.]),multiplicative_metrics_prod=c[:4].prod(),endpoint_x=end[0],endpoint_y=end[1],start_point_x=meta['initial_pose'][0],start_point_y=meta['initial_pose'][1],**{field:float(v) for field,v in zip(FIELDS,c)})

def real_math():
 setup('oracle_real_pair_gate');check_code();import numpy as np,pandas as pd,itertools
 from nv2_oracle_optimize import pack
 from nv2_oracle_math import paired_ec,pair_rewards,factors,solve_chain,selftest
 from navsim.planning.simulation.planner.pdm_planner.scoring.scene_aggregator import SceneAggregator
 from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
 past,now=adjacent();dp,zp=pack('TEST',past['token']);dn,zn=pack('TEST',now['token']);checks=[]
 for lib,select in bank_indices().items():
  ec=paired_ec(zn['states'][select],zp['states'][select],dn['start_time']-dp['start_time']);edge=pair_rewards(zn['components'][select],zp['components'][select],ec)[0];p,n=factors(zp['components'][select]);root=p*n/14;errors=[]
  for b,a,noise in itertools.product(range(9),range(9),range(5)):
   frame=pd.DataFrame([record(dp,zp,select[b],noise),record(dn,zn,select[a],noise)]).set_index('token');agg=SceneAggregator(dn['token'],dp['token'],frame,sampling());actual=agg._compute_two_frame_comfort(dn['token'],dp['token']);assert actual==ec[b,a,noise];frame['two_frame_extended_comfort']=np.nan;frame.loc[dn['token'],'two_frame_extended_comfort']=actual;score=compute_final_scores(frame.reset_index()).set_index('token').loc[dn['token'],'score'];errors.append(abs(score-edge[b,a,noise]))
  assert max(errors)<1e-12;choice,value,per_noise=solve_chain(root,[edge]);brute=max(float((root[b]+edge[b,a]).mean()) for b,a in itertools.product(range(9),repeat=2));assert abs(value-brute)<1e-12;checks.append(dict(library=lib,expert_pairs=81,noises=5,EC_exact=True,score_error=max(errors),exhaustive_chain_exact=True))
 if not (ORACLE/'resources/MATH_SELFTEST.json').exists():selftest()
 assert read(ORACLE/'resources/MATH_SELFTEST.json')['status']=='PASS_NV2_FIXED_NOISE_ORACLE_MATH_EXHAUSTIVE'
 atomic(ORACLE/'resources/REAL_MATH_GATE.json',dict(status='PASS_NV2_TWO_LIBRARY_REAL_PAIR_AND_ORACLE_MATH',time=stamp(),checks=checks,past=past['token'],now=now['token']),True);print('ORACLE_REAL_PAIR_GATE_PASS',checks,flush=True)

def gpu():
 setup('oracle_real16_gate');check_code();import numpy as np
 dsw=read(ORACLE/'resources/DSW_GENERATOR_GATE.json');assert dsw['status'].startswith('PASS_') and max(r['maximum_original_double_trajectory_error'] for r in dsw['known_checks'])==0
 rows=[]
 for rank in range(16):
  d=read(ORACLE/f'generator_workers/real16/rank{rank:03d}/COMPLETE.json');assert d['engineering_only'] and d['scenes']==1
  for token in d['tokens']:
   candidate=read(ORACLE/'navhard_candidates'/token/'COMPLETE.json');assert candidate['no_CEM'];assert sha(candidate['artifact']['path'])==candidate['artifact']['sha256'];z=np.load(candidate['artifact']['path']);base=np.load(ROOT/'navhard/predictions'/token/'TRAJECTORIES.npz')['base'];err=float(abs(z['trajectories'][0]-base).max());assert err<2e-4;assert z['trajectories'].shape==(17,5,8,3) and np.isfinite(z['trajectories']).all();assert sha(candidate['ordinary_interface']['path'])==candidate['ordinary_interface']['sha256'];rows.append(dict(token=token,Base_max_error=err,all17_finite=True))
 atomic(ORACLE/'resources/REAL_GPU_GATE.json',dict(status='PASS_NV2_TWO_LIBRARY_REAL16_GENERATOR',time=stamp(),rows=rows,no_CEM=True),True);print('ORACLE_REAL16_GATE_PASS',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['gpu','real_math']);a=p.parse_args();gpu() if a.action=='gpu' else real_math()
