"""Exact arithmetic accounting of accepted ePDMS, not a causal metric ablation."""
from nv2_il_common import *

def main():
 setup('IL_score_accounting');check_code();import numpy as np,pandas as pd
 accepted=read(IL/'ACCEPTANCE.json');rows=[];terms=[('TTC','time_to_collision_within_bound',5),('EP','ego_progress',5),('LK','lane_keeping',2),('HC','history_comfort',2),('EC','two_frame_extended_comfort',2)]
 for population in accepted['populations']:
  pop=population['population']
  if pop=='NAVHARD':continue
  result={};checks=[]
  for name,root,prefix in [('IL',IL/f'summary/{pop}','IL_BASE'),('RL',ROOT/f'summary/{pop}','BASE')]:
   vv=[]
   for noise in range(5):
    f=pd.read_csv(root/f'{prefix}_S{noise}.csv',float_precision='round_trip');g=f[['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance']].prod(axis=1).to_numpy();den=14+2*f['two_frame_extended_comfort'].notna().to_numpy();v=np.column_stack([100*g*w*f[key].fillna(0).to_numpy()/den for label,key,w in terms]);assert np.max(abs(v.sum(1)-100*f['score'].to_numpy()))<1e-10;vv.append(v.mean(0))
   result[name]=np.mean(vv,axis=0)
  assert abs((result['IL']-result['RL']).sum()-population['delta'])<1e-9;rows.append(dict(population=pop,delta=population['delta'],terms=[dict(term=label,RL=float(result['RL'][j]),IL=float(result['IL'][j]),delta=float(result['IL'][j]-result['RL'][j])) for j,(label,key,w) in enumerate(terms)]))
 atomic(IL/'resources/SCORE_ACCOUNTING.json',dict(status='PASS_NV2_IL_RL_EXACT_ARITHMETIC_SCORE_ACCOUNTING',time=stamp(),rows=rows,scope='official score terms already include the policy-specific NC/DAC/DDC/TLC multiplier; differences add to actual score delta, not isolated causal effects',no_new_inference_or_metric_rule=True),True);print('IL_SCORE_ACCOUNTING_PASS',[(r['population'],r['delta'],r['terms'][-1]['delta']) for r in rows],flush=True)

if __name__=='__main__':main()
