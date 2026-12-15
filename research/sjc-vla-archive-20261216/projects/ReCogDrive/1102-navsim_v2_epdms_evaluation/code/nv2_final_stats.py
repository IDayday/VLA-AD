"""Paired session uncertainty from accepted outputs; no model or metric changes."""
from nv2_common import *


def main():
 setup('accepted_output_statistics');check_code()
 import numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score import calculate_individual_mapping_scores
 assert read(ROOT/'main_no_cem/ACCEPTANCE.json')['status']=='PASS_NV2_NON_CEM_PRIMARY_FULL_SINGLE_AND_TWO_STAGE'
 assert read(ROOT/'oracle_two/ACCEPTANCE.json')['status']=='PASS_NV2_TWO_OLD_LIBRARIES_FULL_ORACLE'
 meta=read(ROOT/'resources/DATA.json');hard=read(ROOT/'resources/NAVHARD_CASES.json');cases={c['token']:c for c in hard['cases']}
 fields=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','time_to_collision_within_bound','ego_progress','lane_keeping','history_comfort','two_frame_extended_comfort']
 rows=[];sources=[]
 def frame(p):
  sources.append(ref(p));return pd.read_csv(p,float_precision='round_trip').sort_values('token').reset_index(drop=True)
 def uncertainty(delta,sessions,seed):
  names,inverse=np.unique(sessions,return_inverse=True);counts=np.bincount(inverse);sums=np.bincount(inverse,weights=delta)
  rng=np.random.default_rng(seed);boot=rng.multinomial(len(names),np.full(len(names),1/len(names)),4000);values=(boot@sums)/(boot@counts)
  return dict(collection_sessions=len(names),session_bootstrap_95CI=np.quantile(values,[.025,.975]).tolist(),replicates=4000,seed=seed)
 for pi,pop in enumerate(['TEST','TRAIN','TUNE','NAVHARD']):
  base_root=ROOT/'summary'/('NAVHARD_TWO_STAGE' if pop=='NAVHARD' else pop)
  baseline=[frame(base_root/f'BASE_S{noise}.csv') for noise in range(5)]
  for mi,(model,folder,mode) in enumerate([('NON_CEM_PRIMARY',ROOT/'main_no_cem/summary'/pop,'MAIN_FRONT'),('CEM_SUPPLEMENT',base_root,'BEST_FRONT')]):
   current=[frame(folder/f'{mode}_S{noise}.csv') for noise in range(5)]
   for b,m in zip(baseline,current):assert b['token'].tolist()==m['token'].tolist() and b['token'].is_unique
   metrics={label:{key:float(np.nanmean(np.concatenate([f[key].to_numpy() for f in ff]))) for key in fields} for label,ff in [('BASE',baseline),('MODEL',current)]}
   if pop=='NAVHARD':
    bv=[];mv=[];sessions=[]
    for now,previous,pairs in hard['mapping']:
     mapping={(now,previous):[tuple(p) for p in pairs]};tokens={now,previous,*[t for pair in pairs for t in pair]}
     values=[]
     for ff in [baseline,current]:
      values.append(np.mean([float(calculate_individual_mapping_scores(f.loc[f['token'].isin(tokens),['token','weight','score']],mapping)[0]['score'])*100 for f in ff]))
     bv.append(values[0]);mv.append(values[1]);sessions.append('_'.join(cases[now]['log_name'].split('_')[:-2]))
    b=np.array(bv);m=np.array(mv);units='official two-stage groups';scenes=5912
   else:
    b=100*np.mean([f['score'].to_numpy() for f in baseline],axis=0);m=100*np.mean([f['score'].to_numpy() for f in current],axis=0)
    sessions=np.asarray(meta['sessions'])[baseline[0]['index'].to_numpy(dtype=int)];scenes=len(b);units='scenes'
   expected=read(folder/'COMPLETE.json')['mean5'];assert abs(b.mean()-expected['BASE'])<1e-9 and abs(m.mean()-expected[mode])<1e-9
   delta=m-b;record=dict(population=pop,model=model,scenes=scenes,aggregation_units=len(b),unit=units,Base=float(b.mean()),model_score=float(m.mean()),delta=float(delta.mean()),**uncertainty(delta,np.asarray(sessions),110229+10*pi+mi),metrics=metrics)
   rows.append(record)
 atomic(ROOT/'resources/FINAL_STATISTICS.json',dict(status='PASS_NV2_PAIRED_ACCEPTED_OUTPUT_STATISTICS',time=stamp(),rows=rows,sources=sources,interval_scope='collection-session resampling conditional on fixed trained models, fixed S0-S4, and historical reused populations; no training-seed uncertainty',no_new_inference_or_scoring=True),True)
 print('ACCEPTED_OUTPUT_STATISTICS',[(r['population'],r['model'],r['delta'],r['session_bootstrap_95CI']) for r in rows],flush=True)


if __name__=='__main__':main()
