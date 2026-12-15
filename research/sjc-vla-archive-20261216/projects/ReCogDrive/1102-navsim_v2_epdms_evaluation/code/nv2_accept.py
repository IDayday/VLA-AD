"""Independent complete-coverage, score-composition and two-stage aggregation audit."""
from nv2_common import *
def formula(frame):
 import numpy as np
 nc=frame['no_at_fault_collisions'].to_numpy();dac=frame['drivable_area_compliance'].to_numpy();ddc=frame['driving_direction_compliance'].to_numpy();tlc=frame['traffic_light_compliance'].to_numpy();ec=frame['two_frame_extended_comfort'].to_numpy();has=np.isfinite(ec)
 weighted=5*frame['time_to_collision_within_bound'].to_numpy()+5*frame['ego_progress'].to_numpy()+2*frame['lane_keeping'].to_numpy()+2*frame['history_comfort'].to_numpy()+2*np.where(has,ec,0)
 return nc*dac*ddc*tlc*weighted/(14+2*has)
def bootstrap(delta,sessions,seed):
 import numpy as np
 names=np.unique(sessions);count=np.array([(sessions==s).sum() for s in names]);sums=np.array([delta[sessions==s].sum() for s in names]);draws=np.random.default_rng(seed).multinomial(len(names),np.full(len(names),1/len(names)),4000);values=(draws@sums)/(draws@count);return np.quantile(values,[.025,.975]).tolist()
def main():
 setup('independent_acceptance');check_code();import numpy as np,pandas as pd
 model=read(ROOT/'resources/MODEL.json');assert sha(model['weights']['path'])==model['weights']['sha256'] and sha(model['library_config']['path'])==model['library_config']['sha256']
 for path,digest in read(ROOT/'resources/SOURCE.json')['files'].items():assert sha(V2/path)==digest,path
 protocol=read(ROOT/'resources/RAW_PROTOCOL.json')
 for spec in protocol['models']:
  for key in ['config','weights','head_weights']:assert sha(spec[key]['path'])==spec[key]['sha256'],key
 meta=read(ROOT/'resources/DATA.json');choice=np.load(ROOT/'choices/formal/SCORES.npz');assert np.array_equal(choice['scores'].argmax(1),choice['choice']);rows=[];checked=0
 for pop in ['TEST','TRAIN','TUNE']:
  d=read(ROOT/f'summary/{pop}/COMPLETE.json');ids=np.sort(meta['indices'][pop]);z=np.load(d['result']['path']);assert np.array_equal(z['indices'],ids) and z['ePDMS'].shape==(2,5,len(ids));maxerr=0.;metrics={}
  for mode in ['BASE','BEST_FRONT']:
   tables=[]
   for noise in range(5):
    f=pd.read_csv(ROOT/f'summary/{pop}/{mode}_S{noise}.csv',float_precision='round_trip');assert np.array_equal(f['index'],ids) and f['token'].nunique()==len(ids) and f['valid'].all();expected=np.zeros(len(ids),np.int64) if mode=='BASE' else choice['choice'][ids];assert np.array_equal(f['choice'],expected);recomputed=formula(f);err=float(abs(recomputed-f['score']).max());assert err<1e-12;maxerr=max(maxerr,err);j=['BASE','BEST_FRONT'].index(mode);assert np.allclose(f['score'].to_numpy()*100,z['ePDMS'][j,noise],atol=1e-11,rtol=0);tables.append(f);checked+=len(ids)
   fields=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','time_to_collision_within_bound','ego_progress','lane_keeping','history_comfort','two_frame_extended_comfort'];metrics[mode]={k:float(np.nanmean(np.concatenate([f[k].to_numpy() for f in tables]))) for k in fields};metrics[mode]['EC_available']=int(tables[0]['two_frame_extended_comfort'].notna().sum())
  delta=z['ePDMS'][1].mean(0)-z['ePDMS'][0].mean(0);sessions=np.asarray(meta['sessions'])[ids];rows.append(dict(population=pop,scenes=len(ids),Base=float(z['ePDMS'][0].mean()),Best_front=float(z['ePDMS'][1].mean()),delta=float(delta.mean()),paired_session_bootstrap_95CI=bootstrap(delta,sessions,20261102),formula_max_error=maxerr,metrics=metrics))
 from navsim.planning.script.run_pdm_score import calculate_individual_mapping_scores
 mapping=read(ROOT/'resources/NAVHARD_CASES.json');expected_tokens={c['token'] for c in mapping['cases']};two=read(ROOT/'summary/NAVHARD_TWO_STAGE/COMPLETE.json');checks=[];group_scores={}
 for r in two['rows']:
  f=pd.read_csv(r['CSV']['path'],float_precision='round_trip');assert set(f['token'])==expected_tokens and len(f)==len(expected_tokens) and f['valid'].all();err=float(abs(formula(f)-f['score']).max());assert err<1e-12;indexed=f.set_index('token');totals=[]
  for a,b,pairs in mapping['mapping']:
   values=[]
   for first,position in [(a,0),(b,1)]:
    tokens=[p[position] for p in pairs];w=indexed.loc[tokens,'weight'].to_numpy();assert abs(w.sum()-1)<1e-12 and np.all(w>=0)
    end=indexed.loc[first,['endpoint_x','endpoint_y']].to_numpy(dtype='float64');starts=indexed.loc[tokens,['start_point_x','start_point_y']].to_numpy(dtype='float64');expected_weights=np.exp(-np.square(starts-end).sum(1)/.2);expected_weights=np.full(len(tokens),1/len(tokens)) if np.isclose(expected_weights.sum(),0.) else expected_weights/expected_weights.sum();assert np.max(abs(expected_weights-w))<1e-10
    second=float(w@indexed.loc[tokens,'score'].to_numpy());values.append(float(indexed.loc[first,'score'])*second)
   totals.append(sum(values)/2)
  independent=float(np.mean(totals)*100);assert abs(independent-r['ePDMS'])<1e-10;checks.append(dict(mode=r['mode'],noise=r['noise'],ePDMS=independent,formula_error=err,PCL_groups=len(totals)));group_scores[(r['mode'],r['noise'])]=np.array(totals)*100;checked+=len(f)
 # Checkpoint was selected by old PDMS before this task, not by ePDMS.
 old=np.load(B12/'stage2/state_prototypes/matched/cache/truth.npy',mmap_mode='r');lib=read(B12/'stage2/state_prototypes/matched/cache/COMPLETE.json')['libraries'].index(model['library']);ids=np.sort(meta['indices']['TEST']);v1=float(old[ids,lib,choice['choice'][ids]].mean());assert abs(v1-model['v1_TEST_PDMS'])<1e-9
 atomic(ROOT/'ACCEPTANCE.json',dict(status='PASS_NV2_FULL_SINGLE_AND_TWO_STAGE_EPDMS',time=stamp(),single_stage=rows,two_stage=two,two_stage_independent_checks=checks,checked_scene_noise_endpoints=checked,current_model_v1_TEST_PDMS=v1,weights_and_library_unchanged=True,fixed_choice_across_S0_S4=True,new_metric_used_only_for_evaluation=True,no_retraining_or_new_model_selection=True,CSV_float_round_trip=True,strict_original_tolerances_preserved=True,not_batch12_or13=True),True);print('NAVSIM_V2_FULL_ACCEPTED',[(r['population'],r['Base'],r['Best_front']) for r in rows],two['mean5'],flush=True)
if __name__=='__main__':main()
