"""Replay IL's complete TEST EC and two-stage aggregation via stock official helpers."""
from nv2_il_common import *
import pickle

def main():
 setup('IL_independent_official_aggregation_replay');check_code();import numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,create_scene_aggregators as single,compute_final_scores
 from navsim.planning.script.run_pdm_score import create_scene_aggregators as pcl,calculate_individual_mapping_scores
 checks=[]
 for pop in ['TEST','NAVHARD']:
  cases=population_cases(pop);records=[]
  for case in cases:
   d=read(IL/'scores'/pop/case['token']/'COMPLETE.json');assert sha(d['raw']['path'])==d['raw']['sha256'];records+=retry(lambda:pickle.load(open(d['raw']['path'],'rb')))
  raw=pd.DataFrame(records);mapping={(a,b):[tuple(p) for p in pairs] for a,b,pairs in read(ROOT/'resources/NAVHARD_CASES.json')['mapping']}
  for noise in range(5):
   f=raw[raw['noise']==noise].copy();final=compute_final_scores(single(infer_start_adjacent_mapping(f),f,sampling()) if pop=='TEST' else pcl(mapping,f,sampling())).sort_values('token');prior=pd.read_csv(IL/f'summary/{pop}/IL_BASE_S{noise}.csv',float_precision='round_trip').sort_values('token');assert np.array_equal(final['token'],prior['token']);assert np.array_equal(final['two_frame_extended_comfort'].fillna(-1).to_numpy(),prior['two_frame_extended_comfort'].fillna(-1).to_numpy());error=float(abs(final['score'].to_numpy()-prior['score'].to_numpy()).max());assert error<1e-12
   if pop=='NAVHARD':
    werror=float(abs(final['weight'].to_numpy()-prior['weight'].to_numpy()).max());assert werror<1e-10;value=float(calculate_individual_mapping_scores(final[['token','weight','score']],mapping)[0]['score']*100)
   else:werror=0.;value=float(final['score'].mean()*100)
   expected=read(IL/f'summary/{pop}/COMPLETE.json')['rows'][noise]['ePDMS'];assert abs(value-expected)<1e-9;checks.append(dict(population=pop,noise=noise,scenes=len(final),score_max_error=error,EC_exact=True,weight_max_error=werror,ePDMS=value));print('IL_OFFICIAL_REPLAY_NOISE_PASS',pop,noise,flush=True)
 atomic(IL/'resources/OFFICIAL_AGGREGATION_REPLAY.json',dict(status='PASS_NV2_IL_FULL_TEST_AND_PCL_OFFICIAL_AGGREGATION_REPLAY',time=stamp(),checks=checks,stock_official_sequential_EC=True,all_raw_score_receipts_verified=True,not_new_inference_or_experiment=True),True)

if __name__=='__main__':main()
