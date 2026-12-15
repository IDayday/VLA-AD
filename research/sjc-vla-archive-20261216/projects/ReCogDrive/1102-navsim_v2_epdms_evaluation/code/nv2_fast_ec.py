"""Batch the unchanged official comfort helper; keep frame mapping and scores exact."""
from nv2_common import *
def aggregate(mapping,frame,proposal_sampling,batch_size=1024):
 import numpy as np,collections
 from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
 result=frame.copy();result['two_frame_extended_comfort']=np.nan;indexed=frame.set_index('token');positions={t:j for j,t in enumerate(result['token'])};groups=collections.defaultdict(list)
 for now,previous in mapping.items():
  gap=float(indexed.at[now,'start_time']-indexed.at[previous,'start_time']);assert 0<gap<.55;overlap=round(gap/proposal_sampling.interval_length);assert overlap>0;groups[overlap].append((now,previous))
 ec=result['two_frame_extended_comfort'].to_numpy(copy=True)
 for overlap,pairs in groups.items():
  for st in range(0,len(pairs),batch_size):
   chunk=pairs[st:st+batch_size];current=np.stack([indexed.at[a,'ego_simulated_states'][:-overlap] for a,b in chunk]);past=np.stack([indexed.at[b,'ego_simulated_states'][overlap:] for a,b in chunk]);times=np.arange(current.shape[1])*proposal_sampling.interval_length;value=ego_is_two_frame_extended_comfort(current,past,times).astype('float64')
   for (now,previous),v in zip(chunk,value):ec[positions[now]]=v
 result['two_frame_extended_comfort']=ec;return result.drop(columns=['ego_simulated_states'])

def validate():
 setup('fast_EC_full_TEST_validation');check_code();import pickle,numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
 records=[];ids=sorted(read(ROOT/'resources/DATA.json')['indices']['TEST']);begin=time.monotonic()
 for i in ids:
  d=read(ROOT/f'results/TEST/case{i:06d}/COMPLETE.json');records+=retry(lambda:pickle.load(open(d['raw']['path'],'rb')))
 df=pd.DataFrame(records);rows=[]
 for mode in ['BASE','BEST_FRONT']:
  for noise in range(5):
   raw=df[(df['mode']==mode)&(df['noise']==noise)].copy();mapping=infer_start_adjacent_mapping(raw);start=time.monotonic();actual=compute_final_scores(aggregate(mapping,raw,sampling())).sort_values('index');expected=pd.read_csv(ROOT/f'summary/TEST/{mode}_S{noise}.csv');assert np.array_equal(actual['index'],expected['index']);assert np.array_equal(actual['two_frame_extended_comfort'].fillna(-1).to_numpy(),expected['two_frame_extended_comfort'].fillna(-1).to_numpy());error=float(abs(actual['score'].to_numpy()-expected['score'].to_numpy()).max());assert error<1e-12;rows.append(dict(mode=mode,noise=noise,scenes=len(actual),mapped_pairs=len(mapping),seconds=time.monotonic()-start,EC_exact=True,score_error=error))
 atomic(ROOT/'resources/FAST_EC_GATE.json',dict(status='PASS_NV2_BATCHED_EC_FULL_TEST_PARITY',time=stamp(),rows=rows,total_seconds=time.monotonic()-begin,official_helper_unchanged=True),True);print('FAST_EC_FULL_TEST_PARITY_PASS',rows,flush=True)
if __name__=='__main__':validate()
