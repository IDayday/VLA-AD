"""Replay selected IL policy through untouched official aggregation, without inference."""
from b13_common import *
import argparse, concurrent.futures

DEST = RUN / 'workflow/official_aggregation_replay'

def selected_records(K, dose, ids, choices, workers=16):
 import numpy as np
 from navsim.common.enums import SceneFrameType
 from b13_il_feedback import root, DOSES
 cases = read(RUN/'full_feedback/v1/CASES.json')['cases']; level = DOSES.index(dose)
 def load(j):
  case = cases[int(ids[j])]; folder = root(K, 'formal')/'cases'/case['token']
  receipt = read(folder/'COMPLETE.json'); path = receipt['arrays']['path']
  assert sha(path) == receipt['arrays']['sha256']
  with np.load(path, allow_pickle=False) as z:
   k = int(choices[j]); values = dict(states=z['states'][level,k].copy(), metrics=z['weighted_metrics'][level,k].copy(), weights=z['weighted_weights'][level,k].copy(), product=z['multiplicative'][level,k].copy())
  assert values['states'].dtype == np.float64
  return j, [dict(token=case['token'], log_name=receipt['log_name'], start_time=receipt['start_time'], frame_type=SceneFrameType(int(receipt['frame_type'])), ego_simulated_states=values['states'][n], weighted_metrics=values['metrics'][n], weighted_metrics_array=values['weights'][n], multiplicative_metrics_prod=float(values['product'][n])) for n in range(5)]
 out=[None]*len(ids)
 with concurrent.futures.ThreadPoolExecutor(workers) as executor:
  pending={executor.submit(load,j) for j in range(min(workers*2,len(ids)))}; index=len(pending); done=0; logged=0
  while pending:
   ready,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
   for future in ready:
    pending.remove(future);j,records=future.result();out[j]=records;done+=1
    if index<len(ids):pending.add(executor.submit(load,index));index+=1
   if done//2000>logged or done==len(ids): logged=done//2000;print('OFFICIAL_REPLAY_LOADED',done,len(ids),flush=True)
 return out

def compare(K,dose,ids,choices,expected=None,output=None):
 import numpy as np,pandas as pd
 from nv2_common import sampling
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,create_scene_aggregators,compute_final_scores
 from b13_v2_policy_math import compose
 from b13_il_feedback import DOSES
 info=read(RUN/f'full_feedback/v1/K{K}/merged/v1/L{DOSES.index(dose)}/COMPLETE.json'); arrays=info['arrays']
 terms=np.load(arrays['terms'],mmap_mode='r');edge=np.load(arrays['edge'],mmap_mode='r');previous=np.load(info['previous']);lookup={int(i):j for j,i in enumerate(ids)};prev=np.array([lookup.get(int(previous[i]),-1) for i in ids]); reference=compose(terms[ids],edge[ids],prev,choices)
 if expected is not None:assert abs(reference-expected).max()<1e-10
 records=selected_records(K,dose,ids,choices);tokens=[r[0]['token'] for r in records];checks=[]
 for n in range(5):
  frame=pd.DataFrame([r[n] for r in records]);mapping=infer_start_adjacent_mapping(frame);expected_mapping={tokens[j]:tokens[p] for j,p in enumerate(prev) if p>=0};assert mapping==expected_mapping
  # Use the original public entry points, not our EC matrix or a replacement formula.
  result=compute_final_scores(create_scene_aggregators(mapping,frame,sampling())).set_index('token').loc[tokens].reset_index();actual=result['score'].to_numpy()*100
  error=float(abs(actual-reference[:,n]).max());assert error<1e-10,(n,error)
  ec=result['two_frame_extended_comfort'].to_numpy();expected_ec=np.array([np.nan if p<0 else edge[ids[j],n,choices[j],choices[p]] for j,p in enumerate(prev)])
  assert np.array_equal(ec,expected_ec,equal_nan=True)
  row=dict(noise=n,scenes=len(ids),adjacent_pairs=len(mapping),ePDMS=float(actual.mean()),maximum_score_error=error,EC_exact=True)
  if output is not None:
   output.mkdir(parents=True,exist_ok=True);path=output/f'S{n}.csv';assert not path.exists();result.to_csv(path,index=False);row['CSV']=ref(path)
  checks.append(row);print('OFFICIAL_SELECTED_POLICY_PASS',n,len(ids),error,flush=True)
 return checks

def main():
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['gate','full']);args=parser.parse_args();environment('IL_official_selected_policy/'+args.action,'v2');check_code();import numpy as np
 if args.action=='gate':
  # A deliberately mixed expert policy on a small real population; no extra scoring.
  prior=np.load(RUN/'full_feedback/v1/K10/merged/v1/previous.npy');test=read(NV/'resources/DATA.json')['indices']['TEST'];adjacent=[int(i) for i in test if prior[i]>=0][:32];assert len(adjacent)==32
  ids=np.array(sorted(set(adjacent+[int(prior[i]) for i in adjacent])));choice=np.arange(len(ids))%11;checks=compare(10,1.5,ids,choice)
  atomic(DEST/'DSW_GATE.json',dict(status='PASS_B13_IL_STOCK_POLICY_REPLAY_GATE',time=stamp(),checks=checks,not_new_inference=True),True);return
 chosen=read(RUN/'workflow/MAIN_SELECTION.json');cfg=read(chosen['representative_config']['path']);name=chosen['representative'];scorer=RUN/'workflow/scorers'/name/'formal';epoch=read(scorer/'SELECTION.json')['epoch'];rows=[]
 for pop in ['TEST','TUNE','TRAIN']:
  d=read(scorer/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json')
  with np.load(d['result']['path'],allow_pickle=False) as z: ids=z['indices'].copy();choice=z['choice'].copy();expected=z['selected_per_noise'].copy()
  assert np.array_equal(ids,np.array(read(NV/'resources/DATA.json')['indices'][pop]));checks=compare(cfg['K'],cfg['lambda_fixed'],ids,choice,expected,DEST/pop)
  value=float(np.mean([r['ePDMS'] for r in checks]));assert abs(value-d['ePDMS'])<1e-10;rows.append(dict(population=pop,ePDMS=value,checks=checks));atomic(DEST/f'{pop}/COMPLETE.json',dict(status='PASS_B13_IL_STOCK_POPULATION_REPLAY',time=stamp(),population=pop,ePDMS=value,checks=checks),True)
 atomic(DEST/'ACCEPTANCE.json',dict(status='PASS_B13_IL_FULL_SELECTED_POLICY_STOCK_OFFICIAL_REPLAY',time=stamp(),model=ref(RUN/'workflow/MAIN_SELECTION.json'),rows=rows,all_raw_array_receipts_verified=True,official_adjacency_mapping_exact=True,stock_EC_and_final_score=True,not_new_inference_or_Base_evaluation=True),True)

if __name__=='__main__':main()
