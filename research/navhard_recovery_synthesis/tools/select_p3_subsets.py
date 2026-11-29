"""TRAIN-only matched edge/easy and random recovery subsets for a bounded pilot."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
CALIPERS=np.array([3.,.5,.08,2.,.5,1.,.5])
VARIABLES=['longitudinal_m','lateral_m','heading_rad','vx','vy','ax','ay']

def features(row):
 return np.array([row['offset_longitudinal_m'],row['offset_lateral_m'],row['offset_heading_rad'],*row['ego_velocity_acceleration']])

def main():
 output=ROOT/'data/manifests/p3_subsets_v1';output.mkdir(exist_ok=False)
 source=json.loads((ROOT/'operations/pdm_grid_full_20261124T1849/results/summary.json').read_text())
 assert source['status']=='passed' and source['coverage_scope']=='full438'
 rows=sorted([r for r in source['records'] if r['research_split']=='train'],key=lambda r:r['scene_id'])
 assert len(rows)==348
 edge=[r for r in rows if 0<r['fine_feasible_fraction']<=.6]
 easy=[r for r in rows if r['fine_feasible_fraction']>=.9]
 cost=np.full((len(edge),len(easy)),1e6)
 for i,a in enumerate(edge):
  for j,b in enumerate(easy):
   if a['map_name']!=b['map_name'] or a['driving_command']!=b['driving_command']:continue
   distance=np.abs(features(a)-features(b))/CALIPERS
   if (distance<=1).all():cost[i,j]=float(np.square(distance).mean())
 ii,jj=linear_sum_assignment(cost)
 pairs=[(edge[i],easy[j]) for i,j in zip(ii,jj) if cost[i,j]<1e5]
 assert len(pairs)>=24 and all(len({r['parent_session'] for r in group})>=12 for group in [[a for a,b in pairs],[b for a,b in pairs]])
 # One uniform random choice within each pair's severity/map/command support.
 # Cross-arm overlap is permitted; no repeated example within the random arm.
 # This is a matched-random control, not a globally uniform dataset sample.
 rng=np.random.default_rng(20261125);used=set();random_by_pair={};eligibility=[]
 for index in rng.permutation(len(pairs)):
  a,b=pairs[index];midpoint=(features(a)+features(b))/2
  candidates=[r for r in rows if r['scene_id'] not in used and r['map_name']==a['map_name']
              and r['driving_command']==a['driving_command'] and (np.abs(features(r)-midpoint)<=CALIPERS).all()]
  assert candidates,'No matched-random support; do not silently shrink or relax calipers'
  chosen=candidates[int(rng.integers(len(candidates)))];random_by_pair[int(index)]=chosen;used.add(chosen['scene_id'])
  eligibility.append({'pair_index':int(index),'eligible_count_before_draw':len(candidates),'chosen':chosen['scene_id']})
 groups={'edge':[a for a,b in pairs],'easy':[b for a,b in pairs],
         'matched_random':[random_by_pair[i] for i in range(len(pairs))]}
 train_std=np.stack([features(r) for r in rows]).std(axis=0)
 balance={};rows_by_id={r['scene_id']:r for r in rows}
 for name,selected in groups.items():
  ids=sorted(r['scene_id'] for r in selected);assert len(ids)==len(set(ids))==len(pairs)
  (output/(name+'.json')).write_text(json.dumps(ids,indent=2))
  balance[name]={'n':len(ids),'sessions':len({r['parent_session'] for r in selected}),
                 'mean_features':np.stack([features(r) for r in selected]).mean(0).tolist(),
                 'mean_fine_feasible_fraction':float(np.mean([r['fine_feasible_fraction'] for r in selected])),
                 'maps':{m:sum(r['map_name']==m for r in selected) for m in sorted({r['map_name'] for r in selected})}}
 differences={}
 for a,b in [('edge','easy'),('edge','matched_random'),('easy','matched_random')]:
  differences[a+'_minus_'+b]=(np.array(balance[a]['mean_features'])-np.array(balance[b]['mean_features']))/np.maximum(train_std,1e-8)
 report={'status':'frozen','n_per_arm':len(pairs),'pair_ids':[[a['scene_id'],b['scene_id']] for a,b in pairs],
         'balance':balance,'variables':VARIABLES,'calipers':CALIPERS.tolist(),
         'standardized_mean_differences':{k:v.tolist() for k,v in differences.items()},
         'random_draws':eligibility,'selection_seed':20261125,'training_seed':20261124,
         'arms':['recovery_edge_GS','recovery_easy_GS','recovery_matched_random_GS','nominal_matched_random_GS'],
         'optimizer':{'steps':500,'batch_size':16,'warmup_steps':50,'lr':2e-5,'weight_decay':.01},
         'initialization':'original released BF16-rounded model, never a P1-finetuned checkpoint',
         'training_data_only':True,'dev_used_for_selection':False,
         'density_sensitivity_train_spearman':float(spearmanr([r['fine_feasible_fraction'] for r in rows],[r['coarse_feasible_fraction'] for r in rows]).statistic),
         'scope':'Small matched pilot; residual covariate/session imbalance reported, not randomized causal proof. Independent-grid finite feasibility only.'}
 (output/'SELECTION.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
