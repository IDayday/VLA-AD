"""Bounded DEV diagnostic: common finite action support for approximately matched states."""
import argparse
import concurrent.futures as cf
import json
import pickle
import time
import traceback
from pathlib import Path
import numpy as np
from qualify_geometry import ROOT
from score_recovery import score_pool
from label_fpd_cache import SAFETY, atomic_json

CALIPERS=np.array([3.,.5,.08,2.,.5,1.,.5])

def features(row):
 return np.array([row['offset_longitudinal_m'],row['offset_lateral_m'],row['offset_heading_rad'],*row['ego_velocity_acceleration']])

def evaluate_pair(job):
 a,b,distance,output=job;output=Path(output);key=a['scene_id']+'__'+b['scene_id'];start=time.monotonic()
 try:
  assert a['research_split']==b['research_split']=='dev' and a['parent_session']!=b['parent_session']
  assert a['map_name']==b['map_name'] and a['driving_command']==b['driving_command']
  assert (np.abs(features(a)-features(b))<=CALIPERS).all()
  assert not a['initial_overlap_track_tokens'] and not b['initial_overlap_track_tokens']
  aa=np.load(a['grid_path'])['trajectories'];bb=np.load(b['grid_path'])['trajectories']
  assert aa.shape==bb.shape==(35,8,3)
  # Absolute ego-frame action coordinates are shared across both contexts;
  # lateral policy indices themselves are not comparable across road geometries.
  pool=np.concatenate([aa,bb,np.zeros((1,8,3))],axis=0)
  ca=pickle.load(open(a['context_path'],'rb'));cb=pickle.load(open(b['context_path'],'rb'))
  ma=score_pool(ca,pool);mb=score_pool(cb,pool)
  fa=np.array([all(m[h]>=1-1e-8 for h in SAFETY) and m['ego_progress']>=.5 for m in ma])
  fb=np.array([all(m[h]>=1-1e-8 for h in SAFETY) and m['ego_progress']>=.5 for m in mb])
  assert len(fa)==len(fb)==71
  shared=fa&fb;valid=bool(fa.any() and fb.any() and not shared.any())
  archive=output/(key+'.npz');temp=archive.with_name(archive.name+'.tmp')
  with temp.open('wb') as f:np.savez_compressed(f,shared_ego_frame_trajectories=pool,feasible_a=fa,feasible_b=fb)
  temp.rename(archive)
  record={'status':'passed','key':key,'scene_a':a['scene_id'],'scene_b':b['scene_id'],
          'session_a':a['parent_session'],'session_b':b['parent_session'],'research_split':'dev',
          'standardized_state_distance':distance,'state_a':features(a).tolist(),'state_b':features(b).tolist(),
          'map_name':a['map_name'],'driving_command':a['driving_command'],'shared_action_pool_size':71,
          'feasible_a':int(fa.sum()),'feasible_b':int(fb.sum()),'common_feasible':int(shared.sum()),
          'stationary_feasible_a':bool(fa[-1]),'stationary_feasible_b':bool(fb[-1]),
          'stationary_safe_a':bool(all(ma[-1][h]>=1-1e-8 for h in SAFETY)),
          'stationary_safe_b':bool(all(mb[-1][h]>=1-1e-8 for h in SAFETY)),
          'stationary_progress_a':ma[-1]['ego_progress'],'stationary_progress_b':mb[-1]['ego_progress'],
          'disjoint_finite_action_support':valid,'array_path':str(archive),
          'metrics_a':ma,'metrics_b':mb,'seconds':time.monotonic()-start}
 except Exception:
  record={'status':'failed','key':key,'traceback':traceback.format_exc(),'seconds':time.monotonic()-start}
 atomic_json(output/(key+'.json'),record);return record

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
 p.add_argument('--workers',type=int,default=8);p.add_argument('--smoke',action='store_true');args=p.parse_args()
 assert 1<=args.workers<=16
 args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 source=json.loads((ROOT/'operations/pdm_grid_full_20261124T1849/results/summary.json').read_text())
 assert source['status']=='passed' and source['coverage_scope']=='full438'
 rows=sorted([r for r in source['records'] if r['research_split']=='dev'],key=lambda r:r['scene_id']);assert len(rows)==90
 eligible=[r for r in rows if r['fine_feasible_fraction']>0 and not r['initial_overlap_track_tokens']]
 pairs=[]
 for i,a in enumerate(eligible):
  for b in eligible[i+1:]:
   if a['parent_session']==b['parent_session'] or a['map_name']!=b['map_name'] or a['driving_command']!=b['driving_command']:continue
   distance=np.abs(features(a)-features(b))/CALIPERS
   if (distance<=1).all():pairs.append((float(np.square(distance).mean()),a,b))
 pairs.sort(key=lambda x:(x[0],x[1]['scene_id'],x[2]['scene_id']))
 all_pair_count=len(pairs);pairs=pairs[:2 if args.smoke else 128]
 # Empty support is a scientific outcome, not a failed experiment. The final
 # report retains its zero counts and sets visual-pilot eligibility false.
 with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
  results=[]
  for result in pool.map(evaluate_pair,[(a,b,dist,str(args.output)) for dist,a,b in pairs]):
   results.append(result)
   if len(results)<=2 or len(results)%20==0:print(json.dumps({'completed':len(results),'total':len(pairs),'status':result['status']}),flush=True)
 failures=[r for r in results if r['status']!='passed']
 valid=[r for r in results if r.get('disjoint_finite_action_support')]
 # Reserve scene-disjoint pairs by the predeclared state-distance order.
 selected=[];used=set()
 for result in valid:
  ids={result['scene_a'],result['scene_b']}
  if not ids&used:selected.append(result['key']);used.update(ids)
  if len(selected)==12:break
 report={'status':'passed' if not failures else 'failed','coverage_scope':'smoke' if args.smoke else 'bounded_state_matched_pairs',
         'all_dev_states':90,'individually_supported_states':len(eligible),'candidate_pairs_before_cap':all_pair_count,
         'evaluated_pairs':len(results),'disjoint_finite_action_pairs':len(valid),'scene_disjoint_selected_pair_keys':selected,
         'sufficient_for_predeclared_visual_pilot':not args.smoke and len(selected)>=6,
         'records':results,'failures':failures,'calipers':CALIPERS.tolist(),
         'scope':'Approximately matched current states; finite PDM action union only, not proof no common action exists in continuous space. Diagnostic selection on TRAIN-source DEV only; never training data.',
         'test_data_used':False,'gpu_hours':0,'wall_seconds':time.monotonic()-start}
 atomic_json(args.output/'summary.json',report);assert not failures
 print(json.dumps({k:v for k,v in report.items() if k not in ['records','failures']}),flush=True)

if __name__=='__main__':main()
