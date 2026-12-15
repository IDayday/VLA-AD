from nv2_common import *
import argparse
def hold():
 before=read(POOL/'CONTROL.json');atomic(ROOT/'resources/CONTROL_BEFORE.json',before,True)
 atomic(POOL/'CONTROL.json',dict(before,status='PAUSED',time=stamp(),reason='User priority: independent NAVSIM v2 evaluation; in-flight work retained'))
 rows=[]
 for p in sorted((POOL/'tasks').glob('*.json')):
  task=read(p);ident=task['id']
  if ident.startswith('nv2_') or (POOL/'results'/(ident+'.json')).exists():continue
  claim=POOL/'claims'/ident
  try:claim.mkdir(exist_ok=False)
  except FileExistsError:continue
  owner=dict(time=stamp(),kind='NV2_USER_AUTHORIZED_PRIORITY_HOLD',task=ident,created_by=str(ROOT),reason='Temporarily postpone new claims; do not mutate original task')
  atomic(claim/'OWNER.json',owner,True);rows.append(dict(task=ident,owner=ref(claim/'OWNER.json')))
 atomic(ROOT/'resources/PRIORITY_HOLD.json',dict(status='NV2_PRIORITY_HOLD_ACTIVE',time=stamp(),rows=rows),True)
 atomic(POOL/'CONTROL.json',dict(before,status='RUNNING',time=stamp(),reason='Only independent NAVSIM v2 pending tasks eligible; all preexisting unclaimed tasks held'))
 print('PRIORITY_HELD',len(rows),flush=True)
def gate():
 setup('real_nodes_smoke_gate');check_code();import pickle,numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,create_scene_aggregators,compute_final_scores
 rows=[]
 for shard in range(6):
  d=read(ROOT/f'workers/TEST/real_nodes_smoke_v3/shard{shard:03d}/COMPLETE.json');assert d['engineering_only'];rows+=d['parts']
 assert len(rows)>=12 and len({r['index'] for r in rows})==len(rows)
 rr=[]
 for row in rows:
  d=read(row['path']);assert sha(d['raw']['path'])==d['raw']['sha256'];rr+=pickle.load(open(d['raw']['path'],'rb'))
 df=pd.DataFrame(rr);checks=[]
 if not infer_start_adjacent_mapping(df[(df['mode']=='BASE')&(df['noise']==0)]):
  # The first two filtered scenes of a log need not be adjacent. Select a real
  # adjacent pair explicitly to exercise EC, without inventing timestamps.
  pair=None
  for job in read(ROOT/'resources/TEST_LOGS.json')['jobs']:
   ordered=sorted(job['rows'],key=lambda r:r['frame_index'])
   for a,b in zip(ordered,ordered[1:]):
    if b['frame_index']-a['frame_index']==1:pair=dict(job,rows=[a,b]);break
   if pair is not None:break
  assert pair is not None
  import nv2_score
  nv2_score.initialize()
  for row in nv2_score.process_log(pair):
   if row['index'] in set(df['index']):continue
   d=read(row['path']);rr+=pickle.load(open(d['raw']['path'],'rb'))
  df=pd.DataFrame(rr);rows=[dict(index=int(i)) for i in df['index'].unique()]
 for mode in ['BASE','BEST_FRONT']:
  for noise in range(5):
   raw=df[(df['mode']==mode)&(df['noise']==noise)].copy();mapping=infer_start_adjacent_mapping(raw);assert len(mapping)>0
   enriched=create_scene_aggregators(mapping,raw,sampling());expected=[]
   for _,r in enriched.iterrows():
    v=np.array(r['weighted_metrics'],copy=True);weight=np.array(r['weighted_metrics_array'],copy=True)
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
    j=WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT
    if np.isnan(r['two_frame_extended_comfort']):v[j]=0;weight[j]=0
    else:v[j]=r['two_frame_extended_comfort']
    expected.append(r['multiplicative_metrics_prod']*(v@weight)/weight.sum())
   actual=compute_final_scores(enriched);err=float(abs(np.array(expected)-actual['score']).max());assert err<1e-12 and np.isfinite(actual['score']).all();checks.append(dict(mode=mode,noise=noise,EC_pairs=len(mapping),formula_error=err))
 atomic(ROOT/'resources/REAL_NODE_GATE.json',dict(status='PASS_NV2_REAL_NODES_SCORE_AND_EC',time=stamp(),scenes=len(rows),checks=checks),True);print('REAL_NODES_GATE_READY',flush=True)
def release():
 snapshot=read(ROOT/'resources/CONTROL_BEFORE.json');current=read(POOL/'CONTROL.json');atomic(POOL/'CONTROL.json',dict(current,status='PAUSED',time=stamp(),reason='Restore only NV2-owned priority holds'))
 released=[]
 for r in read(ROOT/'resources/PRIORITY_HOLD.json')['rows']:
  owner=Path(r['owner']['path']);assert sha(owner)==r['owner']['sha256'];folder=owner.parent;assert set(p.name for p in folder.iterdir())=={'OWNER.json'};owner.unlink();folder.rmdir();released.append(r['task'])
 atomic(ROOT/'resources/PRIORITY_RELEASED.json',dict(status='NV2_PRIORITY_HOLD_RELEASED',time=stamp(),released=released),True);atomic(POOL/'CONTROL.json',dict(snapshot,time=stamp(),reason='Independent NAVSIM v2 evaluation complete; original queue restored'))
 print('ORIGINAL_QUEUE_RESTORED',len(released),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['hold','gate','release']);a=p.parse_args();globals()[a.action]()
