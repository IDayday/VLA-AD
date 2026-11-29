"""Source-only screen of all nearby road users independent of logged speed."""
import collections,json,pickle
from pathlib import Path
import numpy as np
from mine_front_actor_source_windows import ROOT,HOLDOUT,train_session

def main():
 b=ROOT/'operations/navhard_baseline_selection_20261125';src=json.loads((b/'WORLDENGINE_NEAR_LEAD_EXPANDED_TRIAGE.json').read_text());assert not src['test_data_used'];receipts={};logs={};rows=[]
 for x in src['candidates']:
  assert x['parent_session'] not in HOLDOUT and train_session(x['parent_session'])
  receipt=x['asset_history_receipt']
  if receipt not in receipts:receipts[receipt]={r['scene_id']:r for r in json.loads(Path(receipt).read_text())['records']}
  assets={a['token'] for a in receipts[receipt][x['scene_id']]['dynamic_assets'] if a.get('static_asset') is False}
  if x['source_log_path'] not in logs:
   with open(x['source_log_path'],'rb') as f:logs[x['source_log_path']]=pickle.load(f)
  full=logs[x['source_log_path']];di=x['decision_source_index'];assert di>=3
  absent=[]
  for h,f in enumerate(full[di-3:di+1]):
   anns=f['anns']
   for i,token in enumerate(anns['track_tokens']):
    kind=str(anns['gt_names'][i]);dist=float(np.linalg.norm(anns['gt_boxes'][i,:2]));token=str(token)
    if kind in ('vehicle','pedestrian','bicycle') and dist<=60 and token not in assets:
     absent.append({'history':h,'track_token':token,'kind':kind,'distance_m':dist,'speed_mps':float(np.linalg.norm(anns['gt_velocity_3d'][i,:2]))})
  rows.append({'scene_id':x['scene_id'],'source_train_token':x['source_train_token'],'parent_session':x['parent_session'],'decision_offset_s':x['decision_offset_s'],'lead_track_token':x['track_token'],'original_front_available':x['front_image_exists'],'initial_history_status':x['initial_history_status'],'unrepresented_road_users':absent})
 passed=[x for x in rows if not x['unrepresented_road_users']]
 out={'status':'completed_source_only_screen','test_data_used':False,'optimizer_updates':0,'scope':'All annotated vehicles, pedestrians and bicycles within 60m at each of four source history frames, regardless of speed, must have individual dynamic asset token; source annotations and initial inventory only, not frame-validity, projection, occlusion, simulation or render qualification. Earlier initial-history rejections remain binding.','windows':len(rows),'no_missing_users':len(passed),'passing_source_count':len({x['source_train_token'] for x in passed}),'passing_session_count':len({x['parent_session'] for x in passed}),'rows':rows}
 target=b/'WORLDENGINE_NEAR_LEAD_ALL_ROAD_USERS_HISTORY.json'
 with target.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
if __name__=='__main__':main()
