"""Strict TRAIN source 20-frame actor/asset audit for one nearby lead candidate."""
import json
from pathlib import Path
import torch
from audit_rollout_asset_support import audit
from mine_front_actor_source_windows import ROOT,PARTS

def main():
 rows=[]
 for part in PARTS:
  rows.extend(r for r in json.loads((ROOT/'data/worldengine/scenarios'/f'asset_local_part{part}_all/index.json').read_text()) if r['source_train_token']=='e0a871eb9dc45041')
 assert len(rows)==1 and rows[0]['research_split']=='train' and rows[0]['official_navtrain_membership'];torch.set_num_threads(1);r=audit(rows[0]);out={'status':'completed_strict_source_timeline_audit','test_data_used':False,'accepted_for_training':False,'record':r,'scope':'Source-only 20 frame asset/presence audit; no camera visibility, safety or dynamic-actor motion acceptance. Initial history partial-track rejections retained; no training.'}
 p=ROOT/'operations/navhard_baseline_selection_20261125/WORLDENGINE_E0A_NEAR_LEAD_TIMELINE.json'
 with p.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps({'status':r['status'],'problem_kinds':sorted({x['kind'] for x in r.get('problems',[])}),'source_moving_vehicle_count':r.get('source_moving_vehicle_asset_count')}))
if __name__=='__main__':main()
