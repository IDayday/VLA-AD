"""Pose frame for teacher geometry only: no rendered sensors or policy input."""
import copy,json,pickle
from pathlib import Path
import numpy as np
from pyquaternion import Quaternion
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_62c1_model_action_acquisition_t3p5_20261125/results';worlds=BASE/'worlds.json';w=json.loads(worlds.read_text());assert w['status']=='component_rollout_completed' and w['current_model_used'] is True and not w['test_data_used'] and not w['accepted_for_training'];row=w['source_row'];step=w['takeover_step'];assert step==35 and row['research_split']=='train' and row['official_navtrain_membership'];seq=w['branches']['route_follow']['world'];raw=pickle.load(open(row['source_log_path'],'rb'));idx=row['source_current_index'];assert raw[idx]['token']==row['source_train_token'];frames=[]
for k in range(step-15,step+1,5):
 t=copy.deepcopy(raw[idx+k//5]);f=seq[k];assert f['step']==k and abs(t['timestamp']-f['timestamp_us'])<50000;ego=np.asarray(f['ego_rear_axle_state']);t['timestamp']=f['timestamp_us'];t['ego2global_translation']=np.array([ego[0],ego[1],t['ego2global_translation'][2]]);t['ego2global_rotation']=Quaternion(axis=[0,0,1],angle=float(ego[2])).elements
 for c in t['cams'].values():c['data_path']='/physics-only-not-a-policy-sensor'
 frames.append(t)
out=BASE.parent/'physics_only_observation';out.mkdir(exist_ok=False);meta=out/'history_frames.pkl';meta.write_bytes(pickle.dumps(frames));report={'status':'physics_only_not_policy_input','metadata_path':str(meta.resolve()),'world_source':str(worlds.resolve()),'takeover_step':step,'test_data_used':False,'accepted_for_training':False,'scope':'Pose transform only for finite-grid teacher; all sensor paths deliberately invalid; no visual qualification or model input.'};(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
