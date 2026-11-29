"""Project separate renderer asset origins for a single diagnostic frame."""
import json,pickle
from pathlib import Path
import cv2,numpy as np
from pyquaternion import Quaternion
root=Path(__file__).resolve().parents[1]
r=root/'operations/navhard_baseline_selection_20261125/worldengine_62c1_hidden_lead_render_20261125/renders/summary.json'
x=json.loads(r.read_text()); assert x['status']=='rendered_actor_ablation_diagnostic_not_for_model_input' and not x['test_data_used'] and not x['accepted_for_training']
a=x['records'][-1];assert a['step']==25
w=json.loads(Path(x['world_source']).read_text());s=pickle.load(open(w['source_row']['path'],'rb'));c=s['cameras']['CAM_F0'];ce=np.eye(4);ce[:3,:3]=Quaternion(c['sensor2ego_rotation']).rotation_matrix;ce[:3,3]=c['sensor2ego_translation'];inv=np.linalg.inv(np.asarray(a['actual_poses']['ego']['pose'])@ce);records=[]
for k,v in a['actual_poses'].items():
 if k=='ego':continue
 p=(inv@np.r_[np.asarray(v['pose'])[:3,3],1])[:3]
 if p[2]<=0:continue
 uv=cv2.projectPoints(p.reshape(1,1,3),np.zeros(3),np.zeros(3),np.asarray(c['intrinsic']),np.asarray(c['distortion']))[0][0,0]
 records.append({'track_token':k,'pixel_xy':uv.tolist(),'camera_depth_m':float(p[2])})
out={'status':'asset_origins_projected','step':25,'test_data_used':False,'accepted_for_training':False,'records':records,'scope':'Calibrated point projection only; no proof of visible pixel attribution, occlusion, or absence of background ghosts.'}
dest=r.parent.parent/'PROJECTED_ASSET_ORIGINS.json';dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps([v for v in records if v['track_token'] in ['0ff1b06cf6175b56','fa5ee71bd14c5739']]))
