"""Matched ego/actor/visual diagnostic; not a visual acceptance gate."""
import json,pickle
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from pyquaternion import Quaternion
ROOT=Path(__file__).resolve().parents[1];LEAD='0ff1b06cf6175b56'

def main():
 base=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_62c1_controlled_render_pair_20261125';a=json.loads((base/'native/renders/summary.json').read_text());b=json.loads((base/'lead_smooth_brake/renders/summary.json').read_text())
 for d in (a,b):assert d['status']=='rendered_pending_visual_teacher_model_qualification' and d['image_count']==16 and d['takeover_step']==30 and not d['test_data_used'] and not d['accepted_for_training']
 source=json.loads(Path(a['world_source']).read_text());row=source['source_row'];scene=pickle.load(open(row['path'],'rb'));cam=scene['cameras']['CAM_F0'];c2e=np.eye(4);c2e[:3,:3]=Quaternion(cam['sensor2ego_rotation']).rotation_matrix;c2e[:3,3]=cam['sensor2ego_translation'];K=np.asarray(cam['intrinsic']);dist=np.asarray(cam['distortion']);records=[]
 for x,y in zip(a['records'],b['records']):
  assert x['step']==y['step'] and x['timestamp_us']==y['timestamp_us'] and x['actual_poses']['ego']==y['actual_poses']['ego'];ego=np.asarray(x['actual_poses']['ego']['pose']);centers=[];ranges=[];pixels=[]
  for item in (x,y):
   pos=np.asarray(item['actual_poses'][LEAD]['pose'])[:3,3];points=(np.linalg.inv(ego@c2e)@np.r_[pos,1])[:3];assert points[2]>.01
   pixel=cv2.projectPoints(points.reshape(1,1,3),np.zeros(3),np.zeros(3),K,dist)[0][0,0];centers.append(pos.tolist());ranges.append(float(points[2]));pixels.append(pixel.tolist())
  im_a=np.asarray(Image.open(x['image_paths']['CAM_F0']).convert('RGB')).astype(np.int16);im_b=np.asarray(Image.open(y['image_paths']['CAM_F0']).convert('RGB')).astype(np.int16);assert im_a.shape==im_b.shape
  diff=np.abs(im_a-im_b);records.append({'step':x['step'],'timestamp_us':x['timestamp_us'],'lead_xyz_world':centers,'lead_camera_depth_m':ranges,'lead_projected_center_px':pixels,'projected_center_displacement_px':float(np.linalg.norm(np.asarray(pixels[0])-pixels[1])),'full_image_mean_abs_rgb_delta':float(diff.mean()),'fraction_pixels_max_channel_delta_gt3':float((diff.max(axis=2)>3).mean())})
 out={'status':'completed_paired_component_diagnostic','test_data_used':False,'accepted_for_training':False,'world_ego_equal':True,'records':records,'scope':'Independent lead-pose camera projection and descriptive image differences. Unrepresented actors, image artifacts, missing raw t3 references, and future geometry remain unresolved; no training qualification or model result.'}
 dest=base/'PAIR_AUDIT.json'
 with dest.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps(records[-1]))
if __name__=='__main__':main()
