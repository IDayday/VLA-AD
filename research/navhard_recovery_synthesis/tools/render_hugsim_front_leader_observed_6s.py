"""Render the separately screened HUGSIM counterfactual states, not training data."""
import hashlib
import json
import math
import os
import pickle
import sys
import time
import traceback
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
from PIL import Image

R=Path(__file__).resolve().parents[1];REPO=R/'repos/HUGSIM'
SCENE=R/'data/hugsim/native_scene0071/scene-0071';CAR=R/'data/hugsim/realcar360/2024_04_22_10_35_34'
SRC=R/'operations/hugsim_front_leader_observed_6s_smooth_v3_20261125/results/summary.json'
AUDIT=R/'operations/hugsim_front_leader_observed_6s_smooth_v3_20261125/KINEMATIC_AUDIT.json'
OUT=R/'operations/hugsim_front_leader_observed_6s_render_20261125/results'
sys.path.insert(0,str(REPO))
import torch

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    report={'status':'running','test_data_used':False,'optimizer_updates':0,'records':[],
      'scope':'exploratory nuScenes train-scene component; scripted front vehicle and IDM ego, source actor log replay; not qualified for training or paired NAVSIM',
      'sensor_caveat':'rendered RGB, expected depth and semantic argmax are renderer outputs, not physical ground truth',
      'geometry_caveat':'camera-center ego proxy, nearest-camera ground; no HD-map, tire-contact, all-actor response, or image-fidelity qualification'}
    started=time.monotonic()
    try:
        state=json.loads(SRC.read_text());audit=json.loads(AUDIT.read_text())
        assert state['status']=='screened' and state['coarse_screen_passed'] and not state['test_data_used']
        assert all(audit['branches'][x]['pre_render_gate_passed'] for x in ('steady','braking'))
        assert sha(CAR/'gs.pth')=='f38bff52f681beb3ef17575144a502b436116688275cea8c9edd8cc909d4ccf5'
        torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(12*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
        from gaussian_renderer import GaussianModel,render
        from scene.obj_model import ObjModel
        from scene.cameras import Camera
        meta=json.loads((SCENE/'meta_data.json').read_text());frames=meta['frames']
        fronts=[f for f in frames if '/CAM_FRONT/' in f['rgb_path']]
        _,height,_=pickle.load((SCENE/'ground_param.pkl').open('rb'))
        source_actor_ids=set(meta['verts']);assert len(source_actor_ids)==1
        actor=next(iter(source_actor_ids));names=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK')
        with torch.inference_mode():
            bg=GaussianModel(3,affine=True);params,it=torch.load(SCENE/'scene.pth',map_location='cuda:0',weights_only=False);bg.restore(params,None);del params
            original=ObjModel(3,feat_mutable=False);params,_=torch.load(SCENE/f'dynamic_{actor}.pth',map_location='cuda:0',weights_only=False);original.restore(list(params),None);del params
            vehicle=ObjModel(3,feat_mutable=False);params,_=torch.load(CAR/'gs.pth',map_location='cuda:0',weights_only=False);vehicle.restore(list(params),None);del params
            background=torch.tensor([0.,0.,0.],device='cuda')
            for branch in ('steady','braking'):
                rows=state['states'][branch];assert len(rows)==61
                for step in range(0,61,5):
                    row=rows[step];source=fronts[row['source_frame_index']]
                    cameras={Path(f['rgb_path']).parts[-2]:f for f in frames if f['timestamp']==source['timestamp']}
                    assert set(names)<=set(cameras) and row['source_time_error_s']<.055
                    front=np.asarray(source['camtoworld']);yaw=float(row['ego'][2]);source_yaw=math.atan2(front[0,2],front[2,2]);delta=yaw-source_yaw
                    c=math.cos(delta);s=math.sin(delta);rot=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
                    newfront=front.copy();newfront[:3,:3]=rot@front[:3,:3]
                    newfront[:3,3]=[row['ego'][0],row['ego_body_to_world_approx'][1][3]-height,row['ego'][1]]
                    for name in names:
                        f=cameras[name];c2w=newfront@np.linalg.inv(front)@np.asarray(f['camtoworld'])
                        dynamics={};objects={}
                        for a in row['source_actors']:
                            assert a['id']==actor
                            dynamics[actor]=torch.as_tensor(a['pose'],dtype=torch.float32,device='cuda');objects[actor]=original
                        dynamics['released_car']=torch.as_tensor(row['vehicle_body_to_world'],dtype=torch.float32,device='cuda');objects['released_car']=vehicle
                        camera=Camera(width=f['width'],height=f['height'],image=np.zeros((f['height'],f['width'],3),np.float32),
                          K=np.asarray(f['intrinsics']),c2w=c2w,image_name=f['rgb_path'],data_device='cpu',timestamp=row['time'],dynamics=dynamics)
                        output=render(camera,None,bg,objects,{},background,render_optical=False)
                        rgb=output['render'].detach().float().cpu().numpy().transpose(1,2,0)
                        depth=output['depth'].detach().float().cpu().numpy()[0]
                        semantic=output['feats'].argmax(dim=0).detach().cpu().numpy().astype(np.uint8)
                        assert rgb.shape==(f['height'],f['width'],3) and depth.shape==semantic.shape==rgb.shape[:2]
                        assert np.isfinite(rgb).all() and np.isfinite(depth).all()
                        prefix=f'{branch}_{step:02d}_{name}';img=OUT/(prefix+'.png');sensor=OUT/(prefix+'.npz')
                        Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).save(img)
                        np.savez_compressed(sensor,rendered_depth=depth,rendered_semantic_argmax=semantic)
                        report['records'].append({'branch':branch,'step':step,'time_s':row['time'],'camera':name,
                          'rgb_path':str(img),'sensor_path':str(sensor),'camera_to_world':c2w.tolist(),
                          'ego_state':row['ego'],'vehicle_state':row['vehicle'],'vehicle_to_world':row['vehicle_body_to_world'],
                          'source_actor_ids':[a['id'] for a in row['source_actors']],
                          'source_frame_index':row['source_frame_index'],'source_time_error_s':row['source_time_error_s']})
                        del output,camera,rgb,depth,semantic
                    print(json.dumps({'branch':branch,'step':step,'rendered_frames':len(report['records'])}),flush=True)
            assert len(report['records'])==104
            report.update(status='passed_component_render',peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(),scene_iteration=it,
                          source_state_sha256=sha(SRC),kinematic_audit_sha256=sha(AUDIT))
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc())
    report['wall_seconds']=time.monotonic()-started
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='records'}),flush=True)
    if report['status']!='passed_component_render':raise SystemExit(1)

if __name__=='__main__':main()
