"""Render matched no-car controls and compare to stored front-car RGB/depth.

Masks are renderer counterfactual differences, not physical segmentation GT.
"""
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
from PIL import Image

R=Path(__file__).resolve().parents[1];REPO=R/'repos/HUGSIM';SCENE=R/'data/hugsim/native_scene0071/scene-0071'
CAR=R/'data/hugsim/realcar360/2024_04_22_10_35_34'
render=R/'operations/hugsim_front_leader_render_probe_20261125/results/summary.json'
states=R/'operations/hugsim_front_leader_interaction_20261125/results/summary.json'
consistency=R/'operations/hugsim_front_leader_render_probe_20261125/CONSISTENCY_AUDIT.json'
OUT=R/'operations/hugsim_front_leader_visibility_20261125/results'
sys.path.insert(0,str(REPO))
import torch

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    result={'status':'running','records':[],'test_data_used':False,'optimizer_updates':0,
      'scope':'renderer difference and projected 3D box diagnostics; not segmentation truth, photorealism, trajectory safety, or training acceptance'}
    start=time.monotonic()
    try:
        original=json.loads(render.read_text());world=json.loads(states.read_text());audit=json.loads(consistency.read_text())
        assert original['status']=='passed_component_render' and audit['status']=='passed_component_consistency'
        assert original['source_state_sha256']==sha(states) and not original['test_data_used']
        records=[x for x in original['records'] if x['camera']=='CAM_FRONT'];assert len(records)==18
        torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(12*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
        from gaussian_renderer import GaussianModel,render as draw
        from scene.obj_model import ObjModel
        from scene.cameras import Camera
        meta=json.loads((SCENE/'meta_data.json').read_text());fronts=[x for x in meta['frames'] if '/CAM_FRONT/' in x['rgb_path']]
        actor=next(iter(meta['verts']));w,l,h=json.loads((CAR/'wlh.json').read_text())
        vertices=np.array([[x,y,z,1.] for x in (-l/2,l/2) for y in (-h,0.) for z in (-w/2,w/2)])
        with torch.inference_mode():
            bg=GaussianModel(3,affine=True);params,_=torch.load(SCENE/'scene.pth',map_location='cuda:0',weights_only=False);bg.restore(params,None);del params
            original_actor=ObjModel(3,feat_mutable=False);params,_=torch.load(SCENE/f'dynamic_{actor}.pth',map_location='cuda:0',weights_only=False);original_actor.restore(list(params),None);del params
            background=torch.tensor([0.,0.,0.],device='cuda')
            for rec in records:
                branch,step=rec['branch'],rec['step'];row=world['states'][branch][step];f=fronts[rec['source_frame_index']]
                c2w=np.asarray(rec['camera_to_world']);K=np.asarray(f['intrinsics']);dynamics={};objects={}
                for actor_row in row['source_actors']:
                    assert actor_row['id']==actor
                    dynamics[actor]=torch.as_tensor(actor_row['pose'],dtype=torch.float32,device='cuda');objects[actor]=original_actor
                camera=Camera(width=f['width'],height=f['height'],image=np.zeros((f['height'],f['width'],3),np.float32),
                  K=K,c2w=c2w,image_name=f['rgb_path'],data_device='cpu',timestamp=row['time'],dynamics=dynamics)
                output=draw(camera,None,bg,objects,{},background,render_optical=False)
                rgb=output['render'].detach().float().cpu().numpy().transpose(1,2,0)
                depth=output['depth'].detach().float().cpu().numpy()[0]
                assert np.isfinite(rgb).all() and np.isfinite(depth).all()
                control=np.uint8(np.clip(rgb,0,1)*255)
                with Image.open(rec['rgb_path']) as fimg:withcar=np.asarray(fimg.convert('RGB'))
                with np.load(rec['sensor_path']) as z:withdepth=z['rendered_depth']
                assert control.shape==withcar.shape and depth.shape==withdepth.shape
                delta=np.abs(withcar.astype(np.int16)-control.astype(np.int16));mask=(delta.max(axis=2)>3)
                car_world=np.asarray(row['vehicle_body_to_world']);camera_vertices=(np.linalg.inv(c2w)@car_world@vertices.T).T
                front=camera_vertices[:,2]>1e-4;assert front.all()
                proj=(K@camera_vertices.T).T;uv=proj[:,:2]/proj[:,2:3]
                lo=np.floor(uv.min(axis=0)-20).astype(int);hi=np.ceil(uv.max(axis=0)+20).astype(int)
                lo=np.maximum(lo,0);hi=np.minimum(hi,[control.shape[1]-1,control.shape[0]-1])
                box=np.zeros(mask.shape,dtype=bool)
                if (hi>=lo).all():box[lo[1]:hi[1]+1,lo[0]:hi[0]+1]=True
                count=int(mask.sum());inside=int((mask&box).sum());prefix=f'{branch}_{step:02d}'
                Image.fromarray(control).save(OUT/(prefix+'_without_car.png'))
                Image.fromarray(mask.astype(np.uint8)*255).save(OUT/(prefix+'_difference_mask.png'))
                result['records'].append({'branch':branch,'step':step,'changed_pixels_gt3':count,
                  'changed_inside_projected_box':inside,'inside_fraction':inside/count if count else None,
                  'projected_box_xyxy':[int(lo[0]),int(lo[1]),int(hi[0]),int(hi[1])],
                  'mean_abs_depth_difference_on_mask':float(np.abs(withdepth-depth)[mask].mean()) if count else None,
                  'control_path':str(OUT/(prefix+'_without_car.png')),'mask_path':str(OUT/(prefix+'_difference_mask.png'))})
                del output,camera,rgb,depth,control,withcar,withdepth,delta,mask,box
                print(json.dumps({'branch':branch,'step':step,'changed_pixels':count}),flush=True)
        assert len(result['records'])==18
        result.update(status='completed_visibility_diagnostic',source_render_sha256=sha(render),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception:
        result.update(status='failed',traceback=traceback.format_exc())
    result['wall_seconds']=time.monotonic()-start
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
    if result['status']!='completed_visibility_diagnostic':raise SystemExit(1)

if __name__=='__main__':main()
