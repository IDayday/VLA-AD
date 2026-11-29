"""Insert and perturb a released 3D vehicle in a native renderer component probe.

The pose is chosen in camera coordinates for visibility, without map, contact,
collision or temporal planning qualification. Outputs are not training data.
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

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'repos/HUGSIM';SCENE=ROOT/'data/hugsim/native_scene0071/scene-0071'
CAR=ROOT/'data/hugsim/realcar360/2024_04_22_10_35_34'
OUT=ROOT/'operations/hugsim_native_vehicle_component_20261125/results'
sys.path.insert(0,str(REPO))
import torch

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    result={'status':'running','test_data_used':False,'optimizer_updates':0,
            'scope':'synthetic vehicle insertion component; pose not map/collision/ground/trajectory qualified; no training data'}
    start=time.monotonic()
    try:
        expected='f38bff52f681beb3ef17575144a502b436116688275cea8c9edd8cc909d4ccf5'
        assert sha(CAR/'gs.pth')==expected
        torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(12*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
        from gaussian_renderer import GaussianModel,render
        from scene.obj_model import ObjModel
        from scene.cameras import Camera
        frames=json.loads((SCENE/'meta_data.json').read_text())['frames']
        f=next(x for x in frames if x['rgb_path']=='./images/CAM_FRONT/00144.jpg')
        source_ids=list(f['dynamics']);assert len(source_ids)==1
        c2w=np.asarray(f['camtoworld'],dtype=np.float64);K=np.asarray(f['intrinsics'])
        local_car=np.array([[0.,0.,-1.,2.],[0.,1.,0.,1.5],[1.,0.,0.,12.],[0.,0.,0.,1.]])
        initial=c2w@local_car;shifted=initial.copy();shifted[:3,3]+=2.0*c2w[:3,0]
        with torch.inference_mode():
            background=GaussianModel(3,affine=True)
            params,iteration=torch.load(SCENE/'scene.pth',map_location='cuda:0',weights_only=False);background.restore(params,None);del params
            native=ObjModel(3,feat_mutable=False)
            params,native_iteration=torch.load(SCENE/f'dynamic_{source_ids[0]}.pth',map_location='cuda:0',weights_only=False);native.restore(list(params),None);del params
            vehicle=ObjModel(3,feat_mutable=False)
            params,vehicle_iteration=torch.load(CAR/'gs.pth',map_location='cuda:0',weights_only=False);vehicle.restore(list(params),None);del params
            variants=[('scene_only',None),('car_initial',initial),('car_shifted',shifted)]
            output=[]
            for label,pose in variants:
                dynamics={k:torch.as_tensor(v,dtype=torch.float32,device='cuda').clone() for k,v in f['dynamics'].items()}
                objects={source_ids[0]:native}
                if pose is not None:
                    dynamics['released_car']=torch.as_tensor(pose,dtype=torch.float32,device='cuda')
                    objects['released_car']=vehicle
                camera=Camera(width=f['width'],height=f['height'],image=np.zeros((f['height'],f['width'],3),np.float32),
                              K=K,c2w=c2w,image_name=f['rgb_path'],data_device='cpu',timestamp=f['timestamp'],dynamics=dynamics)
                render_out=render(camera,None,background,objects,{},torch.tensor([0.,0.,0.],device='cuda'),render_optical=False)
                rgb=render_out['render'].detach().float().cpu().numpy().transpose(1,2,0)
                depth=render_out['depth'].detach().float().cpu().numpy()
                assert rgb.shape==(f['height'],f['width'],3) and np.isfinite(rgb).all() and np.isfinite(depth).all()
                path=OUT/f'{label}_CAM_FRONT.png';Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).save(path)
                output.append({'variant':label,'path':str(path),'car_to_world':pose.tolist() if pose is not None else None})
                del camera,render_out,rgb,depth
            original=np.asarray(Image.open(OUT/'scene_only_CAM_FRONT.png')).astype(np.int16)
            added=np.asarray(Image.open(OUT/'car_initial_CAM_FRONT.png')).astype(np.int16)
            moved=np.asarray(Image.open(OUT/'car_shifted_CAM_FRONT.png')).astype(np.int16)
            delta_insert=np.abs(added-original);delta_motion=np.abs(moved-added)
            diagnostics={'car_insertion_changed_pixels':int((delta_insert.max(axis=2)>0).sum()),
                         'car_motion_changed_pixels':int((delta_motion.max(axis=2)>0).sum()),
                         'insertion_mean_channel_delta':float(delta_insert.mean()),'motion_mean_channel_delta':float(delta_motion.mean())}
            assert all(diagnostics[k]>0 for k in ('car_insertion_changed_pixels','car_motion_changed_pixels'))
            result.update(status='passed',source_asset_sha256=expected,vehicle_dimensions_wlh=json.loads((CAR/'wlh.json').read_text()),
                          timestamp=f['timestamp'],original_actor_id=source_ids[0],outputs=output,diagnostics=diagnostics,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          source_iterations=[iteration,native_iteration,vehicle_iteration])
    except Exception:
        result.update(status='failed',traceback=traceback.format_exc())
    result['wall_seconds']=time.monotonic()-start
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    if result['status']!='passed':raise SystemExit(1)

if __name__=='__main__':main()
