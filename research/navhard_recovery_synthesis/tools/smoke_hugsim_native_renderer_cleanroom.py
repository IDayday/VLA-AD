"""Bounded native HUGSIM rendering probe on one public nuScenes train scene.

This is an asset/renderer component check, not a NAVSIM paired experiment,
interactive traffic simulation, quality certification, or training data.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'repos/HUGSIM'
SCENE=ROOT/'data/hugsim/native_scene0071/scene-0071'
OUT=ROOT/'operations/hugsim_native_renderer_cleanroom_20261125/results'
sys.path.insert(0,str(REPO))
import torch

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    report={'status':'running','source_scene':'official nuScenes train scene-0071',
            'renderer_source_commit':'62c690d39fd90020e68a196bd8bcc1c4d4191f2e',
            'source_asset_zip_sha256':'5bc4c68864c58fcdcffb16a8a0bf39dc5b0d080471e4f5168064bc8f1fb1cb5e',
            'test_data_used':False,'optimizer_updates':0,'records':[],
            'scope':'single-scene renderer component check; no paired NAVSIM quality or closed-loop claim'}
    start=time.monotonic()
    try:
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(12*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
        from gaussian_renderer import GaussianModel, render
        from scene.obj_model import ObjModel
        from scene.cameras import Camera
        metadata=json.loads((SCENE/'meta_data.json').read_text())
        frames=metadata['frames']
        front=next(f for f in frames if f['rgb_path']=='./images/CAM_FRONT/00144.jpg')
        target_time=front['timestamp']
        selected={Path(f['rgb_path']).parts[-2]:f for f in frames if f['timestamp']==target_time}
        names=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK']
        assert set(names)<=set(selected)
        assert len(front['dynamics'])==1
        actor=next(iter(front['dynamics']))
        with torch.inference_mode():
            bg=GaussianModel(3,affine=True)
            params,iteration=torch.load(SCENE/'scene.pth',map_location='cuda:0',weights_only=False)
            bg.restore(params,None);del params
            obj=ObjModel(3,feat_mutable=False)
            params,obj_iteration=torch.load(SCENE/f'dynamic_{actor}.pth',map_location='cuda:0',weights_only=False)
            obj.restore(list(params),None);del params
            background=torch.tensor([0.,0.,0.],device='cuda')
            right=np.asarray(front['camtoworld'])[:3,0]
            for variant in ['native','shifted_ego_only','shifted_actor_only','shifted_ego_and_actor']:
                for name in names:
                    f=selected[name]; c2w=np.array(f['camtoworld'],dtype=np.float64)
                    dynamics={k:torch.as_tensor(v,dtype=torch.float32,device='cuda').clone() for k,v in f['dynamics'].items()}
                    assert set(dynamics)=={actor}
                    if variant in ['shifted_ego_only','shifted_ego_and_actor']:
                        c2w[:3,3]+=0.5*right
                    if variant in ['shifted_actor_only','shifted_ego_and_actor']:
                        dynamics[actor][:3,3]+=torch.as_tensor(right,dtype=torch.float32,device='cuda')
                    camera=Camera(width=f['width'],height=f['height'],image=np.zeros((f['height'],f['width'],3),np.float32),
                        K=np.asarray(f['intrinsics']),c2w=c2w,image_name=f['rgb_path'],data_device='cpu',
                        timestamp=target_time,dynamics=dynamics)
                    result=render(camera,None,bg,{actor:obj},{},background,render_optical=False)
                    rgb=result['render'].detach().float().cpu().numpy().transpose(1,2,0)
                    depth=result['depth'].detach().float().cpu().numpy()
                    assert rgb.shape==(f['height'],f['width'],3) and np.isfinite(rgb).all() and np.isfinite(depth).all()
                    image=np.uint8(np.clip(rgb,0,1)*255)
                    path=OUT/f'{variant}_{name}.png';Image.fromarray(image).save(path)
                    report['records'].append({'variant':variant,'camera':name,'path':str(path),
                      'camera_to_world':c2w.tolist(),'actor_to_world':dynamics[actor].cpu().numpy().tolist(),
                      'mean_rgb':float(rgb.mean()),'mean_depth':float(depth.mean())})
                    del result,camera,rgb,depth,image
            native=np.asarray(Image.open(OUT/'native_CAM_FRONT.png')).astype(np.int16)
            comparisons={}
            for variant in ['shifted_ego_only','shifted_actor_only','shifted_ego_and_actor']:
                image=np.asarray(Image.open(OUT/f'{variant}_CAM_FRONT.png')).astype(np.int16)
                delta=np.abs(image-native)
                comparisons[variant]={'mean_absolute_channel_change':float(delta.mean()),
                                      'changed_pixels':int((delta.max(axis=2)>0).sum())}
            assert native.max()>10 and native.std()>1, 'front render is blank or near-uniform'
            assert all(x['changed_pixels']>0 for x in comparisons.values()), 'a requested intervention did not change front RGB'
            report.update(status='passed',timestamp=target_time,actor_id=actor,
                front_rgb_change_diagnostics=comparisons,
                actor_asset_scope='original dynamic scene object, not established as a vehicle',
                interventions={'camera_world_translation_m':(0.5*right).tolist(),'actor_world_translation_m':right.tolist()},
                scene_iteration=iteration,actor_iteration=obj_iteration,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc())
    report['wall_seconds']=time.monotonic()-start
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='records'}),flush=True)
    if report['status']!='passed':raise SystemExit(1)

if __name__=='__main__':main()
