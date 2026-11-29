"""Audit render/state correspondence; do not interpret output as ground truth."""
import hashlib
import json
import os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
from PIL import Image

R=Path(__file__).resolve().parents[1]
base=R/'operations/hugsim_front_leader_observed_6s_render_20261125';src=base/'results/summary.json'
states=R/'operations/hugsim_front_leader_observed_6s_smooth_v3_20261125/results/summary.json'
metadata=R/'data/hugsim/native_scene0071/scene-0071/meta_data.json'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()

def main():
    report=json.loads(src.read_text());world=json.loads(states.read_text())
    assert report['status']=='passed_component_render' and report['source_state_sha256']==sha(states)
    assert not report['test_data_used'] and report['optimizer_updates']==0
    frames=json.loads(metadata.read_text())['frames'];fronts=[f for f in frames if '/CAM_FRONT/' in f['rgb_path']]
    names=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK')
    expected={(b,t,n) for b in ('steady','braking') for t in range(0,61,5) for n in names}
    items={(x['branch'],x['step'],x['camera']):x for x in report['records']}
    assert len(items)==len(report['records'])==104 and set(items)==expected
    files=[];projection=[];max_extrinsic_error=0.
    for key,rec in items.items():
        branch,step,name=key;row=world['states'][branch][step]
        assert rec['ego_state']==row['ego'] and rec['vehicle_state']==row['vehicle'] and rec['vehicle_to_world']==row['vehicle_body_to_world']
        assert rec['source_frame_index']==row['source_frame_index'] and rec['source_actor_ids']==[a['id'] for a in row['source_actors']]
        f=fronts[row['source_frame_index']];cams={Path(x['rgb_path']).parts[-2]:x for x in frames if x['timestamp']==f['timestamp']}
        actual=np.asarray(rec['camera_to_world']);front=np.asarray(items[(branch,step,'CAM_FRONT')]['camera_to_world'])
        source_rel=np.linalg.inv(np.asarray(f['camtoworld']))@np.asarray(cams[name]['camtoworld'])
        error=float(np.max(np.abs(np.linalg.inv(front)@actual-source_rel)));max_extrinsic_error=max(max_extrinsic_error,error)
        assert error<1e-8
        image=Path(rec['rgb_path']);sensor=Path(rec['sensor_path'])
        with Image.open(image) as im:
            rgb=np.asarray(im.convert('RGB'))
        with np.load(sensor) as z:
            depth=z['rendered_depth'];semantic=z['rendered_semantic_argmax']
        assert rgb.shape==(cams[name]['height'],cams[name]['width'],3) and depth.shape==semantic.shape==rgb.shape[:2]
        assert np.isfinite(depth).all() and semantic.max()<20
        T=np.asarray(rec['vehicle_to_world']);camera_point=np.linalg.inv(actual)@T@np.array([0.,-.7,0.,1.])
        pixel=np.asarray(cams[name]['intrinsics'])@camera_point;z=float(camera_point[2])
        u=float(pixel[0]/z) if abs(z)>1e-8 else None;v=float(pixel[1]/z) if abs(z)>1e-8 else None
        within=z>0 and u is not None and 0<=u<rgb.shape[1] and 0<=v<rgb.shape[0]
        projection.append({'branch':branch,'step':step,'camera':name,'in_frame_center':bool(within),
                           'depth_m':z,'u':u,'v':v})
        files.append({'branch':branch,'step':step,'camera':name,'rgb_sha256':sha(image),'rendered_sensor_sha256':sha(sensor)})
    initial={};end={}
    for name in names:
        a=np.asarray(Image.open(items[('steady',0,name)]['rgb_path'])).astype(np.int16)
        b=np.asarray(Image.open(items[('braking',0,name)]['rgb_path'])).astype(np.int16)
        initial[name]=int(np.any(a!=b,axis=2).sum());assert initial[name]==0
        a=np.asarray(Image.open(items[('steady',60,name)]['rgb_path'])).astype(np.int16)
        b=np.asarray(Image.open(items[('braking',60,name)]['rgb_path'])).astype(np.int16)
        end[name]=int(np.any(a!=b,axis=2).sum())
    assert any(v>0 for v in end.values())
    audit={'status':'passed_component_consistency','frames':104,'files':files,'projection':projection,
      'max_relative_camera_extrinsic_error':max_extrinsic_error,'initial_branch_changed_pixels':initial,
      'final_branch_changed_pixels':end,'source_state_sha256':sha(states),'test_data_used':False,
      'scope':'files/metadata and source-relative calibration consistency only; center projection is not visibility, occlusion or physical truth; no training qualification'}
    with (base/'CONSISTENCY_AUDIT.json').open('x') as f:json.dump(audit,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('files','projection')}),flush=True)

if __name__=='__main__':main()
