"""Check component-probe car boxes against native HUGSIM scene geometry.

Follows HUGSimEnv's opacity/semantic static-point filter and >100 point rule.
This diagnostic does not establish drivable area, free space completeness,
wheel contact, realistic illumination, dynamic rollouts, or training quality.
"""
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import torch
from shapely.geometry import MultiPoint

R=Path(__file__).resolve().parents[1]
scene=R/'data/hugsim/native_scene0071/scene-0071'
out=R/'operations/hugsim_native_vehicle_component_20261125'
source=out/'results/summary.json'

def polygon_xz(points):
    return MultiPoint([(float(x),float(z)) for x,z in points[:,[0,2]]]).convex_hull

def main():
    data=json.loads(source.read_text());assert data['status']=='passed' and not data['test_data_used']
    metadata=json.loads((scene/'meta_data.json').read_text());f=next(x for x in metadata['frames'] if x['rgb_path']=='./images/CAM_FRONT/00144.jpg')
    params,it=torch.load(scene/'scene.pth',map_location='cpu',weights_only=False)
    assert it==30000
    xyz=params[1].detach().cpu().numpy();semantic=params[4].detach().cpu().numpy().argmax(axis=-1)
    raw=params[7].detach().cpu().numpy().reshape(-1);opacity=1/(1+np.exp(-np.clip(raw,-50,50)))
    assert len(xyz)==len(semantic)==len(opacity)
    points=xyz[(semantic>1)&(semantic!=10)&(opacity>0.8)]
    w,l,h=data['vehicle_dimensions_wlh'];verts=np.array([[x,y,z,1.] for x in (-l/2,l/2) for y in (-h,0.) for z in (-w/2,w/2)])
    source_actors=[]
    for actor,b2w in f['dynamics'].items():
        v=np.asarray(metadata['verts'][actor]);hom=np.c_[v,np.ones(len(v))];world=(np.asarray(b2w)@hom.T).T[:,:3]
        source_actors.append((actor,polygon_xz(world)))
    rows=[]
    for item in data['outputs']:
        if item['car_to_world'] is None:continue
        T=np.asarray(item['car_to_world']);assert T.shape==(4,4) and np.isfinite(T).all()
        inverse=np.linalg.inv(T);local=(points@inverse[:3,:3].T)+inverse[:3,3]
        inside=(np.abs(local[:,0])<l/2)&(local[:,1]>-h)&(local[:,1]<0)&(np.abs(local[:,2])<w/2)
        world=(T@verts.T).T[:,:3];car_poly=polygon_xz(world)
        overlaps=[actor for actor,poly in source_actors if car_poly.intersects(poly)]
        count=int(inside.sum())
        rows.append({'variant':item['variant'],'static_points_in_vehicle_box':count,
                     'native_point_collision_threshold':100,'native_static_point_collision':count>100,
                     'source_actor_bev_overlaps':overlaps,'native_actor_bev_collision':bool(overlaps),
                     'coarse_collision_gate_passed':count<=100 and not overlaps})
    assert len(rows)==2
    result={'status':'completed_diagnostic','source':str(source),'scene_iteration':it,
            'source_asset_sha256':data['source_asset_sha256'],'qualified_static_points':len(points),'variants':rows,
            'test_data_used':False,'optimizer_updates':0,
            'limitations':'No drivable map, actual road surface/tire contact, occlusion completeness, temporal rollout or image-label association validation; point threshold is HUGSIM heuristic.'}
    target=out/'STATIC_AND_ACTOR_COLLISION_DIAGNOSTIC.json'
    with target.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))

if __name__=='__main__':main()
