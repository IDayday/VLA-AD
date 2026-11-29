"""Bounded, non-training interaction probe along one native recorded route."""
import ast
import hashlib
import json
import math
import os
import pickle
from copy import deepcopy
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import torch
from scipy.interpolate import UnivariateSpline
from shapely.geometry import MultiPoint

R=Path(__file__).resolve().parents[1]
scene=R/'data/hugsim/native_scene0071/scene-0071'
car=R/'data/hugsim/realcar360/2024_04_22_10_35_34'
out=R/'operations/hugsim_recorded_route_interaction_smooth_v2_20261125/results'
controller=R/'repos/HUGSIM/sim/utils/agent_controller.py'

def ground_y(poses,height,x,z):
    i=int(np.argmin((poses[:,0,3]-x)**2+(poses[:,2,3]-z)**2));T=poses[i];inv=np.linalg.inv(T)
    q=inv[:3,:3]@np.array([x,0.,z])+inv[:3,3];q[1]=0
    return float((T[:3,:3]@q+T[:3,3])[1]+height),i

def matrix(state,y):
    x,z,yaw=state[:3];a=-yaw-math.pi/2;c=math.cos(a);s=math.sin(a)
    return np.array([[c,0,s,x],[0,1,0,y],[-s,0,c,z],[0,0,0,1]],dtype=float)

def footprint(T,w,l,h):
    local=np.array([[x,y,z,1.] for x in (-l/2,l/2) for y in (-h,0.) for z in (-w/2,w/2)])
    return MultiPoint([(float(p[0]),float(p[2])) for p in (T@local.T).T]).convex_hull

def main():
    code=controller.read_text();tree=ast.parse(code)
    nodes=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in ('IDM','constant_headaway')]
    assert {x.name for x in nodes}=={'IDM','constant_headaway'}
    namespace={'torch':torch,'math':math,'deepcopy':deepcopy};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(controller),'exec'),namespace)
    metadata=json.loads((scene/'meta_data.json').read_text())
    fronts=[x for x in metadata['frames'] if '/CAM_FRONT/' in x['rgb_path']]
    poses,height,_=pickle.load((scene/'ground_param.pkl').open('rb'))
    assert len(fronts)==len(poses)==180
    assert np.allclose(np.stack([f['camtoworld'] for f in fronts]),poses,rtol=0,atol=1e-12)
    times=np.array([f['timestamp'] for f in fronts]);assert np.all(np.diff(times)>0)
    xy=poses[:,[0,2],3];distance=np.linalg.norm(np.diff(xy,axis=0),axis=1);arc=np.r_[0.,np.cumsum(distance)]
    assert np.all(np.diff(arc)>0)
    splines=[UnivariateSpline(arc,xy[:,k],s=len(arc)*.03**2) for k in (0,1)]
    fitted=np.stack([z(arc) for z in splines],axis=1)
    max_deviation=float(np.linalg.norm(fitted-xy,axis=1).max());assert max_deviation<.25
    xy=fitted
    dx=splines[0].derivative()(arc);dz=splines[1].derivative()(arc);yaw=np.unwrap(np.arctan2(dx,dz))
    path=torch.tensor(np.column_stack((xy,yaw)),dtype=torch.float32)
    index=80;dt=.1;start=float(times[index]);initial_s=float(arc[index]);speed=float(distance[index-1]/(times[index]-times[index-1]))
    assert initial_s>20 and arc[-1]-initial_s>speed*4
    vehicle_w,vehicle_l,vehicle_h=json.loads((car/'wlh.json').read_text())
    ego_dims=(1.85,4.8,1.6)
    params,_=torch.load(scene/'scene.pth',map_location='cpu',weights_only=False)
    xyz=params[1].detach().numpy();sem=params[4].detach().numpy().argmax(axis=-1);raw=params[7].detach().numpy().reshape(-1)
    opacity=1/(1+np.exp(-np.clip(raw,-50,50)));static=xyz[(sem>1)&(sem!=10)&(opacity>.8)];del params
    def state_at(s,v):return np.array([np.interp(s,arc,xy[:,0]),np.interp(s,arc,xy[:,1]),np.interp(s,arc,yaw),v],dtype=float)
    def overlap_count(T,dims):
        w,l,h=dims;inv=np.linalg.inv(T);q=static@inv[:3,:3].T+inv[:3,3]
        return int(((np.abs(q[:,0])<l/2)&(q[:,1]>-h)&(q[:,1]<0)&(np.abs(q[:,2])<w/2)).sum())
    def rollout(brake):
        model=namespace['IDM'](v0=max(speed,10.),s0=4.,T=1.5,a=2.,b=4.,delta=4.,lookahead_path_length=500,lead_distance_threshold=1.)
        ego_s=initial_s;ego_speed=speed;ego_accel=0.;follower=torch.tensor(state_at(initial_s-20,speed),dtype=torch.float32)
        rows=[]
        for step in range(41):
            t=step*dt;ego=state_at(ego_s,ego_speed);fol=follower.detach().numpy().astype(float)
            assert np.isfinite(ego).all() and np.isfinite(fol).all()
            idx=int(np.argmin(np.abs(times-(start+t))));err=float(abs(times[idx]-(start+t)))
            assert err<.055
            e_y,e_ground=ground_y(poses,height,ego[0],ego[1]);f_y,f_ground=ground_y(poses,height,fol[0],fol[1])
            eT=matrix(ego,e_y);fT=matrix(fol,f_y)
            source_actor=[]
            for actor,b2w in fronts[idx]['dynamics'].items():
                vertices=np.asarray(metadata['verts'][actor]);world=(np.asarray(b2w)@np.c_[vertices,np.ones(len(vertices))].T).T
                poly=MultiPoint([(float(p[0]),float(p[2])) for p in world]).convex_hull
                source_actor.append({'id':actor,'pose':b2w,'ego_overlap':bool(poly.intersects(footprint(eT,*ego_dims))),
                                     'follower_overlap':bool(poly.intersects(footprint(fT,vehicle_w,vehicle_l,vehicle_h)))} )
            count_e=overlap_count(eT,ego_dims);count_f=overlap_count(fT,(vehicle_w,vehicle_l,vehicle_h))
            boxes_intersect=bool(footprint(eT,*ego_dims).intersects(footprint(fT,vehicle_w,vehicle_l,vehicle_h)))
            rows.append({'step':step,'time':t,'ego':ego.tolist(),'follower':fol.tolist(),'ego_body_to_world_approx':eT.tolist(),
              'follower_body_to_world':fT.tolist(),'ego_ground_nearest_index':e_ground,'follower_ground_nearest_index':f_ground,
              'source_frame_index':idx,'source_time_error_s':err,'source_actors':source_actor,
              'ego_static_points':count_e,'follower_static_points':count_f,'ego_follower_bev_overlap':boxes_intersect,
              'coarse_collision_gate':count_e<=100 and count_f<=100 and not boxes_intersect and not any(a['ego_overlap'] or a['follower_overlap'] for a in source_actor)})
            if step==40:break
            neighbors=namespace['constant_headaway'](torch.tensor(ego[None,:],dtype=torch.float32),num_steps=20,dt=dt)
            follower=model.update(follower,path,dt,neighbors)
            if brake and step>=5:
                ego_accel=max(-3.,ego_accel-.5)
                ego_speed=max(0.,ego_speed+ego_accel*dt)
            ego_s+=ego_speed*dt
        return rows
    steady=rollout(False);braking=rollout(True)
    for data in (steady,braking):
        speeds=np.array([r['follower'][3] for r in data]);assert np.isfinite(speeds).all()
    response=float(steady[-1]['follower'][3]-braking[-1]['follower'][3])
    collision_failures={name:sum(not x['coarse_collision_gate'] for x in rows) for name,rows in [('steady',steady),('braking',braking)]}
    assert response>0,'IDM did not respond to ego braking'
    result={'status':'screened','test_data_used':False,'optimizer_updates':0,'scene':'nuScenes TRAIN scene-0071',
      'controller_sha256':hashlib.sha256(code.encode()).hexdigest(),'original_idm_extraction':'unchanged AST, explicit imports',
      'start_index':index,'start_timestamp':start,'initial_speed_mps':speed,'follower_initial_route_gap_m':20.,
      'response_final_speed_difference_mps':response,'spline_sigma_m':.03,'max_centerline_deviation_m':max_deviation,'ego_brake_jerk_limit_mps3':5.,'collision_failed_frames':collision_failures,
      'coarse_screen_passed':all(v==0 for v in collision_failures.values()),'states':{'steady':steady,'braking':braking},
      'scope':'camera-center proxy as ego body; route follows recorded camera center; original actor log-replayed, added car IDM. Nearest-camera ground and static Gaussian heuristic; no map, tire contact, full actor response, sensor fidelity or training qualification.'}
    out.mkdir(parents=True,exist_ok=False);(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='states'}),flush=True)

if __name__=='__main__':main()
