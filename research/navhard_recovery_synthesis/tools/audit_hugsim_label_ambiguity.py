"""Expose identical decision inputs with different counterfactual futures."""
import json
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parents[1]
src=R/'operations/hugsim_front_leader_interaction_20261125/results/summary.json'
audit=R/'operations/hugsim_front_leader_render_probe_20261125/CONSISTENCY_AUDIT.json'
output=R/'operations/hugsim_front_leader_render_probe_20261125/LABEL_AMBIGUITY_AUDIT.json'

def camera_center_local_trajectory(rows):
    initial=np.asarray(rows[0]['ego'],dtype=float);yaw=initial[2]
    route=[]
    for row in rows[5:41:5]:
        state=np.asarray(row['ego'],dtype=float);dx,dz=state[:2]-initial[:2]
        forward=np.sin(yaw)*dx+np.cos(yaw)*dz
        left=-np.cos(yaw)*dx+np.sin(yaw)*dz
        heading=np.arctan2(np.sin(-(state[2]-yaw)),np.cos(-(state[2]-yaw)))
        route.append([float(forward),float(left),float(heading)])
    return np.asarray(route)

def main():
    d=json.loads(src.read_text());a=json.loads(audit.read_text())
    assert d['status']=='screened' and a['status']=='passed_component_consistency'
    assert all(v==0 for v in a['initial_branch_changed_pixels'].values())
    steady=d['states']['steady'];braking=d['states']['braking']
    assert steady[0]['ego']==braking[0]['ego'] and steady[0]['vehicle']==braking[0]['vehicle']
    p=camera_center_local_trajectory(steady);q=camera_center_local_trajectory(braking)
    assert p.shape==q.shape==(8,3) and np.isfinite(p).all() and np.isfinite(q).all()
    displacement=np.linalg.norm(p[:,:2]-q[:,:2],axis=1)
    assert displacement[-1]>0
    out={'status':'input_label_ambiguity_detected','time_s':0.,'identical_initial_four_camera_pixels':True,
       'identical_initial_ego_and_vehicle_states':True,'future_camera_center_poses_steady':p.tolist(),
       'future_camera_center_poses_braking':q.tolist(),'future_position_difference_m':displacement.tolist(),
       'final_position_difference_m':float(displacement[-1]),'training_accepted':False,
       'interpretation':'Different unobserved future lead actions can yield valid multimodal futures; treating both as deterministic labels for identical observations creates ambiguity. Do not use the shared initial frame to claim the lead braking was observed.',
       'limitations':'Camera-center trajectory proxy, not NAVSIM rear-axle targets; scenario lacks map, contact and image-realism qualification.'}
    with output.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in out.items() if not k.startswith('future_camera_center')}))

if __name__=='__main__':main()
