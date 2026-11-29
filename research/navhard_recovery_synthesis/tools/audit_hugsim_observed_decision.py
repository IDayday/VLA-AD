"""Check observable history and held-apart 4-second diagnostic future labels."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

R=Path(__file__).resolve().parents[1]
base=R/'operations/hugsim_front_leader_observed_6s_render_20261125'
states=R/'operations/hugsim_front_leader_observed_6s_smooth_v3_20261125/results/summary.json'

def trajectory(rows,decision):
    initial=np.asarray(rows[decision]['ego'],dtype=float);yaw=initial[2];out=[]
    for k in range(decision+5,decision+41,5):
        p=np.asarray(rows[k]['ego'],dtype=float);dx,dz=p[:2]-initial[:2]
        out.append([float(np.sin(yaw)*dx+np.cos(yaw)*dz),float(-np.cos(yaw)*dx+np.sin(yaw)*dz),
                    float(np.arctan2(np.sin(-(p[2]-yaw)),np.cos(-(p[2]-yaw))))])
    x=np.asarray(out);assert x.shape==(8,3) and np.isfinite(x).all();return x

def main():
    d=json.loads((base/'results/summary.json').read_text());a=json.loads((base/'CONSISTENCY_AUDIT.json').read_text());world=json.loads(states.read_text())
    assert d['status']=='passed_component_render' and a['status']=='passed_component_consistency'
    idx={(x['branch'],x['step'],x['camera']):x for x in d['records']}
    decision=20;history=[5,10,15,20];future=list(range(25,61,5));assert len(future)==8
    samples={};differences=[]
    for step in history:
        left=np.asarray(Image.open(idx[('steady',step,'CAM_FRONT')]['rgb_path'])).astype(np.int16)
        right=np.asarray(Image.open(idx[('braking',step,'CAM_FRONT')]['rgb_path'])).astype(np.int16)
        delta=np.abs(left-right);differences.append({'step':step,'time_s':step/10.,'changed_pixels_gt3':int((delta.max(axis=2)>3).sum()),'mean_abs_channel_difference':float(delta.mean())})
    assert differences[-1]['changed_pixels_gt3']>0
    for branch in ('steady','braking'):
        rows=world['states'][branch];now=rows[decision];leader=np.asarray(now['vehicle']);ego=np.asarray(now['ego']);target=trajectory(rows,decision)
        inputs=[]
        for step in history:
            rec=idx[(branch,step,'CAM_FRONT')];assert rec['time_s']<=2 and rec['source_frame_index']<=now['source_frame_index']
            inputs.append({'time_s':rec['time_s'],'image_path':rec['rgb_path'],'ego_state':rec['ego_state'],
                           'vehicle_state':rec['vehicle_state'],'source_frame_index':rec['source_frame_index']})
        samples[branch]={'history':inputs,'decision_time_s':2.,'ego_speed_mps':float(ego[3]),
           'vehicle_speed_mps':float(leader[3]),'center_distance_m':float(np.linalg.norm(leader[:2]-ego[:2])),
           'future_camera_center_pose_2hz':target.tolist()}
    diff=np.linalg.norm(np.asarray(samples['steady']['future_camera_center_pose_2hz'])[:,:2]-np.asarray(samples['braking']['future_camera_center_pose_2hz'])[:,:2],axis=1)
    result={'status':'observed_decision_diagnostic','decision_time_s':2.,'history_frames':4,'future_steps':8,
      'future_sampling_s':.5,'front_history_differences':differences,'samples':samples,'future_position_difference_m':diff.tolist(),
      'training_accepted':False,'test_data_used':False,
      'limitations':'Image differences may reflect both ego and car motion; they do not by themselves prove brake intent. Camera-center proxy is not a rear-axle NAVSIM target. No HD map, exact contact, all-actor interaction, or ground-truth visual fidelity.'}
    with (base/'OBSERVED_DECISION_AUDIT.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)

if __name__=='__main__':main()
