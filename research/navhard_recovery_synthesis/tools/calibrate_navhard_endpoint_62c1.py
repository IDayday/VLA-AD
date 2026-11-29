"""TRAIN-only endpoint calibration for NavHard-style 0.5m grid.

NavHard uses human trajectory retrieval; this experimental smooth target with
LQR execution is an approximation, never a claim of identical implementation.
No training examples or NavHard scores are produced.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from qualify_joint_traffic import source, S4, PDMSimulator

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    parent=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_62c1_model_action_acquisition_t3_20261125/results/worlds.json'
    row=json.loads(parent.read_text())['source_row'];_,_,initial,_,_,desired=source(row)
    def simulate(amplitude):
        target=desired[:41].copy();u=np.linspace(0.,1.,41);smooth=3*u*u-2*u*u*u
        left=np.stack([-np.sin(target[:,2]),np.cos(target[:,2])],axis=1)
        target[:,:2]+=amplitude*smooth[:,None]*left
        physical=PDMSimulator(S4).simulate_proposals(target[None],initial)[0]
        delta=physical[-1,:2]-desired[40,:2];yaw=desired[40,2]
        lon,lat=delta@np.asarray([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        dv=np.linalg.norm(physical[-1,3:5])-np.linalg.norm(desired[40,3:5])
        da=np.linalg.norm(physical[-1,5:7])-np.linalg.norm(desired[40,5:7])
        dy=(physical[-1,2]-yaw+np.pi)%(2*np.pi)-np.pi
        return {'amplitude_m':float(amplitude),'lateral_m':float(lat),'longitudinal_m':float(lon),
                'speed_difference_mps':float(dv),'acceleration_norm_difference_mps2':float(da),'heading_difference_deg':float(np.rad2deg(dy))}
    # Freeze candidate grid before observing outcomes; calibrate each reachable endpoint.
    endpoints=[-1.,-.5,0.,.5,1.]; trials=[];outcomes=[]
    lo0,hi0=simulate(-2.),simulate(2.);trials += [lo0,hi0]
    assert lo0['lateral_m']<hi0['lateral_m'],'response is not increasing on bracket'
    for target in endpoints:
        if not lo0['lateral_m']<=target<=hi0['lateral_m']:
            outcomes.append({'target_lateral_m':target,'status':'not_bracketed'});continue
        lo,hi=-2.,2.
        for _ in range(13):
            mid=(lo+hi)/2;v=simulate(mid);trials.append(v)
            if v['lateral_m']<target:lo=mid
            else:hi=mid
        v=simulate((lo+hi)/2);trials.append(v)
        error=v['lateral_m']-target
        outcomes.append({'target_lateral_m':target,'status':'calibrated_endpoint_only' if abs(error)<=.01 else 'calibration_error_exceeds_1cm',**v,
            'lateral_error_m':error,
            'kinematics_screen_approximate':abs(v['speed_difference_mps'])<=1 and abs(v['acceleration_norm_difference_mps2'])<=1 and abs(v['heading_difference_deg'])<=20})
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'summary.json').write_text(json.dumps({'scope':'engineering approximation; no human trajectory retrieval, official EPDMS, collision check, actor rendering or training qualification',
      'scene_id':row['scene_id'],'train_only':True,'target_grid_m':endpoints,'trials':trials,'outcomes':outcomes},indent=2)+'\n')


if __name__=='__main__':main()
