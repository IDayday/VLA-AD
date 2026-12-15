"""Training-side failure audit, holding the single archived trajectory and endpoint identity fixed."""
from collections import defaultdict
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
from checkpoint import TASK,checked,read,save,digest
PARENT='v009-original-large'
sys.path.insert(0,str(checked(PARENT)/'policy'))
from calibrate import poses_in_current,wrap
if int(np.__version__.split('.')[0])==1:sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
def main():
    stage='dev2048';directory=TASK/'records'/PARENT/stage
    cohort=read(directory/'inputs/MANIFEST.json')
    assert cohort['split']=='TUNE'
    bylog=defaultdict(list)
    for part in sorted(cohort['parts']):
        for c in read(directory/'inputs'/part):
            if c['endpoint']:bylog[c['raw_path']].append((Path(part).stem,c))
    rows=[]
    for raw,items in bylog.items():
        frames=pickle.loads(Path(raw).read_bytes())
        for part,c in items:
            i=c['frame_index'];now=frames[i];h=frames[i-3:i+1];future=frames[i+1:i+9];t=c['token']
            assert h[-1]['token']==t and len(future)==8
            gt=poses_in_current(future,now).astype(np.float64)
            plan=read(TASK/'work'/stage/PARENT/part/'predictions'/(t+'.json'))
            assert plan['token']==t and plan['candidate_count']==1
            for seed,p in zip(plan['seeds'],np.asarray(plan['plans']),strict=True):
                d=p[:,:2]-gt[:,:2];co=np.cos(gt[:,2]);si=np.sin(gt[:,2])
                lon=co*d[:,0]+si*d[:,1];lat=-si*d[:,0]+co*d[:,1]
                speed=np.hypot(*now['ego_dynamic_state'][:2])
                rows.append(dict(token=t,seed=seed,command=int(np.argmax(now['driving_command'])),speed=speed,
                      goal_turn=float(gt[-1,2]),gt_dist=float(np.linalg.norm(gt[-1,:2])),dyaw=float(wrap(p[-1,2]-gt[-1,2])),
                      lat4=float(lat[-1]),lon4=float(lon[-1]),lat_mae=float(np.abs(lat).mean()),lon_mae=float(np.abs(lon).mean()),
                      gt_time_error=float(np.abs(np.asarray([f['timestamp']-now['timestamp'] for f in future])/1e6-np.arange(1,9)*.5).max())))
    meta=pd.DataFrame(rows)
    sc=pd.read_csv(directory/'v2-paired.csv',dtype={'token':str})
    df=meta.merge(sc,on=['token','seed'],validate='one_to_one');assert len(df)==len(sc)==2048*3
    allparts={}
    def describe(mask):
        w=df[mask]
        if not len(w):return None
        return dict(trajectories=len(w),unique_tokens=int(w.token.nunique()),fraction=float(len(w)/len(df)),mean=float(100*w.new.mean()),
                    dac=float(w.drivable_area_compliance.mean()),nc=float(w.no_at_fault_collisions.mean()),progress=float(w.ego_progress.mean()),
                    mean_lat_mae_m=float(w.lat_mae.mean()),mean_lon_mae_m=float(w.lon_mae.mean()),
                    lat4_abs_p50_m=float(w.lat4.abs().median()),lon4_abs_p50_m=float(w.lon4.abs().median()),lon4_signed_mean_m=float(w.lon4.mean()),
                    yaw_abs_p50_deg=float(w.dyaw.abs().median()*180/np.pi),zero_fraction=float((w.new<1e-8).mean()))
    for key,mask in {'all':df.new.notna(),'onroad':df.drivable_area_compliance>.99,'offroad':df.drivable_area_compliance<.01,
           'collision':df.no_at_fault_collisions<.99,'left':df.command==0,'straight':df.command==1,'right':df.command==2,
           'stop_gt_1m':df.gt_dist<1,'stop_observed_1mps':df.speed<1,'turn_gt_25deg':df.goal_turn.abs()>np.deg2rad(25),
           'low_progress_no_incident':(df.ego_progress<.5)&(df.drivable_area_compliance==1)&(df.no_at_fault_collisions==1),
           'moving_gt_straight':(df.gt_dist>5)&(df.goal_turn.abs()<np.deg2rad(10))}.items():allparts[key]=describe(mask)
    dest=directory/'diagnostics';dest.mkdir(exist_ok=True);df.to_csv(dest/'rows.csv',index=False)
    save(dest/'SUMMARY.json',dict(status='accepted',source='TUNE only. Human future used by offline diagnosis after trajectory generation.',
        archive=digest(checked(PARENT)/'CHECKPOINT.json'),source_scores=digest(directory/'v2-paired.csv'),groups=allparts,
        max_gt_time_error_seconds=float(df.gt_time_error.max()),p95_gt_time_error_seconds=float(df.gt_time_error.quantile(.95))))
if __name__=='__main__':main()
