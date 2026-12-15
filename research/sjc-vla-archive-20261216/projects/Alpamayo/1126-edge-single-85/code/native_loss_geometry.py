"""Compare v023 waypoints to recorded four-second motion for offline error interpretation."""
from collections import defaultdict
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

from checkpoint import TASK,read,save,digest
from native_loss_audit import RAW,RECORD,NC,DAC,DDC,TLC,EP,ROUTES

def yaw(q):
    w,x,y,z=q
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))

def wrap(angle):
    return np.arctan2(np.sin(angle),np.cos(angle))

def residuals(scene,frames):
    i=scene['frame_index']
    start=frames[i]
    assert start['token']==scene['token']
    if i+8>=len(frames):return []
    end=frames[i+8]
    if abs((end['timestamp']-start['timestamp'])/1e6-4)>.05:return []
    start_yaw=yaw(start['ego2global_rotation'])
    end_yaw=yaw(end['ego2global_rotation'])
    displacement=np.asarray(end['ego2global_translation'][:2])-np.asarray(start['ego2global_translation'][:2])
    c,s=np.cos(start_yaw),np.sin(start_yaw)
    true_xy=np.array([c*displacement[0]+s*displacement[1],-s*displacement[0]+c*displacement[1]])
    angle=wrap(end_yaw-start_yaw)
    tangent=np.array([np.cos(angle),np.sin(angle)])
    normal=np.array([-np.sin(angle),np.cos(angle)])
    result=read(RAW/'predictions'/(scene['token']+'.json'))
    assert result['token']==scene['token']
    rows=[]
    for seed,plan in zip(result['seeds'],result['plans'],strict=True):
        if plan is None:continue
        x,y,a=plan[-1]
        error=np.array([x,y])-true_xy
        rows.append((scene['token'],seed,int(np.argmax(start['driving_command'])),np.linalg.norm(true_xy),
                     np.rad2deg(angle),np.rad2deg(wrap(a)),float(error@tangent),float(error@normal)))
    return rows

def summarize(group):
    return dict(rows=len(group),tokens=group.token.nunique(),median_absolute_lateral_m=float(group.lateral.abs().median()),
        median_signed_longitudinal_m=float(group.longitudinal.median()),
        behind_2m_pct=float(100*(group.longitudinal < -2).mean()))

def main():
    if int(np.__version__.split('.')[0])==1:
        sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    groups=defaultdict(list)
    for c in read(TASK/'records/native-contract/execution/full-score-locators.json'):
        groups[c['raw_path']].append(c)
    rows=[]
    for path,cases in groups.items():
        with Path(path).open('rb') as source:frames=pickle.load(source)
        for c in cases:rows.extend(residuals(c,frames))
    df=pd.DataFrame(rows,columns=['token','seed','cmd','distance','true_deg','pred_deg','longitudinal','lateral'])
    score_path=RECORD/'v2-paired.csv'
    scores=pd.read_csv(score_path,dtype={'token':str}).dropna(subset=['score'])
    df=df.merge(scores[['token','seed',DAC,EP]],on=['token','seed'],validate='one_to_one')
    moving=df[df.distance>=3]
    turning=moving[moving.true_deg.abs()>=15]
    factor=np.sign(turning.true_deg)*turning.pred_deg
    out=dict(all=summarize(df),moving=summarize(moving),
        moving_dac_fail=summarize(moving[moving[DAC]==0]),moving_dac_pass=summarize(moving[moving[DAC]==1]),
        moving_dac_pass_progress_below_half=summarize(moving[(moving[DAC]==1)&(moving[EP]<.5)]),
        moving_dac_pass_progress_at_least_half=summarize(moving[(moving[DAC]==1)&(moving[EP]>=.5)]),
        turning=dict(rows=len(turning),same_turn_sign_pct=float(100*(factor>0).mean()),
            median_signed_excess_turn_deg=float((factor-turning.true_deg.abs()).median()),
            end_heading_error_over_15deg_pct=float(100*(np.abs(factor-turning.true_deg.abs())>15).mean())))
    for k,name in ROUTES.items():
        g=moving[moving.cmd==k]
        out[name]=dict(dac_fail=summarize(g[g[DAC]==0]),dac_pass=summarize(g[g[DAC]==1]))
    save(RECORD/'loss-geometry.json',dict(acceptance_sha256=digest(RECORD/'ACCEPTED.json'),valid_trajectory_rows=len(scores),
        included_end_time_window_s=[3.95,4.05],moving_min_endpoint_displacement_m=3,observed=out))
if __name__=='__main__':main()
