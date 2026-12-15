"""Check initial speed, turn direction and endpoint bias against held-out recorded motion."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
from cohorts import TASK,BASE

def yaw(q):
    w,x,y,z=q
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))

def wrap(theta):
    return np.arctan2(np.sin(theta),np.cos(theta))

def audit(log_rows):
    frames=pickle.loads(Path(log_rows[0][0]['raw_path']).read_bytes())
    stats=[]
    for case,model,pred in log_rows:
        idx=case['frame_index']
        now=frames[idx]
        future=frames[idx+8]
        seconds=(future['timestamp']-now['timestamp'])/1e6
        if abs(seconds-4)>.3:
            continue
        turns=wrap(yaw(future['ego2global_rotation'])-yaw(now['ego2global_rotation']))
        plan=np.array(json.loads(pred.read_text())['plans'])
        velocity=now['ego_dynamic_state'][0]
        command=int(np.argmax(now['driving_command']))
        for endpoint,first in zip(plan[:,-1],plan[:,0]):
            stats.append((model,command,abs(first[0]*2-velocity),np.rad2deg(turns),np.rad2deg(endpoint[2]),
                          float(np.linalg.norm(endpoint[:2])),float(np.linalg.norm(np.subtract(now['ego2global_translation'][:2],future['ego2global_translation'][:2])))))
    return stats

if __name__=='__main__':
    logs=defaultdict(list)
    for model in ['1.5','edge-single']:
        for plan in (BASE/'formal').glob(f'*-{model}-test-*/plan.json'):
            staged=json.loads(plan.read_text())
            for i,c in enumerate(staged['cases']):
                ranks=staged['ranks']
                pred=plan.parent/f'rank-{i%ranks:02}'/'predictions'/f'{i//ranks:06}.json'
                logs[c['log_name']].append((c,model,pred))
    with ThreadPoolExecutor(4) as pool:
        df=pd.DataFrame([r for rows in pool.map(audit,logs.values()) for r in rows],
             columns=['model','cmd','v_error','yaw_gt','yaw_pred','distance_pred','distance_gt'])
    results={}
    for name,g in df.groupby('model'):
        turning=g[(abs(g.yaw_gt)>=15)&(g.distance_gt>=3)]
        results[name]=dict(n=len(g),median_v_error=g.v_error.median(),turn_n=len(turning),
                same_sign=float((turning.yaw_gt*turning.yaw_pred>0).mean()),
                under_half=float((turning.yaw_pred/turning.yaw_gt<.5).mean()),
                actual_abs_deg=turning.yaw_gt.abs().median(),pred_abs_deg=turning.yaw_pred.abs().median(),
                median_distance_error=(g.distance_pred-g.distance_gt).median())
    (TASK/'work/trajectory_audit.json').write_text(json.dumps(results,indent=2))
