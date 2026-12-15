"""Rebuild time-slot, geometry and component counts from the full NAVTEST population."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
from cohorts import TASK,BASE

def audit():
    rows=defaultdict(list)
    for p in (BASE/'formal').glob('*-1.5-test-*/plan.json'):
        for c in json.loads(p.read_text())['cases']:rows[c['log_name']].append(c)
    records=[]
    for log,cases in rows.items():
        frames=pickle.loads(Path(cases[0]['raw_path']).read_bytes())
        for c in cases:
            idx=c['frame_index']
            f=frames[idx]
            assert f['token']==c['token']
            times=np.array([a['timestamp'] for a in frames[idx-3:idx+1]],dtype=np.int64)
            src=lambda target:times[max(0,np.searchsorted(times,target,side='right')-1)]
            unique=len(set(src(times[-1]-age) for age in [300000,200000,100000,0]))
            half=times[-1]-500000
            old_age=(half-src(half))/1000
            near=min(times,key=lambda t:abs(t-half))
            new_age=abs(half-near)/1000 if abs(half-near)<=50000 else old_age
            delta=np.array(f['ego2global_translation'])-frames[idx-1]['ego2global_translation']
            w,x,y,z=f['ego2global_rotation']
            heading=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            speed=np.dot(delta[:2],[np.cos(heading),np.sin(heading)])*1e6/(times[-1]-times[-2])
            records.append(dict(token=c['token'],log=log,visual_unique=unique,half_error_ms=old_age,
                                corrected_half_ms=new_age,cmd=np.argmax(f['driving_command']),width_fx=f['cams']['CAM_F0']['cam_intrinsic'][0,0],
                                speed=speed,can_speed=f['ego_dynamic_state'][0]))
    data=pd.DataFrame(records)
    assert len(data)==12146 and not data.token.duplicated().any()
    data.to_csv(TASK/'work/observations.csv',index=False)
    metrics={}
    for version in [1,2]:
        for model in ['1.5','edge-single']:
            scores=pd.concat([pd.read_csv(p,dtype={'token':str}) for p in (BASE/'summary'/f'v{version}'/model).glob('TEST-*.csv')])
            assert len(scores)==3*len(data)
            joined=scores.merge(data,on='token',validate='many_to_one')
            failed=joined[joined.score<.7]
            metrics[f'v{version}/{model}']=dict(under70=len(failed),zero=int((scores.score==0).sum()),dac0=int((failed.drivable_area_compliance==0).sum()),
                        nc_lt1=int((failed.no_at_fault_collisions<1).sum()),progress=scores.ego_progress.mean()*100,
                        by_command=joined.groupby('cmd').score.mean().mul(100).to_dict())
    return dict(n=len(data),logs=len(rows),unique_counts=data.visual_unique.value_counts().to_dict(),old_half_bad=int((data.half_error_ms>=250).sum()),
        new_half_bad=int((data.corrected_half_ms>=250).sum()),clock_p95_ms=float(data.corrected_half_ms.quantile(.95)),
        fx_counts=data.width_fx.value_counts().to_dict(),cmd_counts=data.cmd.value_counts().to_dict(),
        speed_diff_abs_median=float((data.speed-data.can_speed).abs().median()),metrics=metrics)

if __name__=='__main__':
    (TASK/'work/audit.json').write_text(json.dumps(audit(),indent=2))
