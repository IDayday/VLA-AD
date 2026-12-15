"""Bounded offline search for the small set without a verified reference."""
from base import *
import numpy as np
from scoring import Scoring

def valid(r):
    return r['score']>=0.7 and all(r[k]==1 for k in ('no_at_fault_collisions','drivable_area_compliance','comfort'))

def main():
    scorer=Scoring()
    for f in sorted((WORK3/'evidence').glob('*/ready.json')):
        e=read(f); refs=e['training_references']
        if any(valid(r['metrics']) for r in refs.values()):continue
        token=e['token']; c=case(token)
        receipt={'token':token,'trials':[],'selected':None}
        for src,ref in refs.items():
            raw=np.vstack([[0.,0.,0.],ref['submitted']])
            time=np.arange(9)*.5
            # Quintic displacement starts with zero velocity and acceleration.
            frac=time/4; blend=frac**3*(10-15*frac+6*frac**2)
            for slow,side in ((.5,0),(.85,0),(.25,0),(0,.25),(0,-.25),(0,.5),(0,-.5),(.5,.35),(.5,-.35)):
                timing=time-slow*time**2/8
                xy=np.column_stack([np.interp(timing,time,raw[:,i]) for i in (0,1)])
                yaw=np.interp(timing,time,np.unwrap(raw[:,2]))
                xy+=side*blend[:,None]*np.column_stack((-np.sin(yaw),np.cos(yaw)))
                d=np.gradient(xy,.5,axis=0)
                heading=np.where(np.linalg.norm(d,axis=1)>.1,np.arctan2(d[:,1],d[:,0]),yaw) if side else yaw
                plan=np.column_stack((xy,heading))[1:]
                s=scorer(c,plan.tolist());m=s['metrics']
                receipt['trials'].append(dict(source=src,slow=slow,side_m=side,metrics=m))
                if valid(m):
                    receipt['selected']={'source':src,'slow':slow,'side_m':side,'submitted':plan.tolist(),'poses':s['simulated_poses'],'metrics':m}
                    break
            if receipt['selected']:break
        write(f.parent/'supplemental-reference.json',receipt)
if __name__=='__main__':main()
