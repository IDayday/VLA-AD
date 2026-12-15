"""Measure candidate motion relative to a controller-validated reference before the original issue."""
from base import *
import numpy as np

def arc(poses):
    return np.r_[0,np.cumsum(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1))]
def motion(poses,tick):
    s=arc(poses)
    v=0 if tick==0 else (s[tick]-s[tick-1])*10
    return s[tick],v

def reference_for(e):
    refs=e['training_references']
    for name,r in refs.items():
        m=r['metrics']
        if m['score']>=.7 and min(m[k] for k in ('drivable_area_compliance','no_at_fault_collisions'))==1:return name,r
    path=WORK3/'evidence'/e['token']/'supplemental-reference.json'
    if path.is_file() and (r:=read(path)['selected']):return 'bounded_reference',r
    return None,None

def compute(t,save=True):
    e=read(WORK3/'evidence'/t/'ready.json');name,ref=reference_for(e)
    if ref is None:return None
    ttc_path=WORK3/'ttc'/f'{t}.json'
    ttc=read(ttc_path)['by_seed'] if ttc_path.exists() else {}
    poses=np.array(ref['poses']);reference_arc=arc(poses)
    candidates={p.parent.name:read(p) for p in (WORK3/'jobs'/t).glob('*/scoring.json')}
    result={'token':t,'reference':name,'ref_score':ref['metrics']['score'],'runs':{}}
    for seed,b in e['trajectories'].items():
        events={k:v for k,v in b['simulated_events'].items() if v is not None}
        tt=ttc.get(seed,{}).get('simulation',{}).get('first_ttc_s',b.get('first_ttc_s'))
        if tt is not None:events['ttc_projection_start_s']=tt
        objective,time=min(events.items(),key=lambda it:it[1]) if events else ('end_of_horizon',4.)
        tick=max(0,round(time*10)-1)
        base=np.array(b['simulated_poses']);base_s=arc(base)
        bs,bv=motion(base,tick); rs,rv=motion(poses,tick); station=base_s[tick]
        normal=np.array([-np.sin(base[tick,2]),np.cos(base[tick,2])])
        def lateral(v,a):
            if station>a[-1]+1e-9:return None
            return float((np.array([np.interp(station,a,v[:,j]) for j in (0,1)])-base[tick,:2])@normal)
        needed_lat=lateral(poses,reference_arc)
        options={}
        for n,rr in candidates.items():
            x=np.array(rr[seed]['simulated_poses']);s,v=motion(x,tick)
            options[n]={'distance_change_m':s-bs,'speed_change_mps':v-bv,
                        'same_station_left_change_m':lateral(x,arc(x)),
                        'distance_to_reference_m':float(np.linalg.norm(x[tick,:2]-poses[tick,:2])),
                        'metrics':rr[seed]['metrics']}
        result['runs'][seed]={'pre_event_s':tick/10,'event':objective,'event_s':time,'base_metrics':b['metrics'],
            'baseline_distance_to_reference_m':float(np.linalg.norm(base[tick,:2]-poses[tick,:2])),
            'reference_distance_change_m':rs-bs,'reference_speed_change_mps':rv-bv,
            'reference_same_station_left_change_m':needed_lat,'versions':options}
    if save:write(WORK3/'reference-feedback'/f'{t}.json',result)
    return result

if __name__=='__main__':
    for t in sys.argv[1:]:
        v=compute(t)
        print(t,'no validated reference' if not v else v['reference'])
