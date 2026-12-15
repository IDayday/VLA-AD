"""Derive independent motion and object checks. Never pass these features to Super."""
import pickle,math,sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from base import *
sys.path.insert(0,str(ROOT.parent/'1127-batch4-edge-navsim-posttraining/code'))
from prepare import global_planar,local_poses

def signals(r):
    sim=r['group']!='A'
    if sim:
        blob=(SIM/'navsim_logs'/r['partition']/r['file']).read_bytes()
        assert sha(blob)==r['source_sha']
        fs=pickle.loads(blob)[:12]
        assert fs[3]['log_token']==r['token'] and len(fs)==12
        ts=np.array([x['timestamp'] for x in fs])
        assert np.all(np.diff(ts)==500000)
        world=np.asarray([global_planar(x) for x in fs])
        poses=local_poses(world,world[3]).astype(float)
        xy=poses[2:,:2]
        angle=np.rad2deg(np.unwrap(poses[3:,2]))
        ann=fs[3]['anns']
        boxes=np.array(ann['gt_boxes']).reshape(-1,7)
        names=np.asarray(ann['gt_names'])
        # A broad forward corridor tests plausibility, not object identity or visibility.
        front=(boxes[:,0]>=0)&(boxes[:,0]<=60)&(np.abs(boxes[:,1])<=5)
        car=front&(names=='vehicle')
        other=dict(near_car=bool(car.any()),car_distance=round(float(boxes[car,0].min()),2) if car.any() else None,
                   cone=bool((front&(names=='traffic_cone')).any()),red_t0=any(bool(x[1]) for x in fs[3]['traffic_lights']),
                   nav=int(np.argmax(fs[3]['driving_command'])),corrected=r['corrected']=='True',recover=r['tag_recovery']=='True')
        other.update({k:round(float(r[k]),3) for k in ['yaw0','yaw4','lat0','lat4','jump']})
        other['road_delta']=round(float(angle[-1])-other['yaw4']+other['yaw0'],2)
        other['main']=r['main']
        assert ('left' if angle[-1]>12 else 'right' if angle[-1]<-12 else 'straight')==r['steer']
    else:
        obs,tr=pickle.loads((B/'work/input'/(r['log_name']+'.pkl')).read_bytes())
        a=tr[r['frame_index']]
        assert a.shape==(80,7)
        xy=a[10:56:5,:2].astype(float)
        rot=Rotation.from_quat(a[15:56:5,3:]).as_matrix()
        angle=np.rad2deg(np.unwrap(np.arctan2(rot[:,1,0],rot[:,0,0])))
        other={'late_speed':round(float(np.linalg.norm(np.diff(a[55:,:2],axis=0),axis=1).sum()/2.4),2),'main':'navsim'}
    v=np.linalg.norm(np.diff(xy,axis=0),axis=1)*2
    assert len(v)==9 and len(angle)==9
    if sim:assert abs(float(r['speed'])-v[0])<.001
    # Use the first and last one-second averages, and reject mixed changes.
    dv=v[7:].mean()-v[1:3].mean()
    seconds=np.r_[v[0],v[1:].reshape(4,2).mean(axis=1)]
    trend='mixed'
    if abs(dv)>=1.5 and min(np.diff(seconds)*np.sign(dv))>=-.3:
        trend='up' if dv>0 else 'down'
    elif max(v)<.35:trend='still'
    elif max(v)-min(v)<=.7:trend='stable'
    return dict(token=r['token'],parent=r['parent'],group=r['group'],trend=trend,
        speeds=v.round(3).tolist(),yaw=angle.round(3).tolist(),distance=round(float(v[1:].sum()/2),3),
        xy=xy[1:].round(3).tolist(),**other)
if __name__=='__main__':
    rows=read(DATA/'roster.json')
    with ThreadPoolExecutor(max_workers=4) as pool: facts={x['token']:x for x in pool.map(signals,rows)}
    assert len(facts)==1234
    dump(DATA/'motion.json',facts)
    from collections import Counter
    for g in 'ABC':print(g,Counter(x['trend'] for x in facts.values() if x['group']==g))
