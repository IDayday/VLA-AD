"""Resumable map-conditioned counterfactual mining. No renderer or queue calls."""
from common import *
from proposals import make,check_history
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from itertools import islice
from collections import defaultdict
from bisect import insort
import argparse,traceback
import numpy as np
import camera,geometry
from geometry import Scene,read_db,rotation,LABEL_TIME
from templates import Host
from prepare_inputs import paths,visible_exposures
from event_motion import actor_pose
from deficit_windows import nearest

def history_views(scene):
    # Evaluate only four causal exposure instants here. Full preflight checks every frame.
    original=camera.VIDEO_TIME
    try:
        camera.VIDEO_TIME=original[list(camera.HISTORY_INDICES)]
        times=scene.time_us+(camera.VIDEO_TIME*1e6).astype('int64')
    finally:camera.VIDEO_TIME=original
    dbs,roots=paths()
    from pathlib import Path as P
    details={}
    with read_db(dbs[scene.log]) as db:
        for cam in geometry.VIEWS:
            source=scene.origin['cams'][cam]
            rows=db.execute('SELECT i.timestamp,i.filename_jpg,e.x,e.y,e.z,e.qw,e.qx,e.qy,e.qz FROM image i JOIN camera c ON i.camera_token=c.token JOIN ego_pose e ON i.ego_pose_token=e.token WHERE c.channel=? AND i.timestamp BETWEEN ? AND ? ORDER BY i.timestamp',
                            (cam,int(times[0])-125000,int(times[-1])+55000)).fetchall()
            ts=np.array([r[0] for r in rows])
            ix=np.searchsorted(ts,times,side='right')-1
            if min(ix)<0 or np.max(times-ts[ix])>112000 or len(set(ix))!=4:raise ValueError('Exposure gap')
            samples=[rows[i] for i in ix]
            files=[roots[scene.log]/P(r[1]).relative_to(scene.log) for r in samples]
            if not all(x.is_file() for x in files):raise FileNotFoundError(cam)
            width,height=camera.image_shape(files[0])
            k=np.diag([832/width,480/height,1])@np.array(source['cam_intrinsic'])
            raw=np.eye(4);raw[:3,:3]=source['sensor2lidar_rotation'];raw[:3,3]=source['sensor2lidar_translation']
            extrinsic=np.array(scene.origin['lidar2ego'])@raw
            poses=[]
            for r in samples:
                a=np.eye(4);a[:3,:3]=rotation(r[5:9]);a[:3,3]=r[2:5]
                poses.append(a@extrinsic)
            details[cam]=dict(files=files,k=k,capture_us=ts[ix],time_us=times,transforms=np.array(poses),
                              distortion=np.array(source['distortion']),lens_to_ego=extrinsic,raw_shape=[width,height])
    return details

def cues(scene,views,actors):
    camera.actor_pose=actor_pose
    proj=camera.regions_for_case(scene,views,actors)
    hits=np.zeros((len(actors),4),bool)
    for cam,b in proj.items():
        boxes=np.array(b)
        areas=np.maximum(0,boxes[:,:,2:]-boxes[:,:,:2]).prod(axis=2)
        for j,bb in enumerate(boxes):
            good=areas[j]>=160
            for k,other in enumerate(boxes):
                if k==j:continue
                overlap=np.maximum(0,np.minimum(bb[:,2:],other[:,2:])-np.maximum(bb[:,:2],other[:,:2])).prod(axis=1)
                good&=overlap<=.35*areas[j]
            hits[j]|=good
    return hits

def run(job):
    code,goal,limit,start,name=job
    out=ROOT/name
    dest=out/(code+'.jsonl')
    checkpoint=out/(code+'.checkpoint.json')
    geometry.road_map=lru_cache(maxsize=4)(geometry.road_map.__wrapped__)
    jobs=list(islice(lines(ROOT/'probes'/(code+'.jsonl')),start,start+limit))
    order=[r for i in range(0,len(jobs),320) for r in sorted(jobs[i:i+320],key=lambda r:(r['map'],r['log'],r['index']))]
    data=[];reasons=Counter();last=defaultdict(list);index=0
    if checkpoint.exists():
        state=read(checkpoint)
        if state['job']!=list(job):raise ValueError('Different restart settings')
        data=state['data'];reasons.update(state['reasons']);index=state['examined']
        for r in data:insort(last[r['session']],r['t0_us'])
    def save():
        save_json(checkpoint,dict(job=job,examined=index,data=data,reasons=reasons))
        emit(dest,data)
        print(code,index,len(data),reasons.most_common(3),flush=True)
    for r in order[index:]:
        if len(data)>=goal:break
        if (index and index%200==0) or (len(data)>0 and len(data)%25==0 and len(data)!=getattr(save,'n',0)):
            save();save.n=len(data)
        index+=1
        if nearest(last[r['session']],r['t0_us'])<7e6:reasons['spacing']+=1;continue
        if code in ('C-2','V-8','C-5','V-2') and abs(r['turn_deg'])>32 and r['command']!=(0 if r['turn_deg']>0 else 2):
            reasons['turn_command']+=1;continue
        try:
            scene=Scene(r['log'],r['index'])
            h=Host(scene);views=None;why='no_geometry'
            for attempt in range(3):
                offer=make(h,r,code,attempt)
                if not offer:continue
                event,actors=offer
                if not check_history(h,actors):why='traffic_overlap';continue
                if views is None:views=history_views(scene)
                mask=cues(scene,views,actors)
                if min(mask.sum(1))<2:why='visibility';continue
                key=f"{code}-{r['token']}s3"+hashlib.sha256(json.dumps(actors,sort_keys=True).encode()).hexdigest()[:10]
                data.append(dict(r,sample_id=key,actors=actors,event=event,stage3_source='new_edit',
                           exposure_mask=mask.tolist(),pose_time_s=LABEL_TIME.tolist(),original_poses_local=h.poses.tolist()))
                insort(last[r['session']],r['t0_us']);break
            else:reasons[why]+=1
        except (OSError,ValueError,IndexError,KeyError) as e:
            label=type(e).__name__;reasons[label]+=1
            if reasons[label]<=2:print('INPUT',code,r['token'],label,str(e)[:130],flush=True)
    save()
    return code,len(data)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('goals',nargs='+')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--limit',type=int,default=2200)
    args=p.parse_args()
    (ROOT/args.name).mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        pending=[pool.submit(run,(s.split('=')[0],int(s.split('=')[1]),args.limit,args.start,args.name)) for s in args.goals]
        for fut in as_completed(pending):print('DONE',fut.result(),flush=True)
