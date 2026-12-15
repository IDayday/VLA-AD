"""Construct new edits only on identified ego tasks, prior to world model inference."""
import numpy as np
import shapely
from shapely.geometry import Point,LineString
from templates import VEHICLES,static,moving,on_line,approach_extension,departure_edge,make_event
from extension_events import follow,PROPS,T
from geometry import EGO_FRONT,heading,rotation,angle_difference
from plan_expert import footprints,ego_boxes,REPLAY_TIMES
from event_motion import actor_pose
from common import *
from inventory import contexts
from collections import defaultdict
from bisect import insort
from deficit_windows import nearest

def make(h,r,code,trial):
    m=h.scene.road
    scene=h.scene
    seed=int(hashlib.sha256((r['token']+code+str(trial)).encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed)
    s=h.speed
    car,size=VEHICLES[seed%3]
    sign=(-1,1)[seed%2]
    event=dict(kind=code,speed_limit=h.limit,choice='open',clear_after_s=6.4)
    if code in ('C-2','V-2','C-5'):
        lanes=[x for x in h.cross_traffic if 8<x[3]<34 and h.conflict_time(x[3])<5.7]
        if not lanes:return
        key,line,at,d=lanes[seed%len(lanes)]
        time=h.conflict_time(d)
        margin=(-1.85,-.4,.55,2.)[(int(r['token'][-3:],16)+trial)%4]
        arrival=max(.55,time+margin)
        line,extra=approach_extension(m,line)
        at+=extra
        speed=min(float(rng.uniform(3.,7.)),(at-.2)/(arrival+.85))
        if speed<1.7 or at+1.6>line.length:return
        # Stop at the end of a short centerline with a smooth speed transition.
        dist=np.clip(at+(T-arrival)*speed,0,line.length)
        points=on_line(line,dist)
        angles=np.unwrap([np.arctan2(*(m.direction(line,float(x))@scene.basis)[::-1]) for x in dist])
        actor=moving('crossing',car,T,scene.local_xy(points),size,angles,'crossing the junction in front of the turning vehicle')
        return dict(event,distance=d,road_feature='ego_turn_cross_traffic',cross_lane=key,
                    ego_turn_deg=r['turn_deg'],arrival_offset_s=arrival-time,clearance_hint_s=arrival+3/speed),[actor]
    if code in ('V-3','V-10'):
        if not (r['lane_change'] if code=='V-3' else r['merge_task']):return
        # Take the actual destination lane, place a slow leader there.
        p,x=h.at(max(0.,h.arc[-1]-2.))
        forward=np.array([np.cos(x),np.sin(x)])@scene.basis.T
        lane=m.lane_at(Point(scene.world_xy(p)),forward)
        if lane is None or h.lane is None or lane.key==h.lane.key:return
        if code=='V-3' and lane.group!=h.lane.group:return
        if code=='V-10' and lane.group==h.lane.group:return
        line=lane.center
        entry=line.project(Point(scene.origin_xy))
        available=line.length-entry
        if available<6:return
        speed=float(max(1.,min(.50*s,4.5)))
        at=entry+min(available-2.,rng.uniform(7.,20.) if code=='V-3' else rng.uniform(2.,10.))
        dist=np.clip(at+T*speed,0,line.length)
        if dist[35]-dist[28]<.9:return
        xy=scene.local_xy(on_line(line,dist))
        if np.linalg.norm(xy[35])>31:return
        yaw=np.unwrap([np.arctan2(*(m.direction(line,float(z))@scene.basis)[::-1]) for z in dist])
        d=h.path.project(line.interpolate(at))
        actor=moving('target_leader',car,T,xy,size,yaw,'travelling in the lane that the camera vehicle is entering')
        return dict(event,distance=max(6.,d),road_feature='ego_entry_target_leader',target_lane=lane.key),[actor]
    if code=='V-8':
        # No invented replacement navigation command. Block a competing movement
        # while preserving the mapped turn and the original direction instruction.
        if abs(r['turn_deg'])<36 or abs(r['turn_deg'])>130 or not r['junction']:return
        turn=np.flatnonzero(np.abs(np.unwrap(h.poses[:,2]))>.21)
        if not len(turn):return
        d=float(h.arc[turn[0]]-1.)
        if not 8<=d<=26:return
        edge=departure_edge(h,d,sign)
        if not edge:return
        point,angle=h.at(d,edge[0]*edge[1])
        symbol='no_u_turn' if trial%2==0 else ('no_right_turn' if r['turn_deg']>0 else 'no_left_turn')
        return dict(event,distance=d,road_feature='retain_allowed_navigation',restricted_turn=symbol),[static('sign',symbol,point,angle+np.pi)]
    if code=='C-8':
        if 'on_carpark' not in r['tags']:return
        d=float(min(h.arc[-1]-1.,rng.uniform(8,15)))
        if d<7:return
        p,a=h.at(d)
        speed=rng.uniform(.6,1.2)
        retreat=np.clip((T+1.5)*speed,0.,4.2)
        xy=p+np.outer(sign*(4.8-retreat),[-np.sin(a),np.cos(a)])
        car_actor=moving('reversing',car,T,xy,size,np.full_like(T,a+sign*np.pi/2),'reversing slowly out of a parking space')
        return dict(event,distance=d,road_feature='carpark_reverse_egress'),[car_actor]
    if code in ('I-3','I-1','I-2'):
        d=float(min(h.arc[-1]-6.,max(15.,s*rng.uniform(2.65,4.25))))
        if not 14.<d<38 or h.lane is None:return
        offset=sign*float(rng.uniform(.0,1.35))
        p,a=h.at(d,offset)
        if code=='I-3':
            obj=static('broken',car,p,a+sign*.10,size)
            obj['appearance_action']='broken down at a slight angle obstructing the lane'
            actors=[obj]
        elif code=='I-1':
            prop=list(PROPS)[seed%len(PROPS)]
            obj=static('debris',prop,p,a)
            obj.update(category='generic_object',size=PROPS[prop][0])
            actors=[obj]
        else:
            actors=[static('barrier','barrier',p,a+np.pi/2)]
            q,qyaw=h.at(d-3,offset+sign*.85)
            actors.append(static('cone','cone',q,qyaw))
        return dict(event,distance=d,road_feature='obstruction_with_preview',offset_m=offset),actors
    if code in ('R-1','R-2','R-3','R-4','C-7','V-6','C-1','C-3','V-1','C-4','V-9'):
        return make_event(h,r,code,rng,alternative=trial)

def check_history(h,actors):
    t=REPLAY_TIMES
    scene=h.scene
    frames=scene.frames[max(0,scene.index-16):scene.index+1]
    stamps=(np.array([f['timestamp'] for f in frames])-scene.time_us)/1e6
    positions=scene.local_xy([f['ego2global_translation'][:2] for f in frames])
    angles=np.unwrap([angle_difference(heading(rotation(f['ego2global_rotation'])),scene.yaw) for f in frames])
    past=t[t<=0]
    ego=ego_boxes(np.stack([np.interp(past,stamps,v) for v in (*positions.T,angles)],axis=-1))
    boxes=[]
    for actor in actors:
        b=footprints(actor_pose(actor,t),*actor['size'][:2])
        if np.any(shapely.intersects(ego,b[:len(ego)])) or any(np.any(shapely.intersects(b,other)) for other in boxes):return False
        boxes.append(b)
    for data,valid,category in h.scene.background(t).values():
        if category not in ('vehicle','pedestrian','bicycle') or not valid.any():continue
        idx=valid & (np.abs(data[:,1])<28) & (data[:,0]>-16) & (data[:,0]<65)
        if not idx.any():continue
        b=footprints(data[idx,:3],data[idx,3:4],data[idx,4:5])
        if any(np.any(shapely.intersects(b,other[idx])) for other in boxes):return False
    return True

def jobs():
    prior=list(lines(ROOT/'reuse.jsonl'))
    taken=defaultdict(list)
    same=defaultdict(list)
    for r in prior:
        insort(taken[r['session']],r['t0_us'])
        insort(same[r['session'],r['event']['kind']],r['t0_us'])
    pool=defaultdict(list)
    counts=Counter()
    for r in contexts():
        if nearest(taken[r['session']],r['t0_us'])<2000000:continue
        s=r['speed'];a=abs(r['turn_deg']);tags=' '.join(r['tags'])
        if s<.3 or s>15:continue
        buckets=[]
        if r['junction'] and a>=32 and r['progress_m']>14:
            if r['turn_deg']>32 and (r['command']==0 or 'starting_left_turn'in tags):buckets.append('C-2')
            if 'V-2'in r['roles']:buckets.append('V-2')
            buckets+=['C-5','V-8']
        if r['merge_task'] and 'V-10' in r['roles']:buckets.append('V-10')
        if r['lane_change']:buckets.append('V-3')
        if 'C-8' in r['roles']:buckets.append('C-8')
        if a<15 and not r['junction'] and 4.2<s<11.5 and not r['front'] and r['progress_m']>24:
            buckets+=['I-3','I-1','I-2']
        if 'R-1' in r['roles'] and 'pickup_dropoff' in tags:buckets.append('R-1')
        if 'C-4' in r['roles'] and not r['front']:buckets.append('C-4')
        if 'V-1' in r['roles'] and not r['front']:buckets.append('V-1')
        if 'V-9' in r['roles']:buckets.append('V-9')
        for c in buckets:
            gap=nearest(taken[r['session']],r['t0_us'])
            if nearest(same[r['session'],c],r['t0_us'])<7000000:continue
            score=1.35*(gap<4e6)+.1*r['active_vehicles']+.6*(r['front']>0)+.1*abs(s-5.5)
            if c=='C-2':score-=.7*('starting_left_turn' in tags)
            if c=='V-8':score-=.7*(r['command'] in (0,2))
            noise=int(hashlib.sha256((c+r['token']).encode()).hexdigest()[:8],16)/2**32
            pool[c].append((score+noise*1.1,r))
    for c,values in pool.items():
        order=[];later=[];hist=defaultdict(list)
        for _,r in sorted(values,key=lambda x:x[0]):
            ts=hist[r['session']]
            if nearest(ts,r['t0_us'])>=7000000:
                insort(ts,r['t0_us']);order.append(r)
            else:later.append(r)
        counts[c]=dict(spaced=len(order),total=len(values))
        emit(ROOT/'probes'/f'{c}.jsonl',order+later)
    save_json(REC/'probe-capacity.json',counts)
    print(counts,flush=True)
if __name__=='__main__':jobs()
