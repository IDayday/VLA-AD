"""Navigation-conditioned motion candidates; full-body replay before native scoring."""
import numpy as np
import shapely
from shapely.geometry import Point,LineString
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from functools import lru_cache
from common import *
from event_motion import actor_pose
from plan_expert import ego_boxes,footprints,CHECK_TIME as T,check_kinematics
from expert import ease,speed_positions
from geometry import EGO_FRONT,EGO_REAR,LABEL_TIME,NAV,read_db
from templates import Host

HARD=('no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','time_to_collision_within_bound')

@lru_cache(4)
def boundary_codes(location):
    with read_db(next((NAV/'maps'/location).glob('*/map.gpkg'))) as db:
        return {str(k):typ for k,typ in db.execute('select fid,boundary_type_fid from boundaries')}

def fit_route(host):
    # Approximate the actual lane path with a spline through the original keyframes.
    p=host.poses
    angle=np.unwrap(p[:,2])
    ix=[0]
    for k in list(range(5,len(p)-1,5))+[len(p)-1]:
        if host.arc[k]-host.arc[ix[-1]]>.49:ix.append(k)
    if len(ix)<3:raise ValueError('short_route')
    arc=host.arc[ix]
    line=CubicSpline(arc,p[ix,:2],bc_type=((1,[1.,0.]),(1,[np.cos(angle[ix[-1]]),np.sin(angle[ix[-1]])])))
    return line,arc[-1]

def follow_route(line,dist,shift=None):
    xy=line(dist)
    tangent=line(dist,1)
    yaw=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    if shift is not None:
        xy+=np.column_stack((-np.sin(yaw),np.cos(yaw)))*shift[:,None]
        yaw+=np.arctan2(np.gradient(shift),np.maximum(.012,np.gradient(dist)))
    return np.column_stack((xy,yaw))

def pdm_path(reference):
    if len(reference)<15 or not np.isfinite(reference).all():return
    ref=np.asarray(reference,float).copy()
    ref[:,2]=np.unwrap(ref[:,2])
    if np.linalg.norm(ref[0,:2])>.15 or abs(ref[0,2])>.12:return
    ts=np.arange(len(ref))*.1
    end=ts[-1]
    smooth=CubicSpline(ts,ref,bc_type='natural')
    out=smooth(T.clip(max=end))
    after=T>end
    if after.any():
        # Short extrapolation of the PDM terminal tangent; always replay to 6.4s.
        vel=smooth(end,1)[:2]
        if np.linalg.norm(vel)<.18:vel=np.zeros(2)
        out[after,:2]+=(T[after]-end)[:,None]*vel
    return out

def leader_speed(h,case):
    """Follow an actual projected leader using a jerk-limited headway controller."""
    if case['event']['kind'] not in ('C-1','V-6','V-10','V-3','V-9'):return
    for actor in case['actors']:
        if actor['category']!='vehicle' or actor['motion']!='waypoints':continue
        other=actor_pose(actor,T)
        points=shapely.points(h.scene.world_xy(other[:,:2]))
        station=shapely.line_locate_point(h.path,points)
        if station[0]<5 or np.percentile(shapely.distance(h.path,points),65)>1.4:continue
        tail=station-EGO_FRONT-actor['size'][0]/2
        lead=np.maximum(0,gaussian_filter1d(np.gradient(station,.05),3))
        for headway in (1.25,1.7,2.1):
            speeds=[max(0.,h.speed)]
            position=accel=0.
            for i in range(len(T)-1):
                v=speeds[-1]
                gap=tail[i]-position
                goal=max(0.,min(h.limit,lead[i]+.42*(gap-2.3-headway*v)))
                target=np.clip((goal-v)*1.15,-3.65,1.95)
                accel+=float(np.clip(target-accel,-.205,.205))
                speeds.append(max(0.,v+accel*.05))
                position+=.025*(v+speeds[-1])
            distance=speed_positions(np.asarray(speeds))
            if min(tail-distance)>1.:
                yield 'headway_'+str(headway),distance

def velocity_options(h,case,line,length):
    v=max(.0,h.speed)
    yield from leader_speed(h,case)
    ctl=case['event'].get('rule_stop_distance')
    kind=case['event']['kind']
    arc=np.interp(T,LABEL_TIME,h.arc)
    if length<2 or v<-.1:return
    yield 'recorded_path',arc
    real_speed=np.maximum(0.,gaussian_filter1d(np.gradient(arc,.05),5,mode='nearest'))
    real_speed+=(v-real_speed[0])*np.exp(-T/.6)
    yield 'smooth_human',speed_positions(np.maximum(real_speed,0.))
    for scale in (.90,.74,.55):
        target=np.minimum(h.limit,np.maximum(1.1,real_speed*scale))
        yield 'adjust_'+str(scale),speed_positions(v+(target-v)*ease(T/2.8))
    for decel in (.5,1.15,1.9,2.7):
        target=max(.9,v-decel*1.85)
        dur=max(1.65,(v-target)*.53)
        u=v+(target-v)*ease(T/dur)
        yield 'follow_'+str(decel),speed_positions(u)
        yield 'recover_'+str(decel),speed_positions(u+(min(h.limit,max(v,4.))-target)*ease((T-max(dur,3.25))/2.8))
    for end in (max(1.85,.50*v),max(2.4,.61*v),max(3.2,.70*v)):
        if end>6.35:continue
        for delay in (0.,.45):
            stop=v*(1-ease((T-delay)/end))
            yield f'hold_{end:.2f}_{delay}',speed_positions(stop)
            if ctl is None:
                for wait in (.55,1.65):
                    restart=delay+end+wait
                    if restart<5.7:
                        target=min(h.limit,max(3.,min(5.2,v)))
                        yield f'resume_{restart:.2f}',speed_positions(stop+target*ease((T-restart)/2.8))
    if v<2.5:
        for pause in (0.,1.,2.):
            for target in (3.2,4.8,6.4):
                target=min(h.limit,target)
                yield f'start_{pause}_{target}',speed_positions(v+(target-v)*ease((T-pause)/3.5))

def adjacent(h):
    base=h.lane
    if base is None:return
    borders={base.left_border,base.right_border}
    for other in h.scene.road.groups[base.group]:
        if other.key==base.key:continue
        shared=borders&{other.left_border,other.right_border}-{'None'}
        if len(shared)!=1:continue
        boundary=next(iter(shared))
        if boundary_codes(h.scene.origin['map_location']).get(boundary)!=0:continue
        front=Point(h.scene.world_xy(h.at(min(15.,h.arc[-1]))[0]))
        s=other.center.project(front)
        if h.scene.road.direction(other.center,s)@h.forward<.93:continue
        pos=h.scene.local_xy(other.center.interpolate(s).coords[0])
        if 2.55<=abs(pos[1])<=4.45:
            yield float(pos[1]),base,other,boundary

def lateral_options(h,case,line,length):
    kind=case['event']['kind']
    if kind not in ('I-3','I-1','I-2','C-7','C-3','R-1','R-2','R-3','R-4','C-4','C-8'):return
    if not h.lane or h.speed<2. or abs(np.ptp(np.unwrap(h.poses[:,2])))>.35:return
    d=float(case['event']['distance'])
    if d<7.:return
    lanes=list(adjacent(h))
    offsets=[(side*delta,None) for side in (-1,1) for delta in (.45,.78)]
    for offset,base,other,boundary in lanes:
        offsets.extend([(np.sign(offset)*1.45,(base,other,boundary)),(offset,(base,other,boundary))])
    for speed_factor in (1.,.86,.70,.50):
        target=max(2.,h.speed*speed_factor)
        u=h.speed+(target-h.speed)*ease(T/max(2.25,(h.speed-target)*.52))
        dist=speed_positions(u)
        if dist[-1]>length+.15 or dist[-1]<d+1.:continue
        for offset,laneset in offsets:
            dur=max(1.80,1.96*abs(offset)**.39)
            for delay in (0.,.6):
                amp=ease((T-delay)/dur)
                clearance=d+(2.8 if kind=='I-1' else 4.5)
                release=float(np.interp(clearance,dist,T))
                can_return=release+dur<=6.4 and release>delay+dur
                if can_return:amp-=ease((T-release)/dur)
                elif abs(offset)<2. and laneset is not None:continue
                shift=offset*amp
                f='return' if can_return else ('bypass' if laneset else 'nudge')
                maneuver=dict(offset_m=float(offset),rejoined=bool(can_return),start_s=delay)
                if laneset:
                    base,other,boundary=laneset
                    maneuver.update(shared_boundary=boundary,start_lane=base.key,target_lane=other.key,
                                    lane_group=base.group,boundary_type=0)
                yield f'{f}_{offset:.2f}_{speed_factor}_{delay}',follow_route(line,dist,shift),maneuver
                if laneset and abs(offset)>2.5 and not can_return:
                    # Move back only after the rear of the ego has cleared the obstruction.
                    restart=max(release,delay+dur+.05)
                    if restart+dur<=6.4:
                        yield f'rejoin_{offset:.2f}_{speed_factor}_{delay}',follow_route(
                            line,dist,shift-offset*ease((T-restart)/dur)),dict(maneuver,rejoined=True)

def scenario(h,case):
    scene=h.scene
    corridor=h.path.buffer(12)
    road=scene.road.drivable(corridor).buffer(.10)
    if case['event']['kind']=='C-8':
        from parking import road_with_parking
        road=road_with_parking(scene,road,corridor)
    shapely.prepare(road)
    actors=[]
    for a in case['actors']:
        b=footprints(actor_pose(a,T),*a['size'][:2])
        margin=.80 if a['category'] in ('pedestrian','bicycle') else .45
        actors.append((b,margin))
    traffic=[]
    for key,(states,valid,category) in scene.background(T).items():
        mask=valid&(states[:,0]>-13)&(states[:,0]<max(h.arc[-1]+13,27))&(abs(states[:,1])<max(14,np.abs(h.poses[:,1]).max()+9))
        if not mask.any():continue
        b=footprints(states[mask,:3],states[mask,3:4],states[mask,4:5])
        traffic.append((mask,b,states[mask,:2],float(np.max(states[mask,3]))))
    return road,actors,traffic

def signals(h,case):
    # Reuse the actual traffic light timeline for every decision time.
    blocked=[]
    seen=set()
    frames=h.scene.frames[h.scene.index:h.scene.index+14]
    for f in frames:
        for fid,status in f['traffic_lights']:
            if not status or str(fid) in seen:continue
            seen.add(str(fid))
            line=h.scene.road.connector_lines.get(str(fid))
            if line is None:continue
            start=Point(line.coords[0])
            d=h.path.project(start)
            if d<EGO_FRONT or d>h.arc[-1]-.1 or h.path.distance(start)>1.9:continue
            if not line.buffer(2.).covers(h.path.interpolate(min(d+3.,h.arc[-1]))):continue
            red=[dict(f['traffic_lights']).get(fid,None) for f in frames]
            ts=np.array([(f['timestamp']-h.scene.time_us)*1e-6 for f in frames])
            state=np.array([v is not None and bool(v) for v in red])
            blocked.append((d,state[np.clip(np.searchsorted(ts,T,side='right')-1,0,len(ts)-1)]))
    return blocked

def replay(h,case,scene_data,signal,poses,info):
    road,actors,traffic=scene_data
    b=ego_boxes(poses)
    margin=99.
    for boxes,min_gap in actors:
        clearance=float(shapely.distance(b,boxes).min())
        if clearance<min_gap:return 'inserted_clearance',None
        margin=min(margin,clearance)
    for mask,other,xy,length in traffic:
        if np.min(np.sum((poses[mask,:2]-xy)**2,axis=1))>(5.7+length*.65)**2:continue
        if np.any(shapely.dwithin(b[mask],other,.30)):return 'background_clearance',None
    world=np.c_[h.scene.world_xy(poses[:,:2]),poses[:,2]+h.scene.yaw]
    wb=ego_boxes(world)
    if not np.all(shapely.covers(road,wb)):return 'off_road',None
    if info:
        if 'target_lane' in info:
            base=h.scene.road.lanes[info['start_lane']]
            other=h.scene.road.lanes[info['target_lane']]
            union=shapely.union(base.polygon,other.polygon).buffer(.08)
            if not np.all(shapely.covers(union,wb)):return 'lane_change_outside_pair',None
            if not info['rejoined'] and not other.polygon.covers(Point(world[-1,:2])):return 'incomplete_bypass',None
        elif not np.all(shapely.covers(h.lane.polygon.buffer(.08),wb)):return 'nudge_crosses_boundary',None
    if signal or 'rule_stop_distance' in case['event'] or h.stop_control_stations:
        stations=shapely.line_locate_point(h.path,shapely.points(world[:,:2]))
        if 'rule_stop_distance'in case['event'] and stations.max()>case['event']['rule_stop_distance']+.10:
            return 'stop_constraint',None
        for d,red in signal:
            passed=np.flatnonzero(stations+EGO_FRONT>=d)
            if len(passed) and red[passed[0]]:return 'red_light',None
        for d in h.stop_control_stations:
            if d<=EGO_FRONT+.4 or d>=h.arc[-1]-.1:continue
            if stations[-1]+EGO_FRONT<d:continue
            prior=(stations+EGO_FRONT>=d-4.)&(stations+EGO_FRONT<=d+.15)
            if not prior.any() or np.min(np.linalg.norm(np.gradient(poses[:,:2],.05,axis=0),axis=1)[prior])>.55:
                return 'unverified_control',None
    return None,margin

def human_metrics(p,h):
    d=np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)
    speed=d/.05
    # 2 Hz positions are interpolated linearly. Check kinematics on source knots.
    coarse=p[::10]
    v=np.diff(coarse[:,:2],axis=0)/.5
    a=np.diff(v,axis=0)/.5
    yaw=np.abs(np.diff(np.unwrap(coarse[:,2]))/.5)
    acceleration=np.linalg.norm(a,axis=1)
    jerk=np.linalg.norm(np.diff(a,axis=0)/.5,axis=1)
    if np.max(acceleration)>4.25 or max(yaw)>.6 or max(jerk)>9 or max(speed)>h.limit+.6 or abs(speed[0]-h.speed)>1.15:return
    return dict(progress_m=float(d.sum()),peak_accel_mps2=float(max(acceleration)),peak_jerk_mps3=float(max(jerk)),
                peak_yaw_rate_rps=float(max(yaw)),rms_accel_mps2=float(np.mean(acceleration**2)**.5))

def summarize(p):
    d=np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)
    return float(d.sum()),float(d[-10:].sum()/.5),float(np.rad2deg(np.unwrap(p[:,2])[-1]-p[0,2]))

def search(h,case,reference,metrics,*,real=False):
    original=h.scene.original(T)
    length=h.arc[-1]
    kind=case['event']['kind']
    line,max_s=fit_route(h)
    stats=Counter()
    candidates=[]
    def offer(name,pose,info=None):
        if pose is None or not np.isfinite(pose).all():return
        if name=='human':m=human_metrics(pose,h)
        else:m=check_kinematics(pose,h)
        if not m:stats['kinematic']+=1;return
        distance,end,turn=summarize(pose)
        if distance>length+1. or distance<.35:stats['range']+=1;return
        if name=='pdm_closed':
            if np.max(shapely.distance(shapely.LineString(h.poses[:,:2]),shapely.points(pose[:,:2])))>.70:
                stats['pdm_route']+=1;return
        if info and info.get('target_lane') and not info['rejoined'] and distance<case['event']['distance']+4.:return
        family=name.split('_')[0]
        progress=min(1.,distance/max(length,1.))
        utility=progress*8.-.32*m['rms_accel_mps2']-.12*abs((info or {}).get('offset_m',0))
        if name=='human':utility+=.36
        if family=='headway':utility+=.48
        if info and info.get('rejoined'):utility+=.25
        candidates.append((utility,name,pose,info,dict(m,end_mps=end,turn_deg=turn,family=family)))
    offer('human',original)
    if not real:
        offer('pdm_closed',pdm_path(reference))
        if case.get('reused_geometry') and 'poses_local' in case:
            poses=np.array(case['poses_local'])
            offer('earlier',CubicSpline(LABEL_TIME,poses)(T))
        for name,stations in velocity_options(h,case,line,max_s):
            if stations[-1]>max_s+.05:continue
            offer(name,follow_route(line,stations))
        if not case.get('relabel_only'):
            for name,poses,info in lateral_options(h,case,line,max_s):offer(name,poses,info)
    if not candidates:return None,{'reason':'no_kinematics','failed':stats}
    env=scenario(h,case);signal=signals(h,case)
    ranked=[];tried=[];families=Counter()
    for utility,name,pose,info,m in sorted(candidates,key=lambda x:-x[0]):
        if families[m['family']]>=2:continue
        if any(np.max(np.linalg.norm(pose[:,:2]-other[:,:2],axis=1))<.18 for other in tried):continue
        error,gap=replay(h,case,env,signal,pose,info)
        if error:stats[error]+=1;continue
        m.update(name=name,maneuver=info,min_edit_margin_m=gap)
        ranked.append((utility,name,pose,m));tried.append(pose);families[m['family']]+=1
        if len(ranked)>=7:break
    valid=[];native={}
    for utility,name,pose,m in ranked:
        label=pose[::2]
        scores=metrics(label)
        native[name]=scores
        if not all(scores.get(key)==1. for key in HARD):
            stats['native_hard']+=1;continue
        # Preserve progress on the navigation route. Native score is a tie-break
        # after full replay, not a licence to accelerate through a conflict.
        value=utility+1.35*scores['pdm_score']+.20*min(m['min_edit_margin_m'],2.)
        valid.append((value,name,pose,dict(m,native_metrics=scores,ordering_value=value)))
        if len(valid)>=3 or (len(valid)>=1 and name=='human'):break
    report=dict(considered=len(candidates),tested=len(native),native=native,failed=stats,
                families=sorted(families),pdm_points=len(reference))
    if not valid:return None,dict(report,reason='no_verified_path')
    value,name,pose,m=max(valid,key=lambda x:x[0])
    if not real and case.get('relabel_only'):
        diff=float(np.max(np.linalg.norm(pose[:,:2]-original[:,:2],axis=1)))
        if name=='human' or diff<.7:return None,dict(report,reason='no_relabel_needed')
    gap=min((float(shapely.distance(ego_boxes(original),b).min()) for b,_ in env[1]),default=None)
    return dict(case,selected=m,poses_local=pose[::2].tolist(),original_poses_local=original[::2].tolist(),
                pose_time_s=LABEL_TIME.tolist(),original_min_edit_gap_m=gap),dict(report,winner=name)
