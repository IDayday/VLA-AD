"""Eight additional kinds of counterfactual hazards in recorded ego coordinates."""
import numpy as np
from shapely.geometry import Point,LineString,MultiPoint
from geometry import EGO_FRONT,heading,rotation,angle_difference
from templates import VEHICLES,moving,static,on_line,on_recorded_route,approach_extension

T=np.arange(-35,33,dtype=float)*.2
PROPS={
    'old_tyre':([.76,.76,.23],'loose dark rubber tyre lying flat on the road'),
    'wooden_crate_01':([.92,.49,.42],'wooden shipping crate with metal fastenings'),
    'plastic_crate_01':([.62,.46,.40],'open plastic storage crate'),
    'cardboard_box_01':([.75,.58,.5],'cardboard carton dropped on the road'),
    'barrel_03':([.64,.64,.93],'upright industrial barrel'),
    'trashbag':([.64,.56,.72],'filled rubbish sack lying on the road'),
    'metal_trash_can':([.55,.55,.7],'metal trash can in the roadway')}


def ease(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def base(h,code,d,feature,**kwargs):
    return dict(kind=code,distance=float(d),speed_limit=h.limit,choice='brake',
                road_feature=feature,clear_after_s=6.6,template_revision=1,**kwargs)


def crossing(h,code,rng,attempt,asset,size):
    scene=h.scene
    road=scene.road
    candidates=[c for c in h.cross_traffic if h.conflict_time(c[3])<4.7]
    if not candidates:return
    key,line,at,d=candidates[(int(rng.integers(len(candidates)))+attempt)%len(candidates)]
    if code=='V-9':
        # A vehicle is already stopped across the route. It stays inside the
        # actual crossing for the full prediction interval.
        at=np.clip(at+rng.uniform(-1.2,1.2),.1,line.length-.1)
        position=scene.local_xy(np.array(line.interpolate(at).coords[0]))
        tangent=road.direction(line,at)@scene.basis
        yaw=float(np.arctan2(tangent[1],tangent[0]))
        actor=static('blocker',asset,position,yaw,size)
        actor['appearance_action']='stopped across the intersection blocking the through lane'
        event=base(h,code,d,'junction_blocked_'+('from_right' if tangent[1]>0 else 'from_left'),cross_lane=key)
        return event,[actor]
    if h.speed<3 or d>33:return
    line,added=approach_extension(road,line)
    at+=added
    # Use the conflicting approach's mapped speed, not the ego lane's limit.
    lane=None
    for s in (max(0.,at-18),max(0.,at-9),0.):
        lane=road.lane_at(line.interpolate(s),road.direction(line,s))
        if lane is not None:break
    if lane is None or not 2.5<=lane.limit<=22.:return
    speed=float(lane.limit*rng.uniform(1.24,1.52))
    arrival=h.conflict_time(d)+float(rng.uniform(-.33,.1))
    if not .55<arrival<3.5:return
    positions=at+(T-arrival)*speed
    # Extend along the road where the mapped approach and exit continue.
    points=np.asarray(line.coords)
    for start in (True,False):
        s=0 if start else line.length
        end=np.array(line.interpolate(s).coords[0])
        direction=road.direction(line,s)*(-1 if start else 1)
        segment=LineString([end,end+direction*100.])
        space=road.drivable(segment.buffer(2.)).buffer(.3)
        for length in (85.,60.,45.,32.,24.,16.,9.,4.):
            outer=end+direction*length
            if space.covers(LineString([end,outer])):
                if start:
                    line=LineString([outer,*line.coords])
                    positions+=length
                else:
                    line=LineString([*line.coords,outer])
                break
    if positions[32]<0 or positions[35]>line.length or line.length-positions[35]<speed*.5:return
    xy=scene.local_xy(on_line(line,positions))
    direction=np.array([road.direction(line,float(np.clip(s,0,line.length)))@scene.basis for s in positions])
    yaw=np.unwrap(np.arctan2(direction[:,1],direction[:,0]))
    if np.ptp(yaw[32:round(35+5*arrival)+1])>.50:return
    event=base(h,code,d,'speeding_crossing_'+('from_left' if xy[35,1]>0 else 'from_right'),
               cross_lane=key,speeding_lane=lane.key,posted_mps=lane.limit,actor_mps=speed,arrival_s=arrival)
    event['clear_after_s']=arrival+1.
    return event,[moving('speeding',asset,T,xy,size,yaw,'travelling fast across the intersection')]


def construct(h,row,code,rng,attempt):
    asset,size=VEHICLES[int(rng.integers(len(VEHICLES)))]
    if code=='V-5' and row.get('speed_profile'):
        return speed_and_slow(h,rng,attempt,asset,size)
    if code=='V-9' and attempt:
        return stalled_in_junction(h,rng,attempt,asset,size)
    if code in ('V-5','V-9'):
        return crossing(h,code,rng,attempt,asset,size)
    return road_event(h,row,code,rng,attempt,asset,size)


def speed_and_slow(h,rng,attempt,asset,size):
    """An overtaking-speed lead driver returns to a low speed in front of ego."""
    v=h.speed
    if h.lane is None or h.limit==13.4 or h.limit>v*1.55 or v>h.limit+.25 or v<6.8:return
    if np.ptp(np.unwrap(h.poses[:41,2]))>.42:return
    top=float(h.limit*rng.uniform(1.12,1.25))
    if top>v+7.6:return
    start=float(rng.uniform(-1.12,-.78))
    initial_speed=max(v-1.,top-8.5)
    remaining=float(rng.uniform(.18,.38)*v)
    # Smooth acceleration just before the observation window, followed by
    # braking. Do not encode instantaneous jumps in position or velocity.
    speed=initial_speed+(top-initial_speed)*ease((T+5.6)/3.95)
    duration=(top-remaining)/float(rng.uniform(3.55,4.4))
    speed-= (top-remaining)*ease((T-start)/duration)
    integral=np.r_[0.,np.cumsum(.1*(speed[1:]+speed[:-1]))]
    center=max(12.,EGO_FRONT+size[0]/2+v*rng.uniform(1.27,2.22),
               integral[35]-integral[13]-v*4.4+8.)
    stations=integral-integral[35]+center
    if stations[-1]>=h.arc[-1] or center>38:return
    xy,yaw=follow(h,stations,np.full_like(T,float(rng.uniform(-.35,.35))))
    road=h.scene.road
    world=h.scene.world_xy(xy)
    if not road.drivable(LineString(world).buffer(3.)).buffer(.15).covers(MultiPoint(world)):return
    # Check that the speeding interval lies on the actual signed lane.
    for idx in (27,28,30):
        lane=road.lane_at(Point(world[idx]),np.array([np.cos(yaw[idx]),np.sin(yaw[idx])])@h.scene.basis.T)
        if lane is None or lane.key!=h.lane.key:return
    measured=float(np.linalg.norm(xy[30]-xy[27])/.6)
    if measured<1.10*h.limit:return
    event=base(h,'V-5',stations[45],'speeding_lead_then_slow',
               speeding_lane=h.lane.key,posted_mps=h.limit,actor_mps=measured,
               speed_window_s=[-1.6,-1.],brake_start_s=start,lead_after_mps=remaining)
    return event,[moving('speeding',asset,T,xy,size,yaw,
                  'moving quickly away in the through lane, then slowing sharply with visible brake lights')]


def stalled_in_junction(h,rng,attempt,asset,size):
    from junction_windows import junctions
    tree=junctions(h.scene.origin['map_location'])
    if not hasattr(h,'junction_spans'):
        spans=[]
        for i in tree.query(h.path,predicate='intersects'):
            inside=h.path.intersection(tree.geometries[i].buffer(-2.))
            for part in getattr(inside,'geoms',[inside]):
                if part.length<4.8:continue
                lo=h.path.project(Point(part.coords[0]))
                hi=h.path.project(Point(part.coords[-1]))
                left=max(lo+1.9,9.,h.speed*h.speed/6.4+7.)
                right=min(hi-1.7,32.,h.arc[-1]-1.)
                if left<right:spans.append((lo,left,right))
        h.junction_spans=spans
    if not h.junction_spans:return
    lo,left,right=h.junction_spans[0]
    if lo<EGO_FRONT+.55:return
    d=left+(right-left)*(.5,.1,.9)[(attempt-1)%3]
    p,a=h.at(d,float(rng.uniform(-.72,.72)))
    a+=float(rng.uniform(-.2,.2))
    event=base(h,'V-9',d,'queue_stopped_inside_junction',junction_entry_m=lo,
               rule_stop_distance=lo-EGO_FRONT-.35)
    obj=static('blocker',asset,p,a,size)
    obj['appearance_action']='a halted vehicle stranded inside the junction ahead'
    return event,[obj]


def follow(h,stations,lateral):
    # Continue the source path backwards using its actual pre-trigger poses.
    frames=h.scene.frames[max(0,h.scene.index-15):h.scene.index+1]
    past=np.c_[h.scene.local_xy([f['ego2global_translation'][:2] for f in frames]),
               [angle_difference(heading(rotation(f['ego2global_rotation'])),h.scene.yaw) for f in frames]]
    history=-np.r_[np.cumsum(np.linalg.norm(np.diff(past[:,:2],axis=0),axis=1)[::-1])[::-1],0.]
    arc=np.r_[history[:-1],h.arc]
    pose=np.vstack([past[:-1],h.poses])
    yaw=np.interp(stations,arc,np.unwrap(pose[:,2]))
    xy=np.column_stack([np.interp(stations,arc,col) for col in pose[:,:2].T])
    xy+=np.column_stack([-np.sin(yaw),np.cos(yaw)])*np.asarray(lateral)[:,None]
    yaw+=np.arctan2(np.gradient(lateral),np.maximum(.1,np.gradient(stations)))
    return xy,yaw


def road_event(h,row,code,rng,attempt,asset,size):
    v=h.speed
    if v<1.5 or v>h.limit+.3:return
    side=int(rng.choice([-1,1])) if not attempt else (-1)**attempt
    d=float(max(v*v/6.1+6.2,min(21.,max(10.,v*rng.uniform(2.,3.6)))+rng.uniform(-1,2)))
    if code=='I-1':
        if d>h.arc[-1]-.6 or h.conflict_time(d)>5.2:return
        kind=str(rng.choice(tuple(PROPS) if row.get('prop_bank') else ['cargo','cone','barrier']))
        offset=float(side*rng.uniform(.08,1.28))
        p,a=h.at(d,offset)
        obj=static('hazard',kind,p,a+float(rng.uniform(-1.3,1.3)))
        if kind in PROPS:
            obj.update(category='generic_object',size=PROPS[kind][0])
        return base(h,code,d,'debris_'+kind,lateral_m=offset),[obj]
    if h.arc[-1]<15 or v<2.6:return
    if code in ('C-1','V-6'):
        if code=='V-6':
            # Original driver follows a slow vehicle with a sub-1.3 second gap.
            initial=EGO_FRONT+size[0]/2+v*rng.uniform(.84,1.29)
            speed=v*rng.uniform(.55,.8)
            decline=float(rng.uniform(.32,.65))
            start=float(rng.uniform(.35,1.4))
            duration=2.6
            action='a slow moving lead vehicle, continuing forward at decreasing speed'
            feature='short_headway_slowing' if decline>.47 else 'short_headway_creeping'
        else:
            # Lead brakes during the last second of observation, then stops.
            initial=EGO_FRONT+size[0]/2+max(5.,v*float(rng.uniform(1.42,2.42)))
            speed=min(9.,v*rng.uniform(.68,1.08))
            start=float(rng.uniform(-1.45,-.45))
            duration=max(1.8,speed/3.4)
            decline=1.
            action='braking in the same direction with red brake lights illuminated'
            feature='lead_brakes_early' if start<-.95 else 'lead_brakes_late'
        curve=speed*(1-decline*ease((T-start)/duration))
        x=np.r_[0.,np.cumsum(.1*(curve[1:]+curve[:-1]))]
        stations=x-x[35]+initial
        d=float(stations[45])
        offsets=np.full_like(T,float(rng.uniform(-.38,.38)))
        event=base(h,code,d,feature,headway_s=(initial-EGO_FRONT-size[0]/2)/v,lead_mps=float(curve[35]),
                   brake_start_s=start,lead_after_mps=float(curve[-1]))
    else:
        if code not in ('C-3','V-3','V-7'):raise ValueError(code)
        # Verify a separate, same-direction lane at the start of the incursion.
        initial=float(max(7.,v*rng.uniform(1.08,1.85)+rng.uniform(1.1,3.2)))
        if initial>h.arc[-1]-1:return
        p,a=h.at(initial)
        forward=np.array([np.cos(a),np.sin(a)])@h.scene.basis.T
        road=h.scene.road
        own=road.lane_at(Point(h.scene.world_xy(p)),forward)
        if own is None:return
        q,_=h.at(initial,3.45*side)
        target=Point(h.scene.world_xy(q))
        adjacent=road.lane_at(target,forward)
        if adjacent is None or adjacent.key==own.key or adjacent.group!=own.group:return
        neighbor=h.scene.local_xy(np.array(adjacent.center.interpolate(adjacent.center.project(target)).coords[0]))
        offset=float((neighbor-p)@np.array([-np.sin(a),np.cos(a)]))
        if not 2.6<side*offset<4.55:return
        speed=v*rng.uniform(.35,.62)
        t_hit=float(np.clip((initial-2.)/max(.5,v-speed),1.45,4.5))
        if code=='V-3':
            goal=float(rng.uniform(-.14,.2))*side
            end=float(rng.uniform(1.05,1.85))
            start=float(rng.uniform(-1.65,-.74))
            offsets=offset+(goal-offset)*ease((T-start)/(end-start))
            action='changing into the lane immediately ahead at close range'
            feature='abrupt_cut_in'
        elif code=='C-3':
            # Near-parallel side conflict, never a full lane change.
            goal=side*float(rng.uniform(1.48,1.97))
            offsets=offset+(goal-offset)*ease((T+1.4)/2.6)
            action='nearly parallel in the neighboring lane, crowding the side of the camera vehicle'
            feature='parallel_sideswipe'
        else:
            goal=side*float(rng.uniform(.62,1.4))
            end=float(np.clip(t_hit-.4,1.5,3.0))
            offsets=offset+(goal-offset)*(ease((T+1.3)/(end+1.3))-ease((T-end-.45)/2.65))
            action='drifting over the lane marking and straddling the lane boundary'
            feature='lane_drift_and_return'
        stations=initial+T*speed
        d=float(initial+speed*t_hit)
        event=base(h,code,d,feature+('_left' if side>0 else '_right'),adjacent_lane=adjacent.key,
                   start_offset_m=offset,peak_offset_m=goal,actor_mps=float(speed))
    if np.max(stations)>h.arc[-1]+.3 or d>h.arc[-1]+.1:return
    xy,yaw=follow(h,stations,offsets)
    if np.ptp(np.unwrap(yaw[27:50]))>1.1:return
    world=h.scene.world_xy(xy)
    road=h.scene.road.drivable(LineString(world).buffer(3.)).buffer(.2)
    if not road.covers(MultiPoint(world)):return
    return event,[moving('other',asset,T,xy,size,yaw,action)]
