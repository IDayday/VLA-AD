"""Retime an existing cross-traffic event using its recorded road path."""

import numpy as np
import shapely
from shapely.geometry import Point

from event_motion import shows_approach
from plan_expert import REPLAY_TIMES, choose, replay_background
from templates import moving


def plan_retimed_cross_traffic(host,generator):
    scene=host.scene
    times=REPLAY_TIMES
    candidates=[]
    for track,(poses,valid,category) in replay_background(host).items():
        active=times[valid]
        if category!='vehicle' or active[0]>-1.75 or active[-1]<2.6:
            continue
        if not valid[(times>=-1.5)&(times<=2.5)].all():
            continue
        near=valid & (times>-.25) & (times<5.) & (poses[:,0]>6.) & (poses[:,0]<43.)
        indices=np.flatnonzero(near)
        if not len(indices):
            continue
        world=scene.world_xy(poses[indices,:2])
        lane_gap=shapely.distance(host.path,shapely.points(world))
        for j in np.argsort(lane_gap)[:3]:
            if lane_gap[j]>1.45:
                break
            i=indices[j]
            station=host.path.project(Point(world[j]))
            if not max(6.5,host.speed**2/7+2.4)<station<host.arc[-1]-1.:
                continue
            direction=scene.road.direction(host.path,station)@scene.basis
            heading=np.array([np.cos(poses[i,2]),np.sin(poses[i,2])])
            previous=max(i-10,0); following=min(i+10,len(poses)-1)
            speed=np.linalg.norm(poses[following,:2]-poses[previous,:2])/(times[following]-times[previous])
            shift=times[i]-host.conflict_time(station)
            if abs(direction@heading)<.68 and speed>2.0 and .28<abs(shift)<1.75:
                candidates.append((track,station,shift,poses[valid]))
                break

    if not candidates:
        return None,'no_aligned_recorded_cross_traffic'
    generator.shuffle(candidates)
    last_reason='retimed_cross_traffic_not_observed'
    for track,station,shift,original in candidates[:4]:
        old_t=times[replay_background(host)[track][1]]
        length,width=np.median(original[:,3:5],axis=0)
        if not (3.2<length<6.2 and 1.25<width<2.35):
            continue
        ref='car_1' if length<4.45 else 'car_2'
        size=[float(length),float(width),1.54 if ref=='car_1' else 1.70]
        xy=np.column_stack([np.interp(times+shift,old_t,original[:,axis]) for axis in (0,1)])
        yaw=np.interp(times+shift,old_t,original[:,2])
        actor=moving('retimed_cross_traffic',ref,times,xy,size,yaw,
                     action='crossing the intersection along the indicated existing approach')
        actor['recorded_track_id']=str(track)
        actor['recorded_waypoints']=np.column_stack([old_t,original[:,:3]]).tolist()
        event=dict(kind='C-2',choice='brake',distance=station,speed_limit=host.limit,clear_after_s=5.3,
                   road_feature='retimed_recorded_cross_traffic',recorded_time_shift_s=float(shift))
        if shows_approach('C-2',[actor]):
            case,reason=choose(host,event,[actor])
            if case is not None:
                return case,None
            last_reason=reason
    return None,last_reason
