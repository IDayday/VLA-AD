"""Find a safe full-length expert response to a new edited event."""

from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicSpline
import shapely
from shapely.geometry import LineString

from event_motion import actor_pose
from expert import CHECK_TIME, bypass_candidates, ease, speed_positions
from geometry import EGO_FRONT, EGO_REAR, EGO_WIDTH, LABEL_TIME, angle_difference, heading, rotation


REPLAY_TIMES=np.r_[np.arange(-140,0)*.05,CHECK_TIME]


@lru_cache(maxsize=1)
def replay_background(host):
    return host.scene.background(REPLAY_TIMES)


def footprints(poses, length, width, offset=0.):
    yaw=poses[:,2]
    u=np.column_stack((np.cos(yaw),np.sin(yaw)))
    v=np.column_stack((-u[:,1],u[:,0]))
    center=poses[:,:2]+offset*u
    u*=length/2
    v*=width/2
    return shapely.polygons(np.stack((center+u+v,center-u+v,center-u-v,center+u-v),axis=1))


def ego_boxes(poses):
    return footprints(poses,EGO_FRONT+EGO_REAR,EGO_WIDTH,(EGO_FRONT-EGO_REAR)/2)


@lru_cache(maxsize=1)
def smooth_stops(host):
    """Fit the local route with fixed initial heading, then integrate jerk-limited braking."""
    speed = host.speed
    if speed < .2 or speed > host.limit + .3:
        return []
    # Fit only the stopping corridor. Piecewise-linear 2 Hz poses can introduce
    # artificial jerk when a spline interpolates every resampled 10 Hz point.
    s = host.arc
    fit = s <= min(s[-1], max(9., speed * 2.75))
    knots = s[fit]
    if len(np.unique(knots)) < 5:
        return []
    basis = np.column_stack((knots**2, knots**3))
    residual = host.poses[fit, :2] - np.column_stack((knots, np.zeros_like(knots)))
    coefficients = np.linalg.lstsq(basis, residual, rcond=None)[0]
    error = np.linalg.norm(basis @ coefficients - residual, axis=1)
    stops = []
    for peak in (2.1, 2.9, 3.7):
        ramp = min(.7, np.sqrt(speed / 6.))
        duration = max(2 * ramp, speed / peak + ramp)
        for delay in (0., .45):
            t = CHECK_TIME - delay
            braking = np.clip(np.minimum(t, duration-t) / ramp, 0., 1.)
            integral = speed_positions(braking)
            velocity = speed * (1 - integral / integral[-1])
            station = speed_positions(np.maximum(velocity, 0.))
            if station[-1] > knots[-1] or duration + delay > CHECK_TIME[-1]:
                continue
            if error[knots <= station[-1]].max() > .32:
                continue
            offsets = np.column_stack((station**2, station**3)) @ coefficients
            reference = np.column_stack([np.interp(station, s, axis) for axis in host.poses[:, :2].T])
            offsets[:, 0] += station
            if np.max(np.linalg.norm(offsets-reference, axis=1)) > .32:
                continue
            tangent = np.column_stack((2 * station, 3 * station**2)) @ coefficients
            poses = np.c_[offsets, np.arctan2(tangent[:, 1], 1 + tangent[:, 0])]
            stops.append((f'smooth_stop-{peak}-{delay}', station[-1], poses))
    return stops


def additional_stops(host, event):
    limit = event.get('rule_stop_distance', np.inf)
    for name, distance, poses in smooth_stops(host):
        if distance <= limit:
            yield name, poses


def route_candidates(host, event, *, approach=False):
    arc, indices=np.unique(host.arc,return_index=True)
    if len(arc)<5:
        return
    xy=CubicSpline(arc,host.poses[indices,:2],bc_type=((1,[1,0]),'natural'))
    t=CHECK_TIME
    stop=float(event['distance']-EGO_FRONT-1.5)
    if 'rule_stop_distance' in event:
        stop=min(stop,event['rule_stop_distance'])
    nominal=max(.65,min(host.speed,host.limit))

    def route(speed):
        station=speed_positions(speed)
        if np.max(station)>=arc[-1] or ('rule_stop_distance' in event and station[-1]>stop):
            return None
        trajectory=xy(station)
        tangent=xy(station,1)
        return np.c_[trajectory,np.arctan2(tangent[:,1],tangent[:,0])]

    if approach:
        recovery=min(host.limit,max(nominal,3.2))
        for target in (2.3,3.7,5.1):
            target=min(target,host.limit)
            speed=nominal+(target-nominal)*ease(t/3.2)
            path=route(speed)
            if path is not None and 'rule_stop_distance' not in event:
                yield f'controlled_passage-{target:.2f}',path
            for begin in (.8,1.7,2.6):
                end=begin+2.7
                reduced=speed*(1-ease((t-begin)/(end-begin)))
                if 'rule_stop_distance' not in event:
                    reduced+=recovery*ease((t-max(event['clear_after_s'],end))/2.7)
                path=route(reduced)
                if path is not None:
                    yield f'approach_yield-{target:.2f}-{begin:.1f}',path
        return

    for pause in (0.,.15,.35):
        for brake in (2.,2.5,3.,3.5,4.0):
            for restart in (event['clear_after_s'],np.inf):
                speed=nominal*(1-ease((t-pause)/brake))
                if np.isfinite(restart) and 'rule_stop_distance' not in event:
                    speed+=min(nominal,4.5)*ease((t-max(restart,pause+brake)) / 2.5)
                path=route(speed)
                if path is not None:
                    yield f'brake-{pause}-{brake}-{restart}',path


def check_kinematics(poses, host):
    velocity=np.gradient(poses[:,:2],.05,axis=0)
    speed=np.linalg.norm(velocity,axis=1)
    acc=np.gradient(velocity,.05,axis=0)
    jerk=np.gradient(acc,.05,axis=0)
    yaw_rate=np.gradient(np.unwrap(poses[:,2]),.05)
    forward=velocity[:,0]*np.cos(poses[:,2])+velocity[:,1]*np.sin(poses[:,2])
    max_acc=float(np.linalg.norm(acc,axis=1).max())
    max_jerk=float(np.linalg.norm(jerk[3:-3],axis=1).max())
    progress=float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum())
    if (abs(speed[0]-host.speed)>.65 or np.linalg.norm(poses[0])>.12 or max_acc>4.25 or max_jerk>9.
            or np.max(abs(yaw_rate))>.55 or np.min(forward)<-.2 or np.max(speed)>host.limit+.3):
        return None
    return dict(progress_m=progress,peak_accel_mps2=max_acc,peak_jerk_mps3=max_jerk,
                peak_yaw_rate_rps=float(np.max(abs(yaw_rate))), rms_accel_mps2=float(np.sqrt(np.mean(np.sum(acc**2,axis=1)))))


def choose(host, event, actors, *, approach=False, extra_stops=False):
    scene=host.scene
    future=REPLAY_TIMES>=0
    recorded_history=scene.frames[max(0,scene.index-16):scene.index+1]
    history_time=(np.asarray([x['timestamp'] for x in recorded_history])-scene.time_us)/1e6
    use=history_time>=-7.
    history=np.c_[scene.local_xy([x['ego2global_translation'][:2] for x in recorded_history]),
                  [angle_difference(heading(rotation(x['ego2global_rotation'])),scene.yaw) for x in recorded_history]]
    history_ego=ego_boxes(history[use])
    own=[]; replay_actors=[]
    for actor in actors:
        length,width,_=actor['size']
        if np.any(shapely.intersects(history_ego,footprints(actor_pose(actor,history_time[use]),length,width))):
            return None,'recorded_ego_hits_edit_before_t0'
        boxes=footprints(actor_pose(actor,REPLAY_TIMES),length,width)
        replay_actors.append(boxes)
        margin=.8 if actor['category'] in {'pedestrian','bicycle'} else .45
        own.append((boxes[future],margin))
    source=ego_boxes(scene.original(CHECK_TIME))
    gap=min(float(np.min(shapely.distance(b,source))) for b,_ in own)
    control_stop=event.get('rule_stop_distance')
    crosses_control=control_stop is not None and host.arc[-1]>control_stop+EGO_FRONT+1.
    if gap>1.15 and not crosses_control:
        return None,'original_not_challenged'
    for i,boxes in enumerate(replay_actors):
        if any(np.any(shapely.intersects(boxes,other)) for other in replay_actors[:i]):
            return None,'inserted_actors_overlap'
    traffic=[]
    replaced={actor['recorded_track_id'] for actor in actors if 'recorded_track_id' in actor}
    for track,(pose,valid,category) in replay_background(host).items():
        if track in replaced:
            continue
        if category in {'vehicle','pedestrian','bicycle'} and valid.any():
            lengths=pose[valid,3:5]
            # Interpolated annotations preserve the booked dimensions per timestamp.
            boxes=footprints(pose[valid,:3],lengths[:,0,None],lengths[:,1,None])
            if any(np.any(shapely.intersects(boxes,other[valid])) for other in replay_actors):
                return None,'replayed_traffic_hits_edit'
        pose,valid=pose[future],valid[future]
        near=valid & (pose[:,0]>-17.) & (pose[:,0]<95.) & (abs(pose[:,1])<25.)
        if not near.any():
            continue
        first=pose[np.flatnonzero(near)[0]]
        boxes=footprints(pose[near,:3],first[3],first[4])
        if any(np.any(shapely.intersects(boxes,b[near])) for b,_ in own):
            return None,'replayed_traffic_hits_edit'
        traffic.append((near,boxes))
    mapped=scene.road.drivable(LineString(scene.world_xy(host.poses[:,:2])).buffer(12.)).buffer(.10)
    if extra_stops:
        choices=additional_stops(host,event)
    elif event['choice']=='bypass':
        choices=bypass_candidates(scene,event)
    else:
        choices=route_candidates(host,event,approach=approach)
    valid_plans=[]
    for name,poses in choices:
        stats=check_kinematics(poses,host)
        needs_motion=event['kind'] not in {'V-1','V-2','V-8','C-7','C-8'}
        if stats is None or (needs_motion and stats['progress_m']<.8):
            continue
        ego=ego_boxes(poses)
        clearances=[float(np.min(shapely.distance(ego,b))) for b,_ in own]
        if any(g<m for g,(_,m) in zip(clearances,own,strict=True)):
            continue
        if any(np.any(shapely.distance(ego[valid],b)<.30) for valid,b in traffic):
            continue
        world=np.c_[scene.world_xy(poses[:,:2]),poses[:,2]+scene.yaw]
        if not np.all(shapely.covers(mapped,ego_boxes(world))):
            continue
        if event['choice']=='bypass' and (poses[-1,0]<event['distance']+8 or abs(poses[-1,1]-event['lane_offset'])>.9):
            continue
        stats.update(name=name,rejected=None,min_edit_margin_m=min(clearances),
                     ordering_value=stats['progress_m']-1.5*stats['rms_accel_mps2']+min(min(clearances),2.0))
        valid_plans.append((stats,poses))
    if not valid_plans:
        return None,'no_safe_6p4s_plan'
    valid_plans.sort(key=lambda r:-r[0]['ordering_value'])
    best=[]
    for stats,poses in valid_plans:
        if all(np.linalg.norm(poses[-1,:2]-other[-1,:2])>.55 for _,other in best):
            best.append((stats,poses))
        if len(best)>=4:
            break
    winner, poses=best[0]
    result=dict(event=event,actors=actors,selected=winner,original_min_edit_gap_m=gap,
                candidates=[s for s,_ in best],candidate_poses=[p[::2].tolist() for _,p in best],
                pose_time_s=LABEL_TIME.tolist(),poses_local=poses[::2].tolist(),
                original_poses_local=scene.original(LABEL_TIME).tolist())
    return result,None
