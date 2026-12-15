"""Produce event-conditioned trajectories and independently verify the full horizon."""

import numpy as np
import shapely
from scipy.interpolate import CubicSpline
from shapely.geometry import LineString

from geometry import LABEL_TIME, actor_pose, ego_rectangle, event_actors, rectangle


CHECK_TIME = np.arange(129) * .05


def ease(values):
    u = np.clip(values, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u*u)


def speed_positions(v):
    return np.r_[0, np.cumsum((v[:-1]+v[1:]) * .025)]


def pose_for_speed(scene, speeds):
    x = speed_positions(speeds)
    log = scene.original(CHECK_TIME)
    log_x, indices = np.unique(log[:, 0], return_index=True)
    indices = indices[::10]
    log_x = log[indices, 0]
    y_spline = CubicSpline(log_x, log[indices,1],bc_type=((1,0),'natural'))
    y = y_spline(np.clip(x, log_x[0], log_x[-1]))
    yaw = np.arctan(y_spline(np.clip(x, log_x[0], log_x[-1]),1))
    return np.c_[x, y, yaw]


def crossing_candidates(scene, event):
    t = CHECK_TIME
    v = scene.speed
    clear = event['center_time'] + (2.1 / abs(event['actor_vy'])) + .65
    for begin in (0, .2, .4):
        for duration in (2.2, 2.6, 3, 3.4, 3.8):
            for creep in (0, .9):
                brake = v - (v-creep)*ease((t-begin)/duration)
                restart = min(v, 3.5)*ease((t-max(clear, begin+duration)) / 2)
                name = f'yield_d{duration:.1f}_b{begin:.1f}_v{creep:.1f}'
                yield name, pose_for_speed(scene, brake+restart)


def bypass_candidates(scene, event):
    t = CHECK_TIME
    lane_offset = event['lane_offset']
    line = np.asarray(event['lane_polyline'])

    def lateral_change(speeds, start, duration):
        x = speed_positions(speeds)
        target_y = np.interp(x, line[:, 0], line[:, 1]) if len(line) else lane_offset
        y = target_y * ease((t-start)/duration)
        yaw = np.arctan2(np.gradient(y), np.gradient(x))
        return np.c_[x, y, yaw]

    for duration in (2.65, 2.95, 3.25):
        for slow in (2.4, 3.1, 3.8):
            approach = min(slow, scene.speed-.4)
            for braking_time in (1.55, 1.85, 2.15):
                v = scene.speed + (approach-scene.speed) * ease(t/braking_time)
                for resume in (5.5, 7.0):
                    target = min(resume, event['speed_limit'])
                    speeds = v + (target-approach) * ease((t-duration-.12)/2.25)
                    name = f'slow_then_bypass_d{duration:.2f}_v{approach:.2f}_b{braking_time:.2f}_r{target:.2f}'
                    yield name, lateral_change(speeds, .04, duration)

    for start in (.1, .35, .6, .9):
        for duration in (2.6, 2.9, 3.2, 3.55):
            for cruising in (3.6, 4.5, 5.5, 6.5):
                speeds = scene.speed + (cruising-scene.speed) * ease(t/2.5)
                yield f'bypass_b{start:.2f}_d{duration:.2f}_v{cruising:.1f}', lateral_change(speeds,start,duration)


class SafetyCheck:
    def __init__(self, scene, actors):
        self.scene = scene
        self.actors = actors
        self.obstacles = []
        for spec in actors:
            l, w, _ = spec['size']
            self.obstacles.append((spec['id'], np.asarray([rectangle(np.array([x, y]), l, w, yaw)
                for x, y, yaw in actor_pose(spec, CHECK_TIME)]), np.ones(len(CHECK_TIME), dtype=bool),
                .8 if spec['category'] == 'pedestrian' else .45, True))
        for name, (values, valid, category) in scene.background(CHECK_TIME).items():
            near = valid & (values[:, 0] > -10) & (values[:, 0] < 58) & (abs(values[:, 1]) < 9)
            if near.any():
                boxes = [rectangle(np.array([x,y]), l,w,yaw) for x,y,yaw,l,w in values]
                self.obstacles.append((str(name), np.asarray(boxes), near, .30, False))
        area = LineString(scene.world_xy([[0,0],[55,0]])).buffer(11)
        self.drivable = scene.road.drivable(area).buffer(.16)
        if not self.drivable.covers(ego_rectangle(*scene.origin_xy, scene.yaw)):
            raise ValueError('Source ego footprint is outside the mapped corridor')
        # The gain in ego route progress is only meaningful for legal, contact-free candidates.

    def original_conflict(self):
        original = self.scene.original(CHECK_TIME)
        vehicle = np.asarray([ego_rectangle(*row) for row in original])
        for _, oth, valid, _, edited in self.obstacles:
            if edited and np.any(shapely.intersects(vehicle[valid], oth[valid])):
                return True
        return False

    def check(self, name, poses, event):
        if poses.shape != (129, 3) or not np.isfinite(poses).all():
            raise ValueError('Expected a continuous 6.4 second plan')
        velocity = np.gradient(poses[:,:2], .05, axis=0)
        acceleration = np.gradient(velocity, .05, axis=0)
        speed = np.linalg.norm(velocity, axis=1)
        jerk = np.gradient(acceleration, .05, axis=0)
        yaw_rate = np.gradient(np.unwrap(poses[:, 2]), .05)
        delta_speed = float(abs(speed[0]-self.scene.speed))
        acc = float(np.max(np.linalg.norm(acceleration, axis=1)))
        max_jerk = float(np.max(np.linalg.norm(jerk[2:-2], axis=1)))
        peak_yaw_rate = float(np.max(abs(yaw_rate)))
        progress = float(poses[-1, 0])
        result = dict(name=name, progress_m=progress, min_margin_m=None, min_edit_margin_m=None,
                      peak_accel_mps2=acc, peak_jerk_mps3=max_jerk, peak_yaw_rate_rps=peak_yaw_rate,
                      rms_accel_mps2=float(np.sqrt(np.mean(np.sum(acceleration**2, axis=-1)))),
                      t0_speed_error_mps=delta_speed)
        if (delta_speed > .65 or np.linalg.norm(poses[0]) > .12 or acc > 4.25 or max_jerk > 9
                or peak_yaw_rate > .55 or np.any(np.diff(poses[:, 0]) < -.04)
                or np.max(speed) > event['speed_limit']+.3):
            return dict(result, rejected='kinematics_or_speed_limit')

        ego = np.asarray([ego_rectangle(*row) for row in poses])
        best, inserted = np.inf, np.inf
        for actor, boxes, mask, clearance, edited in self.obstacles:
            clearances = shapely.distance(ego[mask], boxes[mask])
            value = float(np.min(clearances))
            best = min(best, value)
            if edited:
                inserted = min(inserted, value)
            if value < clearance:
                first = int(np.flatnonzero(mask)[np.flatnonzero(clearances < clearance)[0]])
                return dict(result, rejected='clearance', conflicting_actor=actor, conflict_time_s=first*.05,
                            min_margin_m=value)
        result.update(min_margin_m=best, min_edit_margin_m=inserted)

        world = self.scene.world_xy(poses[:, :2])
        footprints = np.asarray([ego_rectangle(x, y, yaw+self.scene.yaw)
                                 for (x,y),yaw in zip(world, poses[:, 2], strict=True)])
        on_map = shapely.covers(self.drivable, footprints)
        if not np.all(on_map):
            return dict(result, rejected='outside_mapped_drivable', first_bad_s=float(CHECK_TIME[~on_map][0]))
        if event['kind'] == 'I-3':
            if progress < event['distance']+8.5 or abs(poses[-1, 1]-event['lane_offset']) > .8:
                return dict(result, rejected='did_not_pass_incident_in_legal_lane')
        elif progress < event['distance']-4.0 or speed[-1] < .3:
            return dict(result, rejected='did_not_resume_after_crossing')
        # Full-horizon safety precedes this deterministic comfort/progress ordering.
        quality = progress - 1.5*result['rms_accel_mps2'] + min(inserted, 2.0)
        return dict(result, rejected=None, ordering_value=quality)


def choose(scene, event):
    actors = event_actors(scene, event)
    if event['kind'] != 'I-3':
        event = dict(event, actor_vy=actors[0]['vy'])
    try:
        safety = SafetyCheck(scene, actors)
    except ValueError:
        return None
    if not safety.original_conflict():
        return None
    proposals = bypass_candidates(scene, event) if event['kind']=='I-3' else crossing_candidates(scene, event)
    results, accepted, trajectories = [], [], []
    for name, trajectory in proposals:
        row = safety.check(name, trajectory, event)
        results.append(row)
        trajectories.append(trajectory[::2].tolist())
        if row['rejected'] is None:
            accepted.append((row, trajectory))
    if not accepted:
        return None
    winner, trajectory = max(accepted, key=lambda pair: pair[0]['ordering_value'])
    return dict(event=event, actors=actors, selected=winner, candidates=results, candidate_poses=trajectories,
                pose_time_s=LABEL_TIME.tolist(), poses_local=trajectory[::2].tolist(),
                original_poses_local=scene.original(LABEL_TIME).tolist(), original_crosses_inserted_actor=True)
