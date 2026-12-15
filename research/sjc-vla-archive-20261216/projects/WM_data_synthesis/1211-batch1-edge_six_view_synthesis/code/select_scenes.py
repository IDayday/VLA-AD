"""Shortlist disjoint NAVTRAIN road windows and choose feasible counterfactuals."""

import argparse
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from geometry import LABEL_TIME, TASK, VIEWS, Scene, angle_difference, heading, rotation, save_json, session, source_paths, split_provenance
from expert import choose


def crossing_events(scene, ray):
    for i in scene.road.crosswalk_tree.query(ray.buffer(1.25), predicate='intersects'):
        crosswalk = scene.road.crosswalks[i]
        inter = ray.intersection(crosswalk.buffer(.55))
        if inter.length < .8:
            continue
        distance = float(scene.local_xy(inter.centroid.coords[0])[0])
        if distance < max(7.8, scene.speed**2/5.6+4.9) or distance > 23:
            continue
        lateral = LineString(scene.world_xy([[distance,-21],[distance,21]]))
        span = shapely.get_coordinates(lateral.intersection(crosswalk))
        if len(span) < 2:
            continue
        limits = sorted(scene.local_xy(span)[:, 1])
        if not limits or limits[0] > -.7 or limits[-1] < .7:
            continue
        limits = [min(float(limits[0])-.4,-3), max(float(limits[-1])+.4,3)]
        # Make the object meet the recorded trajectory before its rear axle hits the crosswalk.
        original = scene.original(LABEL_TIME)
        center_time = float(np.interp(distance-1.6, original[:,0], LABEL_TIME))
        if not 1.6 <= center_time <= 3.9:
            continue
        for kind in ('R-3','R-4'):
            for side in (-1, 1):
                yield dict(kind=kind, distance=distance, limits=limits, side=side, center_time=center_time,
                           crosswalk_centroid=list(inter.centroid.coords[0]), rank=abs(distance-12.5)+.2*abs(center_time-2.3))


def incident_events(scene, lane):
    forward = scene.basis[:,0]
    for sibling in scene.road.groups[lane.group]:
        if sibling.key == lane.key:
            continue
        borders = {lane.left_border, lane.right_border} & {sibling.left_border, sibling.right_border}
        if not borders - {'None'}:
            continue
        target = scene.world_xy([16,0]); near = sibling.center.project(Point(target))
        mid = sibling.center.interpolate(near)
        abscissa, offset = scene.local_xy(mid.coords[0])
        if not 2.6 < abs(offset) < 4.6 or abs(abscissa-16) > 1.5:
            continue
        if scene.road.direction(sibling.center, near) @ forward < .98:
            continue
        polyline = scene.local_xy(sibling.center.coords)
        if min(polyline[:,0]) > 3 or max(polyline[:,0]) < 32:
            continue
        order = np.argsort(polyline[:,0]); polyline = polyline[order]
        near_polyline = polyline[(polyline[:,0] > -4) & (polyline[:,0] < 44)]
        if len(near_polyline) < 4 or np.ptp(near_polyline[:,1]) > .85:
            continue
        for distance in (16., 18., 20.):
            original = scene.original(LABEL_TIME)
            if original[-1,0] < distance+7:
                continue
            yield dict(kind='I-3', distance=distance, lane_offset=float(offset), lane_key=lane.key,
                       target_lane=sibling.key, shared_boundary=sorted(borders-{'None'})[0],
                       lane_polyline=polyline.tolist(), rank=abs(distance-16)+abs(scene.speed-5.5))


def curb_events(scene,lane):
    original = scene.original(LABEL_TIME)
    for distance in (9., 11., 13., 15.):
        if not scene.speed**2/4.5+3.7 < distance < scene.speed*3.8:
            continue
        line = LineString(scene.world_xy([[distance,-10],[distance,10]]))
        span = shapely.get_coordinates(line.intersection(lane.polygon))
        if len(span) < 2:
            continue
        edges = sorted(scene.local_xy(span)[:,1])
        if edges[0] > -1.25 or edges[-1] < 1.25:
            continue
        center_time = float(np.interp(distance-1.6, original[:,0], LABEL_TIME))
        if 1.55 <= center_time <= 3.2:
            for side in (-1,1):
                yield dict(kind='R-4', distance=distance, limits=[float(edges[0]-.6),float(edges[-1]+.6)],
                           center_time=center_time, side=side, speed_limit=lane.limit,
                           lane_key=lane.key, scene_feature='lane_edge', rank=abs(distance-12)+2.2)


def near_source_events(scene):
    if scene.index < 16 or scene.speed < 3.1 or scene.speed > 8.0:
        return
    if np.argmax(scene.origin['driving_command']) not in (1,3):
        return
    future = scene.frames[scene.index:scene.index+15]
    if len(future) != 15:
        return
    poses = scene.original(LABEL_TIME)
    if poses[-1,0] < 16 or abs(poses[-1,1]) > 2.75 or np.max(abs(poses[:45,2])) > .25:
        return
    origin = Point(scene.origin_xy)
    lane = scene.road.lane_at(origin, scene.basis[:,0])
    if lane is None or not 4.0 <= lane.limit <= 19.5:
        return
    if scene.speed >= lane.limit:
        return
    ray = LineString(scene.world_xy([[0,0],[30,0]]))
    for fid in {str(fid) for fid,status in scene.origin['traffic_lights'] if status}:
        connector = scene.road.connector_lines.get(fid)
        if connector is not None and connector.distance(ray) < 1.2:
            if scene.road.direction(connector,connector.project(Point(scene.world_xy([12,0])))) @ scene.basis[:,0] > .85:
                return
    for event in crossing_events(scene,ray):
        yield dict(event, speed_limit=lane.limit, lane_key=lane.key)
    yield from curb_events(scene,lane)
    if poses[-1,0] >= 25 and not len(scene.road.crosswalk_tree.query(ray, predicate='intersects')):
        for event in incident_events(scene,lane):
            yield dict(event, speed_limit=lane.limit)


def queue_scenes(args):
    train,banned = split_provenance()
    forbidden = set().union(*banned.values()); group = defaultdict(list)
    databases, camera_dirs = source_paths()
    for token,log,index in train:
        if session(log) not in forbidden and log in databases and log in camera_dirs:
            group[log].append((index,token))
    order = sorted(group)
    random.Random(1211).shuffle(order)
    print('ELIGIBLE', len(order), 'LOGS', {k:len(v) for k,v in banned.items()}, flush=True)
    proposals = defaultdict(list)
    for log in order[:args.logs]:
        rows = sorted(group[log])[::2]
        for index, token in rows:
            scene = Scene(log,index)
            try:
                for event in near_source_events(scene):
                    proposals[event['kind']].append(dict(event=event, log=log, index=index, token=token))
            except (LookupError, ValueError, OSError) as e:
                if isinstance(e, OSError):
                    print('WINDOW ERROR', log,index,type(e).__name__,flush=True)
    report = {k:sorted(v,key=lambda p:p['event']['rank']) for k,v in proposals.items()}
    save_json(TASK/'work/shortlist.json', report)
    print('SHORTLIST', {k:len(v) for k,v in report.items()}, flush=True)


def select(args):
    import json
    from camera import camera_windows, regions_for_case
    from geometry import event_actors
    from score_edited import background_conflict

    shortlist = json.loads((TASK/'work/shortlist.json').read_text())
    result = []
    used = set()
    paths = source_paths()
    from collections import Counter
    causes = Counter()
    for kind in args.kind or ('R-3','R-4','I-3'):
        options = []
        seen = set()
        for row in shortlist.get(kind,[])[:args.evaluate]:
            log = row['log']; i = row['index']
            sig = (log, i//3, row['event'].get('side'),row['event'].get('target_lane'))
            if session(log) in used or sig in seen:
                continue
            seen.add(sig)
            scene = Scene(log,i)
            if kind == 'I-3' and background_conflict(scene, {'actors':event_actors(scene,row['event'])}):
                causes[(kind,'replayed_traffic_intersects_event')] += 1
                continue
            selection = choose(scene,row['event'])
            if selection is None:
                causes[(kind,'no_safe_plan')] += 1
                continue
            try:
                views = camera_windows(scene, paths)
            except (ValueError, OSError, IndexError) as e:
                causes[(kind,'sensor_coverage')] += 1
                continue
            boxes = regions_for_case(scene,views,selection['actors'])
            visible = {cam:np.asarray(boxes[cam])[:, -13:, :] for cam in VIEWS}
            areas = {cam: np.maximum(0, box[:,:,2]-box[:,:,0]) * np.maximum(0, box[:,:,3]-box[:,:,1])
                     for cam,box in visible.items()}
            usable = {cam:np.any((area>180) & (np.asarray(visible[cam])[:,:,3]-np.asarray(visible[cam])[:,:,1]>14),axis=0)
                      for cam,area in areas.items()}
            if not np.all(areas['CAM_F0'][:,-1]>180):
                causes[(kind,'actor_too_small_at_t0')] += 1
                continue
            co_visible = sum(int(np.sum(usable['CAM_F0'] & usable[cam])) for cam in ('CAM_L0','CAM_R0'))
            quality = co_visible * 1.4 + .003 * float(np.sum(areas['CAM_F0'][:,-1])) - row['event']['rank']
            selection.update(log=log,index=i,token=row['token'], t0_us=scene.time_us,
                             map=scene.origin['map_location'], colocated_history_frames=co_visible,
                             decision_key=row['token'], source_db=str(paths[0][log]),
                             session=session(log), case_quality=quality)
            options.append(selection)
            print('CANDIDATE',kind,log,i,'shared frames',co_visible,'quality',round(quality,2),flush=True)
            if len(options)>=args.options:
                break
        if options:
            best=max(options,key=lambda x:x['case_quality']); used.add(best['session']); result.append(best)
            save_json(TASK/f'work/options-{kind}.json', options)
        print('REJECTS',kind,{r:v for (k,r),v in causes.items() if k==kind},flush=True)
    if args.kind:
        save_json(TASK/('work/selected-'+'-'.join(args.kind)+'.json'),result)
        return
    if len(result) != 3:
        raise ValueError(f'Only have acceptable initial candidates for {[x["event"]["kind"] for x in result]}')
    save_json(TASK/'inputs/scenes.json',result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step',choices=['scan','select'])
    parser.add_argument('--logs',type=int,default=90)
    parser.add_argument('--evaluate',type=int,default=900)
    parser.add_argument('--options',type=int,default=4)
    parser.add_argument('--kind',nargs='+',choices=['I-3','R-3','R-4'])
    args=parser.parse_args()
    (queue_scenes if args.step=='scan' else select)(args)
