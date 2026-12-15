"""Rebuild NAVSIM observation from the same inserted tracks used for RGB editing."""

import argparse
import copy
import json
import os
from pathlib import Path
import sys

import numpy as np
import shapely

from geometry import TASK, NAV, PROTOCOL, Scene as SourceScene, actor_pose, angle_difference, heading, rectangle, rotation, save_json


V2 = PROTOCOL/'vendor/navsim_v2'
DEPS = Path('/mnt/workspace/Alpamayo/1121-first-baselines/work')


def setup():
    sys.path[:0] = [str(x) for x in (V2,Path('/mnt/yehr_workspace/DrivoR/nuplan-devkit'),
                   DEPS/'navsim/deps',DEPS/'hugsim/runtime/deps')]
    root=TASK/'work/maps'; root.mkdir(exist_ok=True)
    for path in (NAV/'maps').iterdir():
        if path.name.startswith('.'):
            continue
        dest=root/path.name
        if not dest.exists():
            dest.symlink_to(path)
    os.environ.update(NUPLAN_MAPS_ROOT=str(root),NUPLAN_MAP_VERSION='nuplan-maps-v1.0',
                      NAVSIM_EXP_ROOT=str(TASK/'work'),NAVSIM_DEVKIT_ROOT=str(V2),OPENSCENE_DATA_ROOT=str(NAV))
    return root


def with_inserted(source, case):
    frames=copy.deepcopy(source.frames[source.index-3:source.index+14])
    seconds=(np.asarray([f['timestamp'] for f in frames])-source.time_us)/1e6
    added=[]
    for spec in case['actors']:
        actor=actor_pose(spec,seconds)
        actor_world=source.world_xy(actor[:,:2])
        dt=np.gradient(seconds)
        velocity=np.gradient(actor_world,axis=0)/dt[:,None]
        token=case['event']['kind']+'_'+spec['id']
        added.append(token)
        for index,(frame,center,speed,yaw) in enumerate(zip(frames,actor_world,velocity,actor[:,2],strict=True)):
            ego=np.asarray(frame['ego2global_translation'][:2])
            R=rotation(frame['ego2global_rotation'])
            ego_yaw=heading(R); c,s=np.cos(ego_yaw),np.sin(ego_yaw)
            local_basis=np.array([[c,-s],[s,c]])
            local=(center-ego)@local_basis
            lv=speed@local_basis
            l,w,h=spec['size']
            ann=frame['anns']
            box=np.r_[local, h/2, l,w,h,angle_difference(yaw+source.yaw,ego_yaw)]
            ann['gt_boxes']=np.concatenate([ann['gt_boxes'],box[None,:]])
            ann['gt_velocity_3d']=np.concatenate([ann['gt_velocity_3d'],np.r_[lv,0.][None,:]])
            ann['gt_names']=np.append(ann['gt_names'],spec['category'])
            ann['instance_tokens']=[*ann['instance_tokens'],token]
            ann['track_tokens']=[*ann['track_tokens'],token]
    frames[3]['token'] += 'a'  # NAVSIM's synthetic scene convention.
    return frames,added


def background_conflict(source, case):
    times = np.arange(-140, 129) * .05
    actors = {
        spec['id']: [rectangle(np.array([x, y]), *spec['size'][:2], yaw)
                     for x, y, yaw in actor_pose(spec, times)]
        for spec in case['actors']
    }
    for name, (states, valid, category) in source.background(times).items():
        if category not in {'vehicle', 'pedestrian', 'bicycle'}:
            continue
        indices = np.flatnonzero(valid)
        boxes = [rectangle(np.array([x, y]), length, width, yaw)
                 for x, y, yaw, length, width in states[indices]]
        for inserted, footprints in actors.items():
            hits = shapely.intersects(boxes, [footprints[i] for i in indices])
            if hits.any():
                return dict(actor=inserted, background=name, at_s=float(times[indices[hits][0]]))
    return None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenes',type=Path,default=TASK/'inputs/scenes.json')
    parser.add_argument('--records',type=Path,default=TASK/'records')
    parser.add_argument('--alternatives', action='store_true')
    args=parser.parse_args()
    root=setup()
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Scene, SensorConfig, Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer,PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

    path=args.scenes; cases=json.loads(path.read_text())
    sampling=TrajectorySampling(num_poses=40,interval_length=.1)
    processor=MetricCacheProcessor(TASK/'work/metric-cache',True,sampling)
    simulator=PDMSimulator(sampling)
    traffic=LogReplayTrafficAgents(sampling)
    accepted = []
    args.records.mkdir(parents=True, exist_ok=True)
    for case in cases:
        kind=case['event']['kind']; source=SourceScene(case['log'],case['index'])
        suffix = f'{kind}-{case["token"]}' if args.alternatives else kind
        conflict = background_conflict(source, case)
        if conflict is not None:
            print('BACKGROUND CONFLICT', kind, case['token'], conflict, flush=True)
            if args.alternatives:
                continue
            raise ValueError(f'{kind} inserted and replayed traffic intersect: {conflict}')
        raw, tokens=with_inserted(source,case)
        scene=Scene.from_scene_dict_list(raw, NAV/'trainval_sensor_blobs/trainval', 4, 13,
                                        SensorConfig.build_no_sensors())
        edited=NavSimScenario(scene, map_root=str(root), map_version='nuplan-maps-v1.0')
        cache=processor.compute_metric_cache(edited)
        cache.dump()
        available={o.track_token for o in cache.current_tracked_objects[0].tracked_objects}
        if not set(tokens) <= available:
            raise ValueError(f'Planner cannot see the inserted tracks for {kind}')
        future_seen={o.track_token for t in cache.future_tracked_objects for o in t.tracked_objects}
        if not set(tokens) <= future_seen:
            raise ValueError('Replayed future is missing the inserted actor')
        metrics={}
        def score(poses):
            scorer=PDMScorer(sampling,PDMScorerConfig(human_penalty_filter=False))
            candidate=Trajectory(np.asarray(poses)[1:41],sampling)
            view,states=pdm_score(cache,candidate,sampling,simulator,scorer,traffic)
            if not np.isfinite(states).all():
                raise ValueError('Non-finite PDM simulation states')
            return {k:float(v) for k,v in view.iloc[0].to_dict().items() if np.isscalar(v) and np.isfinite(v)}
        metrics['original']=score(case['original_poses_local'])
        # Use the computed PDM-Closed proposal as a 4 s comparison, before the separate 6.4 s gate.
        reference=np.array([[s.rear_axle.x,s.rear_axle.y,s.rear_axle.heading] for s in cache.trajectory.get_sampled_trajectory()])
        relative=np.c_[source.local_xy(reference[:,:2]),angle_difference(reference[:,2],source.yaw)]
        metrics['pdm_closed']=score(relative)
        scored=[]
        for i,row in enumerate(case['candidates']):
            if row['rejected'] is not None:
                continue
            value=score(case['candidate_poses'][i]); metrics[row['name']]=value
            if (value['no_at_fault_collisions']==1 and value['drivable_area_compliance']==1
                    and value['driving_direction_compliance']==1 and value['traffic_light_compliance']==1):
                scored.append((value['pdm_score'],row['ordering_value'],i))
        if not scored:
            save_json(args.records/f'pdm-{suffix}.json',dict(status='REJECTED',metrics=metrics))
            print('NO SAFE PDM CANDIDATE', kind, case['token'], flush=True)
            if args.alternatives:
                continue
            raise RuntimeError(f'Every {kind} geometric candidate failed the native 4-second safety replay')
        _,_,i=max(scored)
        case['selected']=dict(case['candidates'][i],native_metrics=metrics[case['candidates'][i]['name']])
        case['poses_local']=case['candidate_poses'][i]
        receipts=dict(status='PASS', category=kind, selected=case['selected']['name'],
                      horizon_s=4.0, human_penalty_filter=False, cross_time_comfort='unavailable_single_t0',
                      inserted_track_tokens=tokens,cache_path=str(cache.file_path),metrics=metrics)
        save_json(args.records/f'pdm-{suffix}.json',receipts)
        print('SCORED',kind,case['selected']['name'],case['selected']['native_metrics'],flush=True)
        accepted.append(case)
    save_json(path.with_suffix('.accepted.json') if args.alternatives else path,accepted)


if __name__=='__main__':
    main()
