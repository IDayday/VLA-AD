"""CPU component probe: one four-second world prefix, two four-second branches.

Uses NAVSIM's bicycle/LQR ego and IDM traffic components. This is an integration
diagnostic, not model-driven acquisition, a recovery teacher, or official EPDMS.
Official evaluation code is untouched. All actors omitted by IDM remain explicit
logged actors and obstacles; no silent removal or implicit renderer fallback.
"""
import argparse
import copy
import json
import math
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['NUPLAN_MAPS_ROOT'] = '/mnt/navsim/maps'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(ROOT / 'repos/navsim'))

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.common.dataclasses import Scene, SensorConfig
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_states_to_state_array, ego_state_to_state_array, state_array_to_ego_state)
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import filter_tracked_objects_by_type
from check_signal_free_map_horizon import corridor

S4 = TrajectorySampling(num_poses=40, interval_length=.1)
S8 = TrajectorySampling(num_poses=80, interval_length=.1)
CAMERAS = ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']


def source(row, horizon_seconds=8):
    assert row['research_split'] == 'train' and row['official_navtrain_membership']
    assert isinstance(horizon_seconds, int) and horizon_seconds >= 4
    future_frames = 2 * horizon_seconds
    steps = 10 * horizon_seconds
    full = pickle.load(open(row['source_log_path'], 'rb'))
    ci = row['source_current_index']
    frames = full[ci-3:ci+future_frames+1]
    assert len(frames) == 4 + future_frames and frames[3]['token'] == row['source_train_token']
    scene = Scene.from_scene_dict_list(frames, Path('/unused'), 4, future_frames, SensorConfig.build_no_sensors())
    scenario = NavSimScenario(scene, '/mnt/navsim/maps', 'nuplan-maps-v1.0')
    processor = MetricCacheProcessor(None, False, TrajectorySampling(num_poses=steps, interval_length=.1))
    logged = processor._interpolate_gt_observation(scenario)
    assert len(logged) == steps + 1
    # The canonical metric-cache interpolator repeats singleton tracks at every
    # timestamp. For synthesis only, restrict membership to observed support:
    # exact source frame, or intersection of the two adjacent source frames.
    # This also avoids interpolating through detection gaps or before entry.
    present = [{o.track_token for o in scenario.get_tracked_objects_at_iteration(k).tracked_objects}
               for k in range(future_frames + 1)]
    for k in range(steps + 1):
        lo, remainder = divmod(k, 5)
        supported = present[lo] if remainder == 0 else present[lo] & present[lo+1]
        logged[k] = DetectionsTracks(TrackedObjects([o for o in logged[k].tracked_objects
                                                   if o.track_token in supported]))
        assert {o.track_token for o in logged[k].tracked_objects} == supported
    initial = scenario.initial_ego_state
    times = [TimePoint(initial.time_us + k*100000) for k in range(steps + 1)]
    raw = InterpolatedTrajectory([scenario.get_ego_state_at_iteration(k) for k in range(future_frames + 1)])
    # The source 2Hz timestamps jitter by <1ms; clamp only final endpoint.
    query = [TimePoint(min(t.time_us, raw.end_time.time_us)) for t in times]
    ego = ego_states_to_state_array(raw.get_state_at_times(query))
    assert ego.shape == (steps + 1, 11) and np.isfinite(ego).all()
    return frames, scenario, initial, times, logged, ego


from joint_world import JointWorld, world_frame



def checks(sequence, map_api, initial, source_traffic_controls=None):
    collisions = []
    radius = math.hypot(max(initial.car_footprint.vehicle_parameters.front_length,
                            initial.car_footprint.vehicle_parameters.rear_length),
                        initial.car_footprint.vehicle_parameters.width/2)
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2
    for frame in sequence:
        ego = state_array_to_ego_state(np.array(frame['ego_rear_axle_state']), TimePoint(frame['timestamp_us']),
                                      initial.car_footprint.vehicle_parameters)
        for actor in frame['actors']:
            box = OrientedBox(StateSE2(*actor['center_xy_heading']), *actor['length_width_height'])
            if ego.car_footprint.geometry.intersection(box.geometry).area > .01:
                collisions.append({'step': frame['step'], 'actor': actor['track_token']})
    by_actor = {}
    for frame in sequence:
        for a in frame['actors']:
            if a['source'] == 'reactive_IDM':
                by_actor.setdefault(a['track_token'], []).append(a['center_xy_heading'][:2])
    traffic_controls = {t: corridor(map_api, xy, 3.) for t, xy in by_actor.items() if len(xy) > 1}
    ego_control = corridor(map_api, [f['ego_rear_axle_state'][:2] for f in sequence], radius)
    signal_free = ego_control['passed'] and all(x['passed'] for x in traffic_controls.values())
    protocol = 'empty_controls_signal_free_only'
    protocol_valid = signal_free
    if source_traffic_controls is not None:
        from source_traffic_lights import PROTOCOL
        protocol = PROTOCOL
        assert len(source_traffic_controls) > max(f['step'] for f in sequence)
        assert all(set(row) == set(TrafficLightStatusType) for row in source_traffic_controls)
        protocol_valid = True  # Source binding is checked when constructing/scoring the world.
    return {'ego_collision_instances': collisions,
            'ego_signal_free_corridor': ego_control,
            'reactive_actor_signal_free_corridors': traffic_controls,
            'signal_assumption_passed': signal_free,
            'metric_protocol': protocol, 'metric_protocol_valid': protocol_valid,
            'complete_real_world_signal_truth_claimed': False}


def sheet(frames, target):
    out = Image.new('RGB', (1920, 3*294), 'white')
    draw = ImageDraw.Draw(out)
    missing = []
    for i, index in enumerate([3, 11, 19]):
        for j, camera in enumerate(CAMERAS):
            path = Path('/mnt/navsim/trainval_sensor_blobs/trainval') / frames[index]['cams'][camera]['data_path']
            if path.is_file():
                with Image.open(path) as im:
                    out.paste(im.convert('RGB').resize((480,270)), (480*j, 294*i+24))
            else:
                # Future reference JPEGs are optional presentation assets, not
                # model inputs or requirements of the numerical traffic probe.
                missing.append(str(path))
                draw.text((480*j+10,294*i+140), 'Archived future view unavailable', fill='black')
            draw.text((480*j+5,294*i+5), f't={(index-3)*.5:.1f}s {camera}', fill='black')
    out.save(target, quality=95)
    return missing


def qualify(row, output, use_source_traffic_lights=False, prefix_lateral_offset_m=0.):
    start = time.monotonic()
    frames, scenario, initial, times, logged, desired = source(row)
    # Canonical simulator is stateless between calls; preserve all eleven ego
    # state components in the branch initialization and clone the traffic state.
    assert -2. <= prefix_lateral_offset_m <= 2.
    prefix_target = desired[:41].copy()
    if prefix_lateral_offset_m:
        u = np.linspace(0.,1.,41)
        smooth = 3*u*u - 2*u*u*u
        left = np.stack([-np.sin(prefix_target[:,2]),np.cos(prefix_target[:,2])],axis=1)
        prefix_target[:,:2] += prefix_lateral_offset_m*smooth[:,None]*left
    assert np.array_equal(prefix_target[0],desired[0])
    prefix = PDMSimulator(S4).simulate_proposals(prefix_target[None], initial)[0]
    controls, control_summary = None, None
    if use_source_traffic_lights:
        from source_traffic_lights import canonical_source_control_schedule
        controls, control_summary = canonical_source_control_schedule(scenario, 80)
    world = JointWorld(initial, logged, scenario.map_api, times, set(row['editable_vehicle_asset_ids']),
                       traffic_controls=controls)
    objects, ids = world.snapshot_objects(0)
    common = [world_frame(initial, objects, 0, ids)]
    common.extend(world.advance(state) for state in prefix[1:])
    assert world.step == 40 and world.ego.time_us == times[40].time_us
    roundtrip = ego_state_to_state_array(world.ego)
    assert np.max(np.abs(roundtrip-prefix[-1])) < 1e-10
    center_delta = np.array(world.ego.center.serialize())[:2]-prefix[-1,:2]
    assert abs(np.linalg.norm(center_delta)-initial.car_footprint.vehicle_parameters.rear_axle_to_center) < 1e-8
    checkpoint = pickle.dumps(world)
    (output/'takeover_world.pkl').write_bytes(checkpoint)
    # Diagnostic intervention: replayed-route target vs time-dilated braking.
    # Both start at the identical physical t=4 state; neither is called a teacher.
    targets = {'route_follow': desired[40:].copy()}
    brake = desired[40:].copy()
    t = np.arange(41)*.1
    speed = max(float(np.linalg.norm(prefix[-1,3:5])), .1)
    query = 40 + 10*np.maximum(0, t - np.minimum(t, speed/2.0)**2/speed)
    query[t > speed/2.0] = 40 + 10*speed/4.0
    for col in range(11):
        value = np.unwrap(desired[:,col]) if col == 2 else desired[:,col]
        brake[:,col] = np.interp(query, np.arange(81), value)
    targets['brake_2mps2_timewarp'] = brake
    branches = {}
    for name, target in targets.items():
        branch = pickle.loads(checkpoint)
        target[0] = prefix[-1]
        physical = PDMSimulator(S4).simulate_proposals(target[None], branch.ego)[0]
        sequence = copy.deepcopy(common)
        sequence.extend(branch.advance(state) for state in physical[1:])
        assert len(sequence) == 81 and sequence[:41] == common
        branches[name] = {'world': sequence, 'checks': checks(sequence, scenario.map_api, initial, controls)}
    delta = []
    for a,b in zip(branches['route_follow']['world'][41:], branches['brake_2mps2_timewarp']['world'][41:]):
        aa = {x['track_token']: x for x in a['actors']}
        bb = {x['track_token']: x for x in b['actors']}
        for token in sorted(aa.keys() & bb.keys()):
            if aa[token]['source'] == bb[token]['source'] == 'reactive_IDM':
                d = np.linalg.norm(np.array(aa[token]['center_xy_heading'][:2])-bb[token]['center_xy_heading'][:2])
                delta.append((float(d),token,a['step']))
    offset_delta = prefix[-1,:2]-desired[40,:2]
    yaw = desired[40,2]
    relative_delta = offset_delta @ np.asarray([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    suffix = '' if not prefix_lateral_offset_m else '__prefix_lat_'+str(prefix_lateral_offset_m).replace('-','neg').replace('.','p')
    result = {'scene_id':row['scene_id'], 'state_id':row['scene_id']+suffix, 'source_row':row, 'status':'component_rollout_completed',
              'prefix_perturbation':{'profile':'physically_executed_smooth_lateral_prefix',
                    'desired_lateral_target_m':prefix_lateral_offset_m,
                    'actual_longitudinal_offset_m':float(relative_delta[0]),
                    'actual_lateral_offset_m':float(relative_delta[1]),
                    'actual_heading_offset_rad':float((prefix[-1,2]-desired[40,2]+np.pi)%(2*np.pi)-np.pi),
                    'initial_ego_state_unchanged':True,'no_state_teleportation':True},
              'takeover_step':40, 'takeover_prefix_checks':checks(common, scenario.map_api, initial, controls),
              'traffic_control_protocol':control_summary['protocol'] if control_summary else 'empty_controls_signal_free_only',
              'source_traffic_control_schedule':control_summary,
              'test_data_used':False, 'gpu_hours':0, 'current_model_used':False, 'teacher_qualified':False,
              'accepted_for_training':False, 'initial_IDM_snap':world.snap,
              'initial_IDM_actor_ids':sorted(world.initial_ids),
              'maximum_branch_traffic_xy_difference':max(delta,default=(0,None,None)),
              'common_prefix_equal':True, 'ego_state_roundtrip_max_error':float(np.max(np.abs(roundtrip-prefix[-1]))),
              'branches':branches,'seconds':time.monotonic()-start,
              'scope':'One common4s LQR/IDM rollout and two4s diagnostic action branches, explicit replay for all omitted actors. Not acquisition, teacher labels, visual acceptance or full closed-loop model evaluation.'}
    result['optional_source_reference_views_missing'] = sheet(frames, output/'source_views.jpg')
    (output/'worlds.json').write_text(json.dumps(result, allow_nan=False))
    return {k:v for k,v in result.items() if k not in ['branches','source_row']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--scene-id',action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--use-source-traffic-lights',action='store_true')
    p.add_argument('--prefix-lateral-offset-m',type=float,default=0.)
    args=p.parse_args()
    sources=json.loads(args.sources.read_text())
    assert sources['test_data_used'] is False
    rows=[r for r in sources['rows'] if r['scene_id'] in args.scene_id]
    assert len(rows)==len(args.scene_id)
    args.output.mkdir(parents=True,exist_ok=False)
    results=[]
    for row in rows:
        out=args.output/row['scene_id'];out.mkdir()
        try: result=qualify(row,out,args.use_source_traffic_lights,args.prefix_lateral_offset_m)
        except Exception: result={'scene_id':row['scene_id'],'status':'failed','traceback':traceback.format_exc()}
        results.append(result)
        print(json.dumps(result),flush=True)
    (args.output/'summary.json').write_text(json.dumps({'status':'complete_component_probe','records':results,
        'test_data_used':False,'gpu_hours':0},indent=2))


if __name__=='__main__':
    main()
