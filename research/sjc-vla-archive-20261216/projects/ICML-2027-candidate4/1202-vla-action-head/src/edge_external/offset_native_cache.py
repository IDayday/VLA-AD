"""Rebuild native IDM caches on exact SimScale moved and clean log states."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import lzma
import os
from pathlib import Path
import pickle
import sys
from unittest.mock import patch

import numpy as np

from gtrs_teacher_source import TASK, digest, read, verify, write

OUT=TASK/'runtime/edge-external/offset-native-IDM'
SOURCE=TASK/'runtime/edge-source-recovery'
REGISTER=TASK/'research/edge-external-offset-native-cache.md'
SCORE_WRAPPER=TASK.parents[1]/'Alpamayo/1121-first-baselines/code/navsim_r2'
PIN=TASK.parents[1]/'ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2'
BINDING=TASK.parents[1]/'Qwen-Drive/1126-batch1-baseline/resources/nav-scoring.json'
OBS_B=TASK/'runtime/edge-external/proposal-ensemble/policies/proposal-ensemble-se2-mean/policy.json'
SCOPES=('clean','moved')
MOVED='synthetic_reaction_recovery_v1.0-0'
PLAN_LENGTH=8
ROSTER=OUT/'roster.json'


def bind(path):
    return {'path':str(path),'sha256':digest(path)}


def record_name(path):
    return '_'.join(path.split('_',2)[:2])


def roster(role):
    p=SOURCE/f'rosters/{role}.json'
    verify(p,read(p.with_name(f'{role}-accepted.json'))['roster'])
    return p,read(p)


def capture(role):
    root=SOURCE/'captures'/role
    stamp=root/'complete.json'
    proof=read(stamp)
    if proof['role']!=role or proof['rows']!={'fit':2048,'design':512,'confirm':512}[role] or len(set(proof['devices']))!=16:
        raise ValueError('Only accepted true paired-camera source capture can provide the original command')
    bundle={}
    for k in ('z','q','aux','gt','expert'):
        f=root/f'{k}.npy'
        verify(f,proof['files'][k])
        bundle[k]=np.load(f,mmap_mode='r',allow_pickle=False)
    return stamp,bundle


def rank_seed(value):
    return hashlib.sha256(('candidate4-source-IDM-20261206:'+value).encode()).hexdigest()


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    cases={}
    held={}
    frozen={}
    corpus=read(BINDING)
    protected={split:{'tokens':{v['token'] for v in corpus[split]},
                'recordings':{record_name(v['log_name']) for v in corpus[split]}} for split in ('TEST','NAVHARD')}
    for role,n in (('fit',128),('design',64),('confirm',64)):
        src,r=roster(role)
        frozen[role]=bind(src)
        records=defaultdict(list)
        for i,row in enumerate(r):
            tokens={row['parent'],row['child'],row['moved']['token'],row['clean']['token']}
            if any(tokens.intersection(x['tokens']) or row['recording'] in x['recordings'] for x in protected.values()):
                raise ValueError(f'The frozen SimScale source overlaps a target input or original recording at {role}/{i}')
            records[row['recording']].append(i)
        for values in records.values():
            values.sort(key=lambda i:rank_seed(r[i]['moved']['token']))
        sequence=sorted(records,key=rank_seed)
        cases[role]=[i for level in range(max(map(len,records.values())))
                           for log in sequence for i in records[log][level:level+1]][:n]
        held[role]={'remains':len(r),'recordings':len(records)}
    file=SOURCE/'simscale-native-cache-audit.json'
    old=read(file)
    _,fit=roster('fit')
    by_token={p['moved']['token']:j for j,p in enumerate(fit)}
    gates={}
    used=set()
    for x in old['offset_metadata_probes']:
        i=by_token[x['offset_frame']]
        name=fit[i]['recording']
        region=x['map_location']
        if region not in gates and name not in used:
            gates[region]=i
            used.add(name)
    if len(gates)!=4 or len(used)!=4:
        raise ValueError('An initial true four-region, four-recording gate is required')
    doc={'gate_by_map':gates,'source_roles':cases,'signed_rosters':frozen,
          'target_overlap':held,'original_target_binding':bind(BINDING),'preexisting_map_and_cache_asset_audit':bind(file),
          'plan':bind(REGISTER),'explicit_source_synthetic_cache_alias':True,'proposal_sampling_poses':40,
          'proposal_sampling_interval_seconds':.1}
    if ROSTER.exists() and read(ROSTER)!=doc:
        raise ValueError('Cannot change the registered no-target source populations')
    if not ROSTER.exists():
        write(ROSTER,doc)


def runtime():
    sys.path.insert(0,str(SCORE_WRAPPER))
    from score import runtime as release_runtime,scoring
    release_runtime(2)
    for key,dir_name in (('NAVSIM_EXP_ROOT','py'),('TMPDIR','tmp'),('XDG_CACHE_HOME','xdg'),
                         ('NUMBA_CACHE_DIR','numba'),('MPLCONFIGDIR','mpl')):
        path=OUT/dir_name
        path.mkdir(exist_ok=True)
        os.environ[key]=str(path)
    return scoring


@lru_cache(maxsize=7)
def raw(path):
    with Path(path).open('rb') as stream:
        return pickle.load(stream)


def physical(row, side, target):
    from navsim.common.dataclasses import Scene,SensorConfig
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    src=row[side]
    path=Path(src['raw_path'])
    n=src['frame_index']
    frames=raw(path)[n-3:n+9]
    if (len(frames)!=12 or frames[3]['token']!=src['token'] or frames[3]['log_name'].removesuffix('.pkl').removesuffix('.db')!=path.stem
            or int(frames[3]['timestamp'])!=row['initial_states'][SCOPES.index(side)]['timestamp']):
        raise ValueError(f'Different true physical time0 or token in {path}')
    if side=='moved' and path.parent.name!=MOVED:
        raise ValueError('The source offset state must come from the agreed true SimScale split')
    if any(value['log_name']!=frames[3]['log_name'] or value['map_location']!=frames[3]['map_location'] for value in frames):
        raise ValueError('The raw 12-frame window changes location or source log')
    if np.max(np.abs(np.diff([int(f['timestamp']) for f in frames])-500000))>50000:
        raise ValueError('Frame clock spacing leaves the documented 2Hz contract')
    shaped=[dict(x,lidar_path='') if x.get('lidar_path') is None else x for x in frames]
    scene=Scene.from_scene_dict_list(shaped,None,4,8,SensorConfig.build_no_sensors())
    if side=='moved':
        class SyntheticSourceScenario(NavSimScenario):
            @property
            def token(self):
                # Official code classifies 17-character keys as synthetic cache cases.
                return 's'+rank_seed(self._scene_data.initial_token)[:16]
        cls=SyntheticSourceScenario
    else:
        cls=NavSimScenario
    scenario=cls(scene,map_root=os.environ['NUPLAN_MAPS_ROOT'],map_version=os.environ['NUPLAN_MAP_VERSION'])
    return frames,scenario,path


def pose(state):
    ego=state.rear_axle
    return np.array([ego.x,ego.y,ego.heading],np.float64)


def json_sha(value):
    return hashlib.sha256(json.dumps(value,allow_nan=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def tracks(det):
    out={}
    for x in det.tracked_objects:
        vst=getattr(x,'velocity',None)
        v=[float(getattr(vst,k)) if vst is not None and np.isfinite(getattr(vst,k)) else None for k in ('x','y')]
        out[x.track_token]=[str(x.tracked_object_type),*map(float,(x.center.x,x.center.y,x.center.heading,
                                    x.box.length,x.box.width,x.box.height)),*v]
    return out


def build(row,side,engine,folder):
    from navsim.common.enums import SceneFrameType
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from pyquaternion import Quaternion
    frames,scenario,path=physical(row,side,folder)
    expected=row['initial_states'][SCOPES.index(side)]
    frame=frames[3]
    time0=int(frame['timestamp'])
    yaw=Quaternion(*expected['quaternion']).yaw_pitch_roll[0]
    wanted=np.asarray([*expected['ego'][:2],yaw])
    observed=pose(scenario.initial_ego_state)
    if not np.allclose(wanted,observed,atol=1e-8,rtol=0):
        raise ValueError('Raw true ego telemetry differs from the actual rear axle in native pose')
    if (scenario.start_time.time_us!=time0 or scenario.initial_ego_state.time_point.time_us!=time0
            or list(scenario.get_route_roadblock_ids())!=list(frame['roadblock_ids'])
            or scenario._scene_data.initial_token!=frame['token']):
        raise ValueError('Raw source clock, route or original token differs from pinned NAVSIM data interface')
    processor=MetricCacheProcessor(str(folder),True,engine[0])
    cache=processor.compute_metric_cache(scenario)
    if (cache.log_name!=frame['log_name'] or cache.timepoint.time_us!=time0 or not np.array_equal(pose(cache.ego_state),observed)
            or cache.scene_type!=(SceneFrameType.SYNTHETIC if side=='moved' else SceneFrameType.ORIGINAL)
            or (cache.human_trajectory is None)!=(side=='moved') or not len(cache.route_lane_ids)):
        raise ValueError('New cache lost precise source label, route, time or ego identity')
    if len(cache.future_tracked_objects)!=40 or len(cache.past_detections_tracks)!=3:
        raise ValueError('Native PDM temporal cache has wrong physical horizon')
    cur=tracks(cache.current_tracked_objects[0])
    record=tracks(scenario.get_tracked_objects_at_iteration(0))
    if cur!=record or set(cur)!=set(frame['anns']['track_tokens']):
        raise ValueError('Source raw tracks changed when forming the current detections cache')
    light_rows=[[(int(x.lane_connector_id),x.status.name) for x in scenario.get_traffic_light_status_at_iteration(i)]
                for i in range(9)]
    expected_red=[len([x for x in ts if x[1]=='RED']) for ts in light_rows]
    _,route_lanes=processor._load_route_dicts(scenario,scenario.get_route_roadblock_ids())
    expected_route_red=[sum(state=='RED' and str(lane) in route_lanes for lane,state in lights) for lights in light_rows]
    actual_red=[len(objects[0]) for objects in cache.observation._occupancy_maps_tl]
    if actual_red!=[expected_route_red[k//5] for k in range(41)]:
        raise ValueError('Native red-light occupancy differs from same-log red lanes on the official time grid')
    coarse=[]
    for step in range(1,9):
        true_track=tracks(scenario.get_tracked_objects_at_iteration(step))
        reused=tracks(cache.future_tracked_objects[step*5-1])
        common=true_track.keys()&reused.keys()
        error=max((float(np.abs(np.asarray(true_track[k][1:3])-np.asarray(reused[k][1:3])).max())
                   for k in common),default=0.)
        if error>1e-6 or not set(true_track).issubset(reused):
            raise ValueError(f'Native cache does not retain exact raw observation positions at 0.5s point {step}')
        coarse.append({'time_s':step*.5,'source_tracks':len(true_track),'time_grid_tracks':len(reused),'max_xy_m':error})
    cache.dump()
    data=lzma.decompress(cache.file_path.read_bytes())
    recovered=pickle.loads(data)
    if (not np.array_equal(pose(recovered.ego_state),observed) or tracks(recovered.current_tracked_objects[0])!=record
            or recovered.timepoint.time_us!=time0):
        raise ValueError('Persisted metric cache does not reproduce original observed ego/traffic')
    dyn=recovered.ego_state.dynamic_car_state
    xyvel=dyn.rear_axle_velocity_2d
    xyacc=dyn.rear_axle_acceleration_2d
    receipt={'actual_source_log':bind(path),'map_root':cache.map_parameters.map_root,'map_version':cache.map_parameters.map_version,
       'map_location':cache.map_parameters.map_name,'real_source_token':frame['token'],'unique_file_token':scenario.token,
       'source_frame_type':cache.scene_type.name,'absolute_t0_us':time0,'position_global_m_rad':observed.tolist(),
       'raw_causal_dynamic_state':expected['speed'],'native_rear_axle_velocity_acceleration':list(map(float,(xyvel.x,xyvel.y,xyacc.x,xyacc.y))),
       'original_raw_route':list(frame['roadblock_ids']),'native_route_lane_ids':sorted(cache.route_lane_ids),
       'raw_past_tracks_total':len(cache.past_detections_tracks),'time0_active_raw_tracks':len(cur),
       'time0_track_content_sha256':json_sha(cur),'future_time_checks':coarse,'raw_source_signal_status':light_rows,
       'raw_red_lights_by_frame':expected_red,'true_raw_route_red_lights_by_frame':expected_route_red,
       'native_route_red_occupancies_10hz':actual_red,
       'IDM_custom_traffic_light_attribute':hasattr(cache,'traffic_light_status'),'exact_cache':bind(cache.file_path),
       'sensors_requested_for_cache':False,'empty_unloaded_lidar_sentinel_frames':sum(x.get('lidar_path') is None for x in frames)}
    return data,receipt


def reproject(plan,source,destination):
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.convert import relative_to_absolute_poses

    # Use the original rear axle as the first object in each 4s physical target.
    anchors=[StateSE2(*x) for x in plan]
    world=relative_to_absolute_poses(StateSE2(*source),anchors)
    world=np.array([[v.x,v.y,v.heading] for v in world])
    d=world[:,:2]-destination[:2]
    c,s=np.cos(destination[2]),np.sin(destination[2])
    yaw=world[:,2]-destination[2]
    return np.column_stack((d[:,0]*c+d[:,1]*s,-d[:,0]*s+d[:,1]*c,np.arctan2(np.sin(yaw),np.cos(yaw))))


def play(payload,command,settings,skip_oracle=False,trace=True):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    cache=pickle.loads(payload)
    sampling,simulator,scorer,traffic=settings
    known=traffic.simulate_environment
    realized=[]
    def track_actual(*args,**kwargs):
        output=known(*args,**kwargs)
        if trace:
            realized.append(json_sha([tracks(s) for s in output]))
        return output
    prediction=Trajectory(np.asarray(command,dtype=np.float64),TrajectorySampling(num_poses=8,interval_length=.5))
    from contextlib import nullcontext
    policy=patch.object(scorer._config,'human_penalty_filter',False) if skip_oracle else nullcontext()
    with policy,patch.object(traffic,'simulate_environment',track_actual):
        result,states=pdm_score(cache,prediction,sampling,simulator,scorer,traffic)
    if not np.isfinite(states).all():
        raise ValueError('Invalid native ego LQR proposal')
    rec=result.iloc[0]
    weights=scorer._config.weighted_metrics_array.copy()
    weights[WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT]=0.
    score=float(rec['multiplicative_metrics_prod']*np.dot(rec['weighted_metrics'],weights)/weights.sum())
    if not np.isfinite(score) or not -1e-9<=score<=1.+1e-9:
        raise ValueError('Invalid source-only no-EC reactive score')
    measures={m:float(rec[m]) for m in ('no_at_fault_collisions','drivable_area_compliance','ego_progress',
           'time_to_collision_within_bound','driving_direction_compliance','lane_keeping','history_comfort','traffic_light_compliance')}
    return {'source_Diagnostic_noEC':score,'native_components':measures,'native_score_field':float(rec['pdm_score']),
            'actual_ego_states_sha256':hashlib.sha256(np.ascontiguousarray(states).tobytes()).hexdigest(),
            'rendered_or_observed_traffic_track_hashes':realized,
            'actual_world_end_state':states[-1,:3].tolist(),'same_local_input_command_sha256':json_sha(np.asarray(command).tolist())}


def model_inputs(bundle,i,side):
    import torch

    j=SCOPES.index(side)
    return (*[torch.from_numpy(np.array(bundle[k][i,j],copy=True)).view(torch.bfloat16)[None] for k in ('z','q')],
             torch.from_numpy(np.array(bundle['aux'][i,j],copy=True))[None])


def gate():
    import torch
    from proposal_ensemble_actor import load_policy
    native=runtime()
    engine=native(2,navhard=True)
    _,rows=roster('fit')
    assets,data=capture('fit')
    torch.set_num_threads(1)
    actor=load_policy(OBS_B)
    home=OUT/'gate'
    home.mkdir(exist_ok=True)
    success={}
    for region,i in read(ROSTER)['gate_by_map'].items():
        p=rows[i]
        created={side:build(p,side,engine,home/'cache') for side in SCOPES}
        move_cache,moved=created['moved']
        parent_cache,parent=created['clean']
        if (moved['map_location']!=region or parent['map_location']!=region
                or parent['absolute_t0_us']-moved['absolute_t0_us']!=p['clock_delta_us']):
            raise ValueError('Unexpected true offset map/time identity')
        if abs(float(np.linalg.norm(np.asarray(moved['position_global_m_rad'][:2])-parent['position_global_m_rad'][:2]))-p['offset_m'])>1e-6:
            raise ValueError('The new actual cache does not carry the originally recorded offset')
        with torch.inference_mode():
            action=actor(*model_inputs(data,i,'moved'))[0].numpy()
        same_world_parent=reproject(action,moved['position_global_m_rad'],parent['position_global_m_rad'])
        comparisons=(('actual_offset_IDM',move_cache,action,False),
                     ('parent_IDM_same_local',parent_cache,action,False),
                     ('parent_IDM_same_local_no_human_filter',parent_cache,action,True),
                     ('parent_IDM_same_world_target_no_human_filter',parent_cache,same_world_parent,True))
        scores={}
        for name,buff,cmd,skip in comparisons:
            first=play(buff,cmd,engine,skip)
            second=play(buff,cmd,engine,skip)
            if first!=second or not first['rendered_or_observed_traffic_track_hashes']:
                raise ValueError('The two independent native IDM replays differ')
            scores[name]=first
        result={'recording':p['recording'],'exact_clean_and_moved':{k:v[1] for k,v in created.items()},
                'source_xyt_actual_B':action.tolist(),'same_world_target_reexpressed_on_parent':same_world_parent.tolist(),
                'native_IDM_equal_two_replays':scores,'same_capture_index':i}
        write(home/f"{p['moved']['token']}.json",result)
        success[region]=bind(home/f"{p['moved']['token']}.json")
        print(region,[(k,round(v['source_Diagnostic_noEC'],4)) for k,v in scores.items()],flush=True)
    write(home/'complete.json',{'passed':len(success),'recordings':len(set(rows[i]['recording'] for i in read(ROSTER)['gate_by_map'].values())),
         'true_camera_causal_capture':bind(assets),'frozen_actor':bind(OBS_B),'target_roster':bind(ROSTER),
         'cases':success,'engine':bind(PIN/'navsim/planning/metric_caching/metric_cache_processor.py'),
         'native_IDM':bind(PIN/'navsim/traffic_agents_policies/navsim_IDM_traffic_agents.py'),
         'metric_scope':'real 4s reactive source diagnostic with official PDM and no two-stage grouping or extended comfort'})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','gate'))
    {'prepare':prepare,'gate':gate}[cli.parse_args().action]()
