"""Paired corrected-heading HUGSIM on a single, separately frozen recorded reconstruction."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import pickle
import sys
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import yaml

from hug_scene_0010_provenance import DATA, HOME, KEY, RAW, SCENE, TABLES, TASK, UP, once, read, signed


sys.path.insert(0,str(TASK/'src/edge_hugsim'))
import run as official


CONTROL='corrected_heading_v1'
J='proposal-ensemble-se2-mean'
HARD='six-hard-mean'
REC=TASK/'runtime/edge-evening/hugsim'/CONTROL
SCRIPT=Path(__file__).resolve()
SCENARIOS=HOME/'scenarios/compatible/nuscenes'
SEEDS=tuple(range(20261122,20261138))
LOCK=HOME/'pre-outcome-lock.json'
AUDIT=HOME/'recorded-scene-audit.json'
METRICS=('hdscore','rc','pdms','nc','dac','ttc','c')


def freeze():
    audit=read(AUDIT)
    census=read(official.POPULATION)
    if (len(census)!=436 or len({row['reconstruction'] for row in census})!=81
            or any(row['reconstruction'].endswith('/'+KEY) for row in census)
            or not audit['camera_exactness']['every_reconstructed_timestamp_has_an_existing_original_exposure_neighbor']
            or audit['camera_exactness']['front_recorded_route_p95_residual_m']>2.5):
        raise ValueError('An untouched native reconstruction needs all original cameras with reproducible geometry')
    entries={}
    for arm in (J,HARD):
        root=REC/arm/'full'
        protocol=root/'protocol.json'
        native=root/'complete.json'
        result=read(native)
        if (result['arm'],result['scenes'],result['controller'])!=(arm,436,CONTROL):
            raise ValueError('Use the unchanged released paired arms')
        if result['protocol_sha256']!=signed(protocol)['sha256']:
            raise ValueError('Original HUGSIM actor protocol changed')
        cfg=read(protocol)['models'][arm]
        for key in ('weights','plugin'):
            if signed(Path(cfg[key]))['sha256']!=cfg[key+'_sha256']:
                raise ValueError('A prior actor was changed')
        entries[arm]={'entry':cfg,'previous_formal_protocol':signed(protocol),'previous_formal_native':signed(native)}
    weights=read(Path(entries[HARD]['entry']['weights']))
    if (weights['alpha']!=0. or weights['original_actor']['sha256']!=entries[J]['entry']['plugin_sha256']
            or weights['original_weights']['sha256']!=entries[J]['entry']['weights_sha256']):
        raise ValueError('Use the original same-score hard choice from the matched budget study')
    categories={r['token']:r['name'] for r in read(TABLES/'category.json')}
    observed={row['token']:categories[row['category_token']] for row in read(TABLES/'instance.json')
              if row['token'] in audit['recorded_dynamic_actors']}
    if set(observed)!=set(audit['recorded_dynamic_actors']):
        raise ValueError('Every rendered agent needs its own native instance identity and collision semantics')
    case={'mode':'recorded_replay','plan_list':[],'iteration':30000,'sh_degree':3,'load_HD_map':True,
          'white_background':False,'data_device':'cpu','data_type':'nuscenes','start_euler':[0.,0.,0.],
          'start_ab':[0.,0.],'start_velo':audit['native_sim_start_speed_ms'],
          'start_steer':audit['native_sim_start_steer_rad_from_signed_yaw_rate'],
          'target':audit['ego_ground_route_length_m'],'scene_name':KEY,'affine':True,'quiet':False,
          'ignore_dynamic':False,'unicycle':False}
    SCENARIOS.mkdir(exist_ok=True,parents=True)
    candidates=[]
    for i,seed in enumerate(SEEDS):
        name=f'{KEY}-recorded-{i:02}'
        path=SCENARIOS/f'{name}.yaml'
        payload=yaml.safe_dump(case,sort_keys=True)
        if not path.is_file():
            path.write_text(payload)
        elif path.read_text()!=payload:
            raise ValueError('The source-derived replay configuration changed')
        candidates.append({'model':'edge-single','controller':CONTROL,'seed':seed,'scenario_id':'nuscenes/'+name,
                            'scenario':str(path),'yaml_sha256':signed(path)['sha256'],'dataset':'nuscenes',
                            'load_HD_map':True,'reconstruction':'nuscenes/'+KEY,'mode':'recorded_replay'})
    prior=read(REC/J/'full/protocol.json')
    lock={'scope':'One previously unused reconstruction; matched repeated seeds are not independent maps',
          'audit':signed(AUDIT),'original_official_436_roster':signed(official.POPULATION),
          'source_scene_model':signed(SCENE/'scene.pth'),'pinned_closed_loop_program':signed(Path(official.__file__)),
          'standalone_program':signed(SCRIPT),'exact_heads':entries,'cases':candidates,'native_actor_classes':observed,
          'agent_motion':'Original visible same-scene actor poses in native reconstruction coordinates, interpolated inside recorded support only',
          'route':'Original reconstructed front camera ground pose series, native HD and official native score',
          'initialization':'First original recorded camera and pose, initial forward speed and steering from signed CAN yaw rate',
          'formal_step_limit_4hz':audit['usable_physics_steps_4hz'],'engineering_step_limit_4hz':12,
          'camera_source':'One packaged reconstruction uses the official standard six-camera rig',
          'official_control_and_scorer':CONTROL,'original_J_controller':prior['controller']}
    once(LOCK,lock)
    return lock


class RecordedAgents:
    def __init__(self,case,scene_path,dt,unified_map,ground):
        data=read(SCENE/'meta_data.json')
        front=[row for row in data['frames'] if '/CAM_FRONT/' in row['rgb_path']]
        if case or unified_map is None or dt!=.25 or Path(scene_path)!=SCENE:
            raise ValueError('Only the fixed actual recorded actors and standard 4Hz/map configuration are permitted')
        self.tracks={}
        self.ckpts={}
        self.wlhs={}
        for token,verts in data['verts'].items():
            states=[(r['timestamp'],np.array(r['dynamics'][token])) for r in front if token in r['dynamics']]
            times=np.array([s[0] for s in states])
            objects=np.array([s[1] for s in states])
            self.tracks[token]=(times,objects[:,:3,3],Slerp(times,Rotation.from_matrix(objects[:,:3,:3])))
            self.ckpts[token]=str(SCENE/f'dynamic_{token}.pth')
            self.wlhs[token]=np.ptp(verts,axis=0).tolist()

    def update_agent_route(self):
        return None

    def active(self,elapsed):
        return [token for token,(times,_,_) in self.tracks.items() if times[0]<=elapsed<=times[-1]]

    def plan_traj(self,elapsed,ego):
        import torch

        poses={}
        for token in self.active(elapsed):
            times,xyz,yaw=self.tracks[token]
            transform=np.eye(4)
            transform[:3,:3]=yaw(elapsed).as_matrix()
            transform[:3,3]=[np.interp(elapsed,times,dim) for dim in xyz.T]
            poses[token]=torch.from_numpy(transform.astype(np.float32)).cuda()
        return [poses,{}]


@contextmanager
def observation_and_categories(simulator,folder,lock,limit,actor):
    import gymnasium
    from hugsim_env.envs import hug_sim
    from sim.utils import score_calculator

    make=gymnasium.make
    score=score_calculator.hugsim_evaluate
    real={}
    classes=lock['native_actor_classes']

    def environment(*args,**kwargs):
        env=make(*args,**kwargs)
        real['agents']=env.unwrapped.planner
        step=env.step

        def bounded(action):
            obs,reward,terminated,truncated,info=step(action)
            return obs,reward,terminated,truncated or round(info['timestamp']*4)>=limit,info

        env.step=bounded
        return env

    def source_score(data,ground,scene):
        for frame in data[0]['frames']:
            active=real['agents'].active(frame['time_stamp'])
            if len(active)!=len(frame['obj_boxes']):
                raise ValueError('Rendered and scored same-scene agents disagree')
            frame['obj_names']=['car' if classes[token].startswith('vehicle.') else classes[token] for token in active]
        with (folder/'data.pkl').open('wb') as raw:
            pickle.dump(data,raw,protocol=pickle.HIGHEST_PROTOCOL)
        return score(data,ground,scene)

    with (patch.object(hug_sim,'planner',RecordedAgents),patch.object(gymnasium,'make',environment),
          patch.object(score_calculator,'hugsim_evaluate',source_score),patch.object(simulator,'DATA',HOME),
          official.trace_simulator(simulator,actor)):
        yield


def rows(run):
    lock=read(LOCK)
    picked=lock['cases'][:1] if run['engineering'] else lock['cases']
    if len(picked)!=run['num_scenarios']:
        raise ValueError('Wrong standalone replay roster')
    return picked


def worker(root,rank,world):
    lock=read(LOCK)
    run_file=root/'protocol.json'
    run=read(run_file)
    official.simulator_environment(root,rank,True)
    os.environ['HUGSIM_NUSCENES_RAW']=str(RAW)
    sys.path.append(str(official.ALPA_SIM_CODE))
    from batch import check_case
    from nav_endpoint import install
    import simulator
    sys.path.append(str(official.EARLY))
    from hugsim_idm_limit import install as install_idm_limit

    install()
    recovery=install_idm_limit()
    limit=lock['engineering_step_limit_4hz' if run['engineering'] else 'formal_step_limit_4hz']
    for arm in (J,HARD):
        actor=official.create_actor(simulator.Actor,run_file,arm,root/f'worker-{rank:03d}'/f'{arm}.actor.log')
        try:
            once(root/f'worker-{rank:03d}'/f'{arm}.device.json',actor.device)
            for case in rows(run)[rank::world]:
                folder=official.scene_folder(root,arm,case)
                if (folder/'accepted.json').is_file():
                    _,receipt=official.verify_trace(folder,case,check_case,accept=False)
                    if read(folder/'accepted.json')!=receipt:
                        raise ValueError('Existing genuinely completed episode has changed')
                    continue
                if folder.exists():
                    folder.rename(folder.with_name(f'{folder.name}-incomplete-{uuid4().hex}'))
                folder.mkdir(parents=True)
                actor.scenario=case['scenario_id']
                recovery.clear()
                with observation_and_categories(simulator,folder,lock,limit,actor):
                    observed=simulator.run_episode(actor,case,folder)
                official.write_json(folder/'EDGE_TRACE.json',{'steps':actor.steps,'applied':actor.applied,
                                    'idm_endpoint_events':list(recovery)})
                official.verify_trace(folder,case,check_case)
                print(arm,case['scenario_id'],observed['frames'],flush=True)
        finally:
            actor.close()


def aggregate(root,run,cases,devices):
    from batch import check_case

    identities={}
    results=[]
    for case in cases:
        paired={}
        for arm in (J,HARD):
            folder=official.scene_folder(root,arm,case)
            final,audit=official.verify_trace(folder,case,check_case,accept=False)
            if read(folder/'accepted.json')!=audit:
                raise ValueError('Native acceptance changed')
            paired[arm]={'scores':final['raw_official_scores'],'physical_steps':final['frames'],'terminal':final['terminal'],
                         'seed':final['simulator_seed'],'initial':audit['first'],'official':signed(folder/'COMPLETE.json')}
        if any(paired[J][name]!=paired[HARD][name] for name in ('seed','initial')):
            raise ValueError('Different initial rendered image, ego, history, or scene seed in paired comparison')
        identities[case['scenario_id']]=paired
        results.append({k:paired[J]['scores'][k]-paired[HARD]['scores'][k] for k in METRICS})
    final={'scope':'separate one previously unused reconstruction', 'source':signed(LOCK),'number_of_reconstructions':1,
           'seed_pairs':len(cases),'devices':devices,'controller':CONTROL,'engineering':run['engineering'],
           'official_native_scores':identities,'paired_mean_J_minus_same_slot_hard':{k:float(np.mean([r[k] for r in results])) for k in METRICS},
           'no_independent_map_confidence_interval_from_seeds':True,'no_merge_with_436':True}
    once(root/'complete.json',final)
    return final


def launch(stage):
    lock=freeze()
    if stage=='full' and not (HOME/'smoke/complete.json').is_file():
        raise ValueError('Require a true engineered route, renderer, action and scorer check first')
    root=HOME/stage
    root.mkdir(parents=True,exist_ok=True)
    maps=root/'map-cache'
    prior_cache=TASK/'runtime/edge-hugsim/proposals-v1/map-cache'
    if not maps.exists() and prior_cache.is_dir():
        maps.symlink_to(prior_cache,target_is_directory=True)
    prior=read(REC/J/'full/protocol.json')
    models={arm:item['entry'] for arm,item in lock['exact_heads'].items()}
    run={**prior,'models':models,'controller':CONTROL,'engineering':stage=='smoke',
         'num_scenarios':1 if stage=='smoke' else len(SEEDS),
         'official_436_is_not_this_population':True,'standalone_frozen_scene_and_seed_set':signed(LOCK),
         'sources':[*prior['sources'],signed(SCRIPT),signed(LOCK)]}
    once(root/'protocol.json',run)
    library=TASK.parents[1]/'Alpamayo/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu'
    sys.path.append(str(official.ALPA_SIM_CODE))
    with (patch.object(official,'case_rows',rows),patch.object(official,'collect',aggregate),
          patch.object(official,'__file__',str(SCRIPT)),patch.dict(os.environ,LD_LIBRARY_PATH=str(library)+':'+os.getenv('LD_LIBRARY_PATH',''))):
        official.launch(root)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','smoke','full','worker'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--world',type=int,default=1)
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.out,args.rank,args.world)
    elif args.phase=='freeze':
        freeze()
    else:
        launch(args.phase)
