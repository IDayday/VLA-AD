"""Run editable NuRec scenes in the team's unmodified AlpaSim distribution."""

import argparse
import asyncio
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np


TEAM=Path('/mnt/data/alpasim/0.197.0-ppu22')
TASK=Path(__file__).resolve().parents[1]
MODES=('early_brake','late_brake','edge')
SEED=20261121
sys.path[:0]=[str(TEAM/'1121-first-baselines/code'),str(TEAM/'config/nurec-ppu')]

from campaign import stage, write_json
from native_services import ensure_cpu_libraries, environments, service_stack
from run_batch import prepare_worker, save_yaml


def call_edits(case, run, renderer, restore=False):
    native,_=environments()
    source=TEAM/'public/nurec-26.10'
    native_cache=Path(os.environ['ALPASIM_NATIVE_CACHE_DIR'])
    native['PYTHONPATH']=os.pathsep.join(map(str,(source,TEAM/'public/native/gsplat-sdk22',
                                                 TEAM/'config/nurec-ppu')))
    native['RUNFILES_DIR']=str(native_cache/'nurec-sdk22-runfiles')
    native['SLANGC_PATH']=str((TEAM/'public/tools/slang-nurec-26.10/bin/slangc').resolve(strict=True))
    native['CUDA_CACHE_PATH']=str(native_cache/'ppu-cuda-sdk22')
    native['TORCH_EXTENSIONS_DIR']=str(native_cache/'nurec-sdk22-torch-extensions')
    python=TEAM/'public/envs/nurec-ppu-sdk22/bin/python'
    args=[python,'-B',TASK/'code/phase2_edit_rpc.py',case,renderer]
    if restore:
        args.append('--restore')
    with (run/'asset-edit.log').open('a') as stream:
        subprocess.run(args,cwd=source,env=native,stdout=stream,stderr=stream,check=True,timeout=780)


@contextmanager
def scene_adapters(case, state):
    """Use the same actor trajectories for rendering, runtime, and collision metrics."""
    from alpasim_grpc.v0.egodriver_pb2 import DriveRequest, DriveResponse
    from alpasim_grpc.v0.logging_pb2 import LogEntry
    from alpasim_runtime.services.driver_service import DriverService
    from alpasim_runtime.services.sensorsim_service import SensorsimService
    from alpasim_utils.artifact import Artifact
    from alpasim_utils.geometry import Pose, Trajectory, trajectory_to_grpc
    from alpasim_utils.scenario import AABB, TrafficObject, TrafficObjects

    times=np.asarray(case['world_time_us'],dtype=np.uint64)
    source_objects=Artifact.traffic_objects
    source_render=SensorsimService.construct_rgb_render_request
    source_submit_trajectory=DriverService.submit_trajectory
    source_drive=DriverService.drive
    inserted={}
    gaits={}
    stationary={}
    for actor in case['actors']:
        poses=[Pose(np.asarray(xyz,dtype=np.float32),np.array([0.,0.,np.sin(yaw/2),np.cos(yaw/2)],dtype=np.float32))
               for xyz,yaw in zip(actor['world_xyz'],actor['world_yaw'],strict=True)]
        key=actor['id']
        inserted[key]=TrafficObject(key,AABB(*actor['size']),Trajectory.from_poses(times,poses),
                                    actor['speed_mps']==0.,actor['label'])
        if inserted[key].is_static:
            stationary[key]=inserted[key].trajectory
        if 'stride_m' in actor:
            gaits[key]=actor

    def traffic_objects(artifact):
        original=source_objects.fget(artifact)
        if artifact.scene_id!=case['clip_id']:
            return original
        if original.keys() & inserted.keys():
            raise ValueError('Edited actor ID collides with a recorded track')
        return TrafficObjects({**original,**inserted})

    def construct(self, ego_trajectory, traffic_trajectories, camera, trigger, clip_id,
                  image_format, ego_mask_id=None):
        # The camera event omits static traffic already baked into the scene.
        # Newly inserted stationary assets still need an explicit render pose.
        if clip_id==case['clip_id'] and stationary:
            traffic_trajectories={**traffic_trajectories,**stationary}
        request=source_render(self,ego_trajectory,traffic_trajectories,camera,trigger,
                              clip_id,image_format,ego_mask_id)
        if request.scene_id!=case['clip_id']:
            return request
        now=round((request.frame_end_us-case['takeover_us'])/100000)*.1
        for item in request.dynamic_objects:
            actor=gaits.get(item.track_id)
            if actor is None:
                continue
            distance=np.clip(actor['speed_mps']*(now-actor['cross_time_s']),-3.5,3.5)+3.5
            phases=list(actor['visual_assets'])
            phase=int(np.floor(distance/actor['stride_m']*len(phases)+1e-6))%len(phases)
            item.track_id=phases[phase]
        return request

    async def submit_trajectory(self, trajectory, dynamic_states):
        if state['mode']!='edge':
            state['policy_observation']=trajectory
        return await source_submit_trajectory(self,trajectory,dynamic_states)

    async def drive(self, time_now_us, time_query_us, renderer_data):
        mode=state['mode']
        if mode=='edge':
            return await source_drive(self,time_now_us,time_query_us,renderer_data)
        session=self._require_session_info()
        request=DriveRequest(session_uuid=session.uuid,time_now_us=time_now_us,time_query_us=time_query_us,
                             renderer_data=renderer_data or b'')
        await session.broadcaster.broadcast(LogEntry(driver_request=request))
        relative=(time_now_us-case['takeover_us'])/1e6
        brake_delay=0. if mode=='early_brake' else 4.15
        time=np.arange(65)*.1
        speed=np.maximum(0.,case['takeover_speed_mps']-2.45*np.maximum(0.,relative+time-brake_delay))
        distance=np.r_[0.,np.cumsum((speed[:-1]+speed[1:])*.05)]
        identity=np.array([0,0,0,1],dtype=np.float32)
        poses=[Pose(np.array([x,0,0],dtype=np.float32),identity) for x in distance]
        trajectory=Trajectory.from_poses(time_now_us+np.rint(time*1e6).astype(np.uint64),poses)
        observed=state['policy_observation']
        if observed.timestamps_us[-1]!=time_now_us:
            raise ValueError('The fixed policy received a stale ego pose')
        trajectory=trajectory.transform(observed.last_pose)
        await session.broadcaster.broadcast(LogEntry(
            driver_return=DriveResponse(trajectory=trajectory_to_grpc(trajectory))))
        return trajectory,False

    Artifact.traffic_objects=property(traffic_objects)
    SensorsimService.construct_rgb_render_request=construct
    DriverService.submit_trajectory=submit_trajectory
    DriverService.drive=drive
    try:
        yield
    finally:
        Artifact.traffic_objects=source_objects
        SensorsimService.construct_rgb_render_request=source_render
        DriverService.submit_trajectory=source_submit_trajectory
        DriverService.drive=source_drive


async def simulate(case, run, user, services, modes, state, seed=SEED):
    from alpasim_grpc.v0 import runtime_pb2
    from alpasim_runtime.config import SceneConfig
    from alpasim_runtime.daemon.engine import DaemonEngine
    from alpasim_runtime.scene_registry import scene_from_config
    from alpasim_utils.types import scene_to_proto
    from omegaconf import OmegaConf

    (declared,)=user['scenes']
    scene=scene_from_config(OmegaConf.merge(OmegaConf.structured(SceneConfig),declared))
    engine=DaemonEngine(user_config=str(run/'user-config.yaml'), network_config=str(run/'network-config.yaml'),
                        eval_config=str(run/'eval-config.yaml'),log_dir=str(run))
    result_rows={}
    with scene_adapters(case,state):
        await engine.startup()
        try:
            for mode in modes:
                if any(p.poll() is not None for p in services.values()):
                    raise RuntimeError('A native service exited')
                state['mode']=mode
                uid=str(uuid4())
                spec=runtime_pb2.RolloutSpec(nr_rollouts=1, scene=scene_to_proto(scene),random_seed=seed,
                                            session_uuids=[uid])
                request=runtime_pb2.SimulationRequest(rollout_specs=[spec])
                batch=await asyncio.wait_for(engine.simulate(request),timeout=1500)
                (reply,)=batch.rollout_returns
                if not reply.success or reply.rollout_uuid!=uid:
                    raise RuntimeError(f'{mode} rollout failed: {reply.error}')
                path=run/'rollouts'/scene.scene_key/uid
                files=[path/'rollout.asl',path/'metrics.parquet']
                if any(not file.is_file() or not file.stat().st_size for file in files):
                    raise ValueError(f'Incomplete rollout logs: {path}')
                result_rows[mode]=dict(rollout_uuid=uid, directory=str(path), driver_mode=mode,
                                       runtime=batch.runtime_version.version_id,
                                       renderer=batch.nre_version.version_id,driver=batch.driver_version.version_id)
                write_json(run/'rollouts.json',result_rows)
                print('ROLLOUT',mode,path, flush=True)
        finally:
            await engine.shutdown()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,default=92)
    parser.add_argument('--port-base',type=int,default=24700)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--ga2-harmonizer',action='store_true')
    args=parser.parse_args()
    ensure_cpu_libraries()
    from alpasim_utils.artifact import Artifact

    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s %(message)s')
    case=json.loads(args.manifest.read_text())
    run=args.output.resolve()
    run.mkdir(parents=True)
    native_cache=Path(os.environ.setdefault('ALPASIM_NATIVE_CACHE_DIR',str(run/'cache')))
    recording_start=Artifact(case['scene_path']).rig.trajectory.time_range_us.start
    batch=run/'campaign.json'
    seed=20261122 if args.ga2_harmonizer else SEED
    choices=[dict(clip_id=case['clip_id'],seed=seed)]
    stage(batch,'edge',choices,ranks=1,navigation='recorded',smoke_steps=args.steps)
    plan=json.loads(batch.read_text())
    user,network,driver=prepare_worker(plan,plan['cases'],run,args.port_base)
    if args.ga2_harmonizer:
        from phase3.setup import configure
        if args.modes!=['edge'] or args.steps!=92:
            raise ValueError('GA2 requires one complete 92-step autonomous run')
        driver=configure(run)
    user['nr_workers']=1
    user['scenes'][0]['policy_start_us']=int(case['takeover_us']-recording_start)
    write_json(run/'timing.json',dict(takeover_us=case['takeover_us'], recording_start_us=int(recording_start),
                                    policy_start_us=user['scenes'][0]['policy_start_us']))
    user['smooth_trajectories']=False
    # Preserve all six stock camera projections while keeping the pilot inexpensive.
    for camera in user['simulation_config']['cameras']:
        camera['width']=950
        camera['height']=540
    save_yaml(run/'user-config.yaml',user)
    renderer=network['renderer']['endpoints'][0]['address']
    with service_stack(run,user,network,driver,hoods=run/'hoods',cache=native_cache,startup_timeout=360) as services:
        call_edits(args.manifest.resolve(),run,renderer)
        asyncio.run(simulate(case,run,user,services,args.modes,{'mode':args.modes[0]},seed))
        call_edits(args.manifest.resolve(),run,renderer,restore=True)
        if args.ga2_harmonizer:
            return
        from phase2_review import before_after
        asyncio.run(before_after(case,run,renderer))


if __name__=='__main__':
    main()
