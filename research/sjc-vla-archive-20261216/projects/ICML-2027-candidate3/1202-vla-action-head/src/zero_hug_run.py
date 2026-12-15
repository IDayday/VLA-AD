"""Run an explicitly frozen, paired HUGSIM policy comparison and verify coverage."""

from __future__ import annotations

import argparse
from collections import defaultdict
import errno
import fcntl
import gc
import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import random
import shutil
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

from zero_hug_protocol import (
    ALPA, ALPA_RUNTIME, CONTROLLER, DATA, FROZEN, MAX_FRAMES, METRICS, POLICIES, PRIOR,
    SDK20, SOURCE, TASK, VENDOR, action_seed, assert_file, digest, local, read,
    traffic_seed, validate_plan, write,
)


def configure_simulator(private, output, maps_needed):
    import torch

    private.mkdir(parents=True, exist_ok=True)
    if (torch.version.cuda or '').startswith('12.9') and torch.__version__.startswith('2.8.'):
        native = [SDK20/'hugsim-sdk20/native', SDK20/'alpasim-sdk20/native']
    elif (torch.version.cuda or '').startswith('13.0') and torch.__version__.startswith('2.11.'):
        native = [ALPA_RUNTIME/'native']
    else:
        raise RuntimeError(f'No frozen HUGSIM extension build for torch={torch.__version__} CUDA={torch.version.cuda}')
    paths = [ALPA_RUNTIME/'deps', *native, PRIOR/'runtime/site_v1', SOURCE, SOURCE/'sim',
             VENDOR/'trajdata/src', VENDOR/'nuscenes-devkit/python-sdk', FROZEN, ALPA/'code/hugsim']
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(path)
    map_root = output/'map-cache' if maps_needed else private/'map-cache'
    if maps_needed:
        with (output/'.map.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not map_root.is_dir():
                temporary = output/f'.map-{uuid4().hex}'
                try:
                    shutil.copytree(ALPA_RUNTIME/'map_cache',temporary)
                    temporary.rename(map_root)
                finally:
                    if temporary.exists():
                        shutil.rmtree(temporary)
    else:
        map_root.mkdir(exist_ok=True)
    for name in ('XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','TORCH_EXTENSIONS_DIR','TMPDIR','HUGSIM_OUTPUT_ROOT','HUGSIM_NUSCENES_RAW'):
        path = private/name.lower()
        path.mkdir(exist_ok=True)
        os.environ[name] = str(path)
    os.environ.update(HUGSIM_DATA_ROOT=str(DATA),HUGSIM_MAP_CACHE=str(map_root),HUGSIM_LTF_SCRIPT='',HUGSIM_UNIAD_SCRIPT='',
                      HUGSIM_VAD_SCRIPT='',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    sys.path[:0] = [str(path) for path in paths]
    import tempfile
    import trajdata
    from hg_common import install_camera_isolation

    torch.set_num_threads(1)
    tempfile.tempdir = os.environ['TMPDIR']
    original = trajdata.UnifiedDataset

    def with_private_cache(*args, **kwargs):
        if kwargs.get('cache_location') != '~/.unified_data_cache':
            raise ValueError('Unexpected default HUGSIM map cache')
        return original(*args, **{**kwargs,'cache_location':str(map_root),'num_workers':0})

    trajdata.UnifiedDataset = with_private_cache
    install_camera_isolation()
    from nav_endpoint import install as install_terminal_route
    install_terminal_route()
    return {'torch':torch.__version__,'cuda_abi':torch.version.cuda,'extensions':list(map(str,native)), 'map_cache':str(map_root)}


class Actor:
    def __init__(self, plan_path, private):
        parent,child = socket.socketpair()
        self.connection = Connection(parent.detach())
        private.mkdir(parents=True, exist_ok=True)
        try:
            with child,(private/'actor.log').open('a') as log:
                env = {**os.environ,'PYTHONPATH':str(TASK/'src'),'PYTHONDONTWRITEBYTECODE':'1'}
                self.process = subprocess.Popen([sys.executable,'-B','-u',str(TASK/'src/zero_hug_actor.py'),'serve',
                    '--fd',str(child.fileno()),'--plan',str(plan_path),'--runtime',str(private/'actor-cache')],
                    pass_fds=(child.fileno(),),env=env,stdout=log,stderr=subprocess.STDOUT)
            self.ready = self.receive('READY', 720)
        except BaseException:
            self.close()
            raise

    def receive(self, kind, timeout):
        if not self.connection.poll(timeout):
            raise TimeoutError(f'Timed out waiting for policy {kind}')
        result = self.connection.recv()
        if result['status'] != kind:
            raise RuntimeError(result.get('error',result))
        return result

    def request(self, kind, *args):
        self.connection.send((kind,*args))
        return self.receive(kind,240)

    def close(self):
        try:
            if hasattr(self,'process') and self.process.poll() is None:
                try:
                    self.connection.send(('QUIT',))
                    self.process.wait(timeout=15)
                except (OSError,subprocess.TimeoutExpired):
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
        finally:
            self.connection.close()


def gpu_identity(slot):
    import torch
    props = torch.cuda.get_device_properties(0)
    physical = getattr(props,'uuid',None)
    if physical is None:
        physical = getattr(props,'pci_bus_id',None)
    return {'device':props.name,'assigned_slot':str(slot),'accelerator_identity':str(physical or slot)}


def simulate_episode(actor, case, policy, directory, device, plan_sha256):
    import gymnasium
    import hugsim_env
    import numpy as np
    import open3d
    import torch
    from hg_common import configuration
    from hg_controller_diagnosis import corrected_control
    from sim.utils.score_calculator import hugsim_evaluate
    from sim.utils.sim_utils import traj_transform_to_global

    directory.mkdir(parents=True,exist_ok=False)
    scenario = assert_file(case['source'])
    identifier = case['scenario_id']
    cfg = configuration(scenario,front_only=True)
    if cfg.kinematic.dt != .25 or list(cfg.camera.cams.keys()) != ['CAM_FRONT']:
        raise ValueError('Unexpected camera or simulation step')
    seed = traffic_seed(identifier)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    started = monotonic()
    env = gymnasium.make('hugsim_env/HUGSim-v0',cfg=cfg,output=str(directory))
    try:
        env.reset()
        obs, info = env.reset()
        actor.request('BEGIN',identifier,case['noise'],policy)
        frames = []
        decisions = []
        first_shape = None
        loop_started = monotonic()
        terminated = truncated = False
        while not (terminated or truncated) and len(frames) < MAX_FRAMES:
            step = len(frames)
            image = np.asarray(obs['rgb']['CAM_FRONT'])
            if first_shape is None:
                first_shape = list(image.shape)
                if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.any():
                    raise ValueError('Missing rendered current front RGB')
            allowed = {key:info[key] for key in ('ego_box','timestamp','ego_velo','accelerate','ego_steer','command')}
            actor_started = monotonic()
            reply = actor.request('STEP',image,allowed,step)
            actor_wall = monotonic()-actor_started
            command = np.asarray(reply['submitted'],dtype=np.float64)
            if command.shape != (8,2) or not np.isfinite(command).all() or reply['seed'] != action_seed(identifier,step,case['noise']):
                raise ValueError('Invalid submitted plan or per-step seed')
            control_started = monotonic()
            acceleration,rate = map(float,corrected_control(command,info))
            control_wall = monotonic()-control_started
            if not np.isfinite([acceleration,rate]).all():
                raise ValueError('Nonfinite HUGSIM controls')
            physics_started = monotonic()
            obs,_,terminated,truncated,info = env.step(dict(acc=acceleration,steer_rate=rate))
            physics_wall = monotonic()-physics_started
            # Preserve the original post-step recording convention of r006.
            local_plan = command[:,[1,0]].copy(); local_plan[:,1] *= -1
            absolute = traj_transform_to_global(local_plan,info['ego_box'])
            frames.append(dict(time_stamp=info['timestamp'],is_key_frame=True,ego_box=info['ego_box'],obj_boxes=info['obj_boxes'],
                obj_names=['car']*len(info['obj_boxes']),planned_traj=dict(traj=absolute,timestep=.5),collision=info['collision'],rc=info['rc']))
            decisions.append({**reply,'acceleration':acceleration,'steer_rate':rate,
                'actor_transport_ms':actor_wall*1000,'controller_ms':control_wall*1000,'physics_render_ms':physics_wall*1000})
            if len(frames)%16 == 0 or terminated or truncated:
                write(directory/'LIVE.json',{'frames':len(frames),'seconds':monotonic()-started})
        loop_wall = monotonic()-loop_started
        data = [dict(type='closeloop',frames=frames)]
        data_path = directory/'data.pkl'
        with data_path.open('wb') as stream:
            pickle.dump(data,stream,protocol=pickle.HIGHEST_PROTOCOL)
        ground_path, scene_path = directory/'ground.ply',directory/'scene.ply'
        ground = np.asarray(open3d.io.read_point_cloud(str(ground_path)).points)
        scene = np.asarray(open3d.io.read_point_cloud(str(scene_path)).points)
        stats = hugsim_evaluate(data,ground,scene)
        score_path = directory/'OFFICIAL_METRICS.json'
        write(score_path,stats)
        write(directory/'DECISIONS.json',decisions)
        outcome = {'status':'COMPLETE_ZERO_HUGSIM_EPISODE','case':case,'policy':policy,'controller':CONTROLLER,
            'plan_sha256':plan_sha256,'traffic_seed':seed,'device':device,'actor_runtime':actor.ready,
            'first_rgb_shape':first_shape,'frames':len(frames),'scores':{key:float(stats[key]) for key in METRICS},
            'terminal':{'terminated':bool(terminated),'truncated':bool(truncated),'step_cap':len(frames)==MAX_FRAMES,'collision':bool(info['collision'])},
            'wall_seconds':monotonic()-started,'loop_seconds':loop_wall,
            'latency_ms':{key:dict(zip(('p50','p95'),map(float,np.percentile([row[key] for row in decisions],[50,95]))))
                for key in ('vlm_ms','head_ms','actor_ms','actor_transport_ms','controller_ms','physics_render_ms')},
            'assets':{path.name:digest(path) for path in (data_path,score_path,directory/'DECISIONS.json',ground_path,scene_path)}}
        write(directory/'COMPLETE.json',outcome,immutable=True)
        return outcome
    finally:
        env.close()
        del env
        gc.collect()
        torch.cuda.empty_cache()


def pair_root(output,case):
    return output/'episodes'/case['scenario_id']/f'noise-{case["noise"]}'


def policy_order(index, world):
    return POLICIES if (index+index//world)%2==0 else POLICIES[::-1]


def episode_pair(actor, case, index, output, device, plan_sha256, world):
    root = pair_root(output,case)
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result_file = root/'PAIR.json'
        if result_file.is_file():
            receipt = read(result_file)
            if receipt['case'] != case or receipt['plan_sha256'] != plan_sha256 or receipt['device'] != device:
                raise ValueError(f'Cannot resume pair under a different assignment: {root}')
            return receipt
        order = policy_order(index,world)
        attempt = root/f'attempt-{uuid4().hex}'
        files = {}
        started = monotonic()
        for policy in order:
            execution = attempt/policy
            simulate_episode(actor,case,policy,execution,device,plan_sha256)
            path = execution/'COMPLETE.json'
            files[policy] = {'path':str(path.relative_to(root)),'sha256':digest(path)}
        result = {'status':'COMPLETE_SAME_DEVICE_HUGSIM_PAIR','index':index,'case':case,'plan_sha256':plan_sha256,
                  'device':device,'execution_order':list(order),'episodes':files,'wall_seconds':monotonic()-started}
        write(result_file,result,immutable=True)
        return result


def stop(signum, _):
    raise SystemExit(128+signum)


def worker(plan_path,output,rank,world,slot):
    import torch

    signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGTERM,stop)
    if torch.cuda.device_count() != 1:
        raise ValueError('Each simulation process must own exactly one selected accelerator')
    torch.cuda.set_device(0)
    private = output/f'rank-{rank:02d}'
    plan = read(plan_path)
    cases = plan['cases']
    sha = digest(plan_path)
    assigned = [(index,cases[index]) for index in range(rank,len(cases),world)]
    runtime = configure_simulator(private/'simulator',output,any(case['load_HD_map'] for _,case in assigned))
    device = {'rank':rank,**gpu_identity(slot)}
    write(private/'DEVICE.json',{'device':device,'world':world,'simulator':runtime,'plan_sha256':sha},immutable=True)
    actor = Actor(plan_path,private)
    try:
        print(f'ready rank={rank} device={device} cases={len(assigned)}',flush=True)
        started = monotonic()
        for count,(index,case) in enumerate(assigned,1):
            for retry in range(3):
                try:
                    episode_pair(actor,case,index,output,device,sha,world)
                    break
                except OSError as error:
                    if error.errno not in (errno.ESTALE,errno.EIO,errno.EAGAIN,errno.ETIMEDOUT) or retry==2:
                        raise
                    print(f'Transient storage failure for rank={rank} case={index}: {error}',flush=True)
                    sleep(.25*(2**retry))
            write(private/'LIVE.json',{'rank':rank,'pairs':count,'expected':len(assigned),'elapsed_seconds':monotonic()-started})
            print(f'pair complete rank={rank} pairs={count}/{len(assigned)} elapsed_s={monotonic()-started:.1f}',flush=True)
        write(private/'RANK.json',{'rank':rank,'indices':[index for index,_ in assigned],'plan_sha256':sha})
    finally:
        actor.close()


def check_episode(path,case,policy,device,plan_sha256):
    import numpy as np
    from zero_hug_actor import to_hugsim

    one = read(path)
    if (one['status'] != 'COMPLETE_ZERO_HUGSIM_EPISODE' or one['case'] != case or one['policy'] != policy or
        one['device'] != device or one['plan_sha256'] != plan_sha256 or one['controller'] != CONTROLLER or
        one['traffic_seed'] != traffic_seed(case['scenario_id']) or not 1<=one['frames']<=MAX_FRAMES or
        not any(one['terminal'][key] for key in ('terminated','truncated','step_cap'))):
        raise ValueError(f'Mismatched episode or terminal condition: {path}')
    for name, hash_ in one['assets'].items():
        if digest(path.parent/name) != hash_:
            raise ValueError(f'Episode asset digest mismatch: {path.parent/name}')
    with (path.parent/'data.pkl').open('rb') as stream:
        data = pickle.load(stream)
    if not isinstance(data,list) or len(data)!=1 or data[0]['type']!='closeloop' or len(data[0]['frames'])!=one['frames']:
        raise ValueError(f'Wrong official raw frame coverage: {path}')
    timestamps = []
    for frame in data[0]['frames']:
        coordinates = np.asarray(frame['planned_traj']['traj'])
        # The released recording helper attaches a segment heading to
        # each of the first seven points of the eight-point controller input.
        if (not frame['is_key_frame'] or frame['planned_traj']['timestep']!=.5 or
            coordinates.shape!=(7,3) or not np.isfinite(coordinates).all()):
            raise ValueError(f'Invalid official trajectory recording: {path}')
        timestamps.append(frame['time_stamp'])
    if not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps)>.0):
        raise ValueError(f'Official frame times must be strictly increasing: {path}')
    scores = read(path.parent/'OFFICIAL_METRICS.json')
    if set(one['scores']) != set(METRICS) or any(not math.isfinite(x) or x!=scores[k] for k,x in one['scores'].items()):
        raise ValueError(f'Invalid official metrics: {path}')
    trace = read(path.parent/'DECISIONS.json')
    if len(trace) != one['frames']:
        raise ValueError(f'Wrong decision count: {path}')
    for step,row in enumerate(trace):
        if row['step'] != step or row['seed'] != action_seed(case['scenario_id'],step,case['noise']):
            raise ValueError(f'Per-step seed mismatch: {path} step {step}')
        expected = to_hugsim(row['native_plan'],policy)
        if not np.array_equal(expected,np.asarray(row['submitted'])):
            raise ValueError(f'Plan adaptation mismatch: {path} step {step}')
        if policy == 'action_head':
            from tracking_geometry import load_vocabulary
            vocabulary = _get_vocabulary(load_vocabulary)
            if (not isinstance(row['choice'],int) or not 0<=row['choice']<8192 or row['choice'] not in row['shortlist'] or
                not np.array_equal(row['native_plan'],vocabulary[row['choice']])):
                raise ValueError(f'Submitted action differs from the selected command: {path} step {step}')
        elif row['choice'] is not None or row['shortlist']:
            raise ValueError(f'Official IL baseline must submit one DDIM sample: {path} step {step}')
    return one,{key:trace[0][key] for key in ('camera_sha256','input_state_sha256')}


def _get_vocabulary(loader):
    if not hasattr(_get_vocabulary,'bank'):
        _get_vocabulary.bank = loader()
    return _get_vocabulary.bank


def aggregate(covered):
    import numpy as np

    stats = {}
    for name,predicate in [('all',lambda row:True), *[(d,lambda row,d=d:row['dataset']==d)
            for d in sorted({row['dataset'] for row,_ in covered})],
            *[(f'noise-{n}',lambda row,n=n:row['noise']==n) for n in sorted({row['noise'] for row,_ in covered})]]:
        rows = [(case,scores) for case,scores in covered if predicate(case)]
        recon = defaultdict(list)
        for case,scores in rows:
            recon[case['reconstruction']].append([scores['action_head'][field]-scores['il_base'][field] for field in METRICS])
        means = {policy:{m:float(np.mean([scores[policy][m] for _,scores in rows])) for m in METRICS} for policy in POLICIES}
        difference = {m:means['action_head'][m]-means['il_base'][m] for m in METRICS}
        group_sums = np.array([np.sum(recon[name],axis=0) for name in sorted(recon)])
        counts = np.array([len(recon[name]) for name in sorted(recon)])
        interval = None
        if len(recon)>1:
            samples = np.random.default_rng(20261202).integers(0,len(recon),size=(4096,len(recon)))
            bootstrap = group_sums[samples].sum(axis=1)/counts[samples].sum(axis=1,keepdims=True)
            shares = np.quantile(bootstrap,[.025,.975],axis=0).T
            interval = {m:list(map(float,pair)) for m,pair in zip(METRICS,shares,strict=True)}
        stats[name] = {'pairs':len(rows),'reconstructions':len(recon),'scores':means,'action_minus_il':difference,'clustered_ci95':interval}
    return stats


def verify(plan_path,output,world):
    from statistics import median
    started = monotonic()
    sys.path.insert(0,str(FROZEN))
    plan = read(plan_path)
    cases = plan['cases']
    sha = digest(plan_path)
    expected = {pair_root(output,case)/'PAIR.json' for case in cases}
    found = set((output/'episodes').glob('*/*/noise-*/PAIR.json'))
    if expected != found:
        raise ValueError(f'Episode pair coverage {len(found & expected)}/{len(expected)}, extra={len(found-expected)}')
    devices = []
    for rank in range(world):
        private = output/f'rank-{rank:02d}'
        device, rank_end = read(private/'DEVICE.json'),read(private/'RANK.json')
        if (rank_end['rank'] != rank or rank_end['indices'] != list(range(rank,len(cases),world)) or
            rank_end['plan_sha256'] != sha or device['plan_sha256'] != sha or device['world'] != world):
            raise ValueError(f'Wrong completed rank coverage: {private}')
        devices.append(device['device'])
    if len({row['accelerator_identity'] for row in devices}) != world:
        raise ValueError('Two ranks identify the same physical accelerator')
    covered = []
    wall = {policy:[] for policy in POLICIES}
    frames = {policy:0 for policy in POLICIES}
    for index,case in enumerate(cases):
        root = pair_root(output,case)
        pair = read(root/'PAIR.json')
        device = devices[index%world]
        if (pair['status'] != 'COMPLETE_SAME_DEVICE_HUGSIM_PAIR' or pair['case'] != case or pair['index'] != index or
            pair['device'] != device or pair['plan_sha256'] != sha or set(pair['episodes']) != set(POLICIES) or
            pair['execution_order'] != list(policy_order(index,world))):
            raise ValueError(f'Pair identity disagreement: {root}')
        records = {}; first = []
        for policy in POLICIES:
            ref = pair['episodes'][policy]
            path = (root/ref['path']).resolve()
            if not path.is_relative_to(root) or digest(path) != ref['sha256']:
                raise ValueError('Episode receipt changed or escaped its pair folder')
            episode,input_signature = check_episode(path,case,policy,device,sha)
            first.append(input_signature)
            records[policy] = episode['scores']
            wall[policy].append(episode['wall_seconds']); frames[policy] += episode['frames']
        if first[0] != first[1]:
            raise ValueError(f'Paired policies did not receive identical reset observations: {root}')
        covered.append((case,records))
    receipt = {'status':'PASS_HUGSIM_PAIRED_COVERAGE' if plan['scope']=='full' else 'PASS_HUGSIM_ENGINEERING_GATE',
        'scope':plan['scope'],'plan_sha256':sha,'device_count':world,'pairs':len(covered),'episodes':2*len(covered),
        'scenarios':len({case['scenario_id'] for case in cases}),'frames':frames,
        'episode_seconds':{p:{'median':median(wall[p]),'sum':sum(wall[p])} for p in POLICIES},
        'aggregates':aggregate(covered),'verify_seconds':monotonic()-started}
    write(output/'ACCEPTANCE.json',receipt)
    print(f'PASS {plan["scope"]}: {len(cases)} paired cases on {world} devices',flush=True)


def run_all(plan_path,output,mode):
    slots = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    world = 1 if mode=='dsw' else 16
    if (len(slots)!=world or len(set(slots))!=world or any(not slot.strip() for slot in slots)):
        raise ValueError(f'Expected exactly {world} explicitly assigned GPU/PPU IDs')
    if mode=='dlc' and socket.gethostname().split('.')[0]!=os.environ.get('ZERO_HUG_DLC_NODE','dlcapsaa397jh5ti-master-0'):
        raise RuntimeError('HUGSIM job is not on the bound node')
    plan = read(plan_path)
    validate_plan(plan,world)
    output.mkdir(parents=True,exist_ok=True)
    write(output/'RUN.json',{'plan_path':str(plan_path),'plan_sha256':digest(plan_path),'mode':mode,
          'node':socket.gethostname(),'device_slots':slots,'world':world},immutable=True)
    start = monotonic()
    workers = []
    codes = []
    signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGTERM,stop)
    try:
        for rank,slot in enumerate(slots):
            with (output/f'rank-{rank:02d}.log').open('a') as log:
                command = [sys.executable,'-B','-u',__file__,'worker','--plan',str(plan_path),'--output',str(output),
                           '--rank',str(rank),'--world',str(world),'--slot',slot]
                workers.append((rank,subprocess.Popen(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':slot},stdout=log,stderr=subprocess.STDOUT)))
        last_pairs = None
        while any(process.poll() is None for _,process in workers):
            receipts = [output/f'rank-{rank:02d}/LIVE.json' for rank,_ in workers]
            pairs = sum(read(path)['pairs'] for path in receipts if path.is_file())
            if pairs != last_pairs:
                print(f'HUGSIM pairs={pairs}/{len(plan["cases"])} elapsed_s={monotonic()-start:.1f}',flush=True)
                last_pairs = pairs
            sleep(5)
        codes = [(rank,process.wait()) for rank,process in workers]
    finally:
        for _,process in workers:
            if process.poll() is None:
                process.terminate(); process.wait()
    write(output/'TIMING.json',{'wall_seconds':monotonic()-start,'devices':world,'exit_codes':codes})
    if any(code for _,code in codes):
        raise RuntimeError(f'One or more HUGSIM ranks failed: {codes}')
    verify(plan_path,output,world)


def probe(root):
    root = local(root)
    root.mkdir(parents=True,exist_ok=True)
    runtime = configure_simulator(root/'probe',root,False)
    import gymnasium
    import hugsim_env
    import open3d
    import simple_knn._C
    import importlib.util
    from hg_common import configuration
    from hg_controller_diagnosis import corrected_control
    from zero_hug_protocol import population, cases_for
    import numpy as np

    cfg = configuration(Path(cases_for(population(verify_files=False),'single')[0]['source']['path']),front_only=True)
    values = []
    for curvature in (0.,-.02,.02):
        ticks = np.arange(1,9)*.5
        p = np.stack([curvature*ticks**2,ticks],axis=-1)
        values.append(list(map(float,corrected_control(p,{'ego_velo':1.,'ego_steer':0.}))))
    if abs(values[0][1])>1e-8 or not values[1][1]<0<values[2][1] or cfg.kinematic.dt!=.25:
        raise ValueError('Frozen corrected heading geometry failed')
    write(root/'ABI.json',{'status':'PASS_STATIC_SIM_IMPORT_AND_CONTROLLER_FIXTURE','runtime':runtime,
          'paths':{name:importlib.util.find_spec(name).origin for name in ('gymnasium','hugsim_env','open3d','gsplat','simple_knn._C','tinycudann')},
          'synthetic_curvature_controls':values,'simulation_dt_s':float(cfg.kinematic.dt),'cameras':list(cfg.camera.cams)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    s = sub.add_parser('probe'); s.add_argument('--output',type=Path,required=True)
    for name in ('run','worker','verify'):
        s=sub.add_parser(name);s.add_argument('--plan',type=Path,required=True);s.add_argument('--output',type=Path,required=True)
        if name=='run':s.add_argument('--mode',choices=('dsw','dlc'),required=True)
        else:s.add_argument('--world',type=int,required=True)
        if name=='worker':s.add_argument('--rank',type=int,required=True);s.add_argument('--slot',required=True)
    args = p.parse_args()
    if args.command=='probe':probe(args.output)
    elif args.command=='run':run_all(local(args.plan),local(args.output),args.mode)
    elif args.command=='worker':worker(local(args.plan),local(args.output),args.rank,args.world,args.slot)
    else:verify(local(args.plan),local(args.output),args.world)
