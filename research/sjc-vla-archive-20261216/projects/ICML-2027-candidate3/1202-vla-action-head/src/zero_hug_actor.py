"""Isolated model process for the HUGSIM current-front ReCogDrive policy pair."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np

from zero_hug_protocol import FROZEN, IL_NATIVE, IL_ORIGINAL, NOISES, TASK, action_seed, local, model_spec, read, write
from vlm_prefix import UPSTREAM, ReCogDrivePrefix, configure_runtime


def native_il(path, runtime):
    """Load the strictly validated published IL head exported with its native config."""
    from tracking_geometry import activate_runtime
    activate_runtime('v1.1', runtime/'navsim-v11')
    compatible = TASK.parents[1]/'ICML-Drive-Composition/1202-factorial-policy/results/public_recog/runtime/deps'
    sys.path.insert(0, str(compatible))
    # Preserve the pinned NAVSIM import ahead of the historical model snapshot.
    sys.path.append(str(UPSTREAM.parent))
    import torch
    from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
    package = torch.load(path, map_location='cpu', weights_only=False)
    head = ReCogDriveDiffusionPlanner(package['config'])
    head.load_state_dict(package['state'], strict=True)
    if tuple(head.ddim_t.tolist()) != (80,60,40,20,0):
        raise ValueError('Published IL sampler deviates from the frozen five-step chain')
    return head.float().eval().requires_grad_(False)


def il_plan(head, hidden, aux, seed):
    import torch
    z = head.feature_encoder(hidden)
    history = head.his_traj_encoder(aux[:, None, :12]).repeat(1,8,1)
    state = head.ego_status_encoder(aux[:,12:20])
    generator = torch.Generator(device=z.device).manual_seed(seed)
    draws = [torch.randn((1,8,3),device=z.device,dtype=torch.float32,generator=generator) for _ in range(6)]
    x = draws[0]
    for j, time in enumerate(head.ddim_t):
        t = head.make_timesteps(1,time,z.device)
        at = head.make_timesteps(1,j,z.device)
        mean, log_variance, _ = head.p_mean_variance(x,t,at,z,history,state,False)
        std = torch.exp(.5*log_variance).to(z.dtype).clamp_min(getattr(head,'eval_min_sampling_denoising_std',.0001))
        x = mean+std*draws[j+1].clamp(-1.,1.)
    cap = getattr(head,'final_action_clip_value',1.)
    return head.denorm_odo(x.clamp(-cap,cap))[0]


def half_second_commands(commands, interval=.1):
    commands = np.asarray(commands,dtype=np.float64)
    expected = (40,3) if interval == .1 else (8,3)
    if interval not in (.1,.5) or commands.shape != expected or not np.isfinite(commands).all():
        raise ValueError(f'Expected finite ego-local (forward,left,yaw) plan at {interval} s')
    return commands[4::5] if interval == .1 else commands


def to_hugsim(commands, policy, interval=.1):
    from hg_observations import to_lidar
    return to_lidar(half_second_commands(commands,interval if policy=='action_head' else .5))


class FrozenAction:
    def __init__(self, model, device):
        import torch

        if 'deploy' in model:
            from deploy_policy import FrozenPolicy
            self.policy = FrozenPolicy(model['deploy'],device)
            self.interval = self.policy.interval
            self.options = {}
        else:
            from action_head import ActionHead, HeadConfig
            package = torch.load(model['checkpoint']['path'], map_location='cpu', weights_only=True)
            fields = model['head'] if model['head'] is not None else package.get('config')
            if not isinstance(fields,dict):
                raise ValueError('An explicit HeadConfig mapping or checkpoint config is required')
            self.policy = ActionHead(HeadConfig(**fields),model['cells']['path'],
                                     str(Path(model['tracking_table']['path']).parent),device)
            key = model['state_key']
            self.policy.load_state_dict(package if key is None else package[key],strict=True)
            self.policy.eval().requires_grad_(False)
            self.interval = .1
            self.options = model['decision']

    def decide(self, prefix, aux):
        choice, probes = self.policy.decide(prefix,aux,**self.options)
        selected = int(choice.item())
        shortlist = [] if probes is None else [int(k) for k in probes[0].cpu().tolist()]
        return self.policy.commands[selected].cpu().numpy(),selected,shortlist


class PolicyPair:
    def __init__(self, model, il_weights, device, runtime):
        configure_runtime(runtime)
        for name in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR'):
            path = runtime/name.lower()
            path.mkdir(parents=True, exist_ok=True)
            os.environ[name] = str(path)
        os.environ['TORCH_COMPILE_DISABLE'] = '1'
        sys.path[:0] = [str(TASK/'cache/vlm-deps'), str(FROZEN)]
        import torch

        self.device = torch.device(device)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.front = ReCogDrivePrefix(device)
        self.new = FrozenAction(model,device)
        self.base = native_il(il_weights, runtime).to(self.device)
        self.history = None
        self.policy = None

    def begin(self, scenario, noise, policy):
        from hg_observations import ObservationHistory
        if noise not in NOISES or policy not in ('il_base','action_head'):
            raise ValueError('Unexpected policy/seed in frozen episode')
        self.history = ObservationHistory(scenario)
        self.scenario = scenario
        self.noise, self.policy, self.step_index = noise, policy, 0

    def predict(self, image, states, *, policy, seed):
        import torch

        t0 = perf_counter()
        native = policy == 'il_base'
        with torch.inference_mode():
            observed = self.front.encode(image, states, return_hidden=native)
            t1 = perf_counter()
            aux = torch.as_tensor(observed['aux'], device=self.device)[None]
            if native:
                hidden = torch.as_tensor(observed['hidden'],device=self.device)[None]
                commands = il_plan(self.base, hidden, aux, seed).cpu().numpy()
                choice, shortlist = None, []
            else:
                prefix = torch.as_tensor(observed['prefix'],device=self.device)[None]
                commands, choice, shortlist = self.new.decide(prefix, aux)
        t2 = perf_counter()
        submitted = to_hugsim(commands, policy, self.new.interval)
        receipt = {'native_plan': commands.tolist(), 'submitted': submitted.tolist(), 'choice': choice,
                   'shortlist': shortlist, 'seed': seed, 'vlm_ms': 1000*(t1-t0), 'head_ms': 1000*(t2-t1),
                   'actor_ms': 1000*(t2-t0),
                   'input_state_sha256': hashlib.sha256(np.asarray(observed['aux'],dtype=np.float32).tobytes()).hexdigest()}
        if not native:
            receipt['prefix_sha256'] = hashlib.sha256(observed['prefix'].tobytes()).hexdigest()
        return receipt

    def step(self, image, info, step):
        if self.history is None or step != self.step_index:
            raise ValueError('Actor received an out-of-order replanning step')
        if set(info) != {'ego_box','timestamp','ego_velo','accelerate','ego_steer','command'}:
            raise ValueError('Actor received unexpected observation fields')
        payload = self.history.payload({'rgb': {'CAM_FRONT': image}}, info, step)
        # r006 uses lossless PNG at the observation boundary.
        from PIL import Image
        with Image.open(BytesIO(payload['jpeg'][0])) as exact_front:
            states = payload['case']['raw_states']
            receipt = self.predict(exact_front,states,policy=self.policy,seed=action_seed(self.scenario,step,self.noise))
        self.step_index += 1
        return {**receipt, 'step': step, 'camera_sha256': hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()}


def serve(fd, plan_path, runtime):
    with Connection(fd) as connection:
        try:
            plan = read(plan_path)
            pair = PolicyPair(plan['model'],plan['native_il']['path'],'cuda:0',runtime)
            import torch
            connection.send({'status':'READY','device':torch.cuda.get_device_name(0),'torch':torch.__version__,
                             'cuda_abi':torch.version.cuda})
            while True:
                kind, *args = connection.recv()
                if kind == 'QUIT':
                    return
                if kind == 'BEGIN':
                    pair.begin(*args)
                    response = {}
                elif kind == 'STEP':
                    response = pair.step(*args)
                else:
                    raise ValueError(f'Unknown actor request: {kind}')
                connection.send({'status':kind, **response})
        except Exception:
            connection.send({'status':'FAILED','error':traceback.format_exc()})
            raise


def fixture(config, output, device):
    from vlm_extract import policy_inputs
    from vlm_loader import VLMFeatureStore

    spec = model_spec(config)
    pair = PolicyPair(spec,read(IL_NATIVE/'COMPLETE.json')['weights']['path'],device,
                      TASK/'cache/zero_hug-runtime/fixture')
    row = read(TASK/'cache/vlm-manifests/TRAIN.json')['rows'][0]
    image, states = policy_inputs(row)
    from hg_observations import coordinate_checks
    calibration = coordinate_checks()
    out = []
    for arm in ('il_base','action_head'):
        receipt = pair.predict(image,states,policy=arm,seed=action_seed(f'NAVTRAIN/{row["token"]}',0,0))
        out.append({'policy':arm,**receipt})
    import torch
    raw_il = torch.load(IL_ORIGINAL,map_location='cpu',weights_only=False)['state_dict']
    namespace = 'agent.action_head.'
    initial = {k.removeprefix(namespace):v for k,v in raw_il.items()
               if k.startswith(namespace) and not k.startswith(f'{namespace}old_policy.')}
    active = pair.base.state_dict()
    if set(initial)!=set(active) or any(not torch.equal(initial[k],active[k].cpu()) for k in initial):
        raise ValueError('Frozen original IL parameters differ from the extracted native IL head')
    store = VLMFeatureStore(TASK/'cache/vlm-smoke/TRAIN',allow_partial=True)
    cached = store[row['token']]
    digest = hashlib.sha256(cached['prefix'].tobytes()).hexdigest()
    if digest!=out[-1]['prefix_sha256']:
        raise ValueError('Native actor step changed the established raw-to-prefix observation')
    timed = {arm:[] for arm in ('il_base','action_head')}
    for _ in range(3):
        for arm in timed:
            value = pair.predict(image,states,policy=arm,seed=action_seed(f'NAVTRAIN/{row["token"]}',0,0))
            specific = out[0 if arm=='il_base' else 1]
            if value['native_plan']!=specific['native_plan'] or value['choice']!=specific['choice']:
                raise ValueError('Policy output changed when replaying the same frozen NAVTRAIN fixture')
            timed[arm].append({k:value[k] for k in ('vlm_ms','head_ms','actor_ms')})
    if device.startswith('cuda'):
        peak = torch.cuda.max_memory_allocated()
    else:
        peak = None
    write(output,{'status':'PASS_NAVTRAIN_HUGSIM_ACTOR_FIXTURE','scope':'TRAIN raw image, no HUGSIM rendering or scores',
                  'token':row['token'],'coordinates':calibration,'results':out,'peak_gpu_bytes':peak,
                  'published_il_parameters_bit_exact':len(initial),'known_train_prefix_bit_exact':True,
                  'hot_replay_timings_ms':timed})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action',required=True)
    s = sub.add_parser('serve'); s.add_argument('--fd',type=int,required=True);s.add_argument('--plan',type=Path,required=True)
    s.add_argument('--runtime',type=Path,required=True)
    f = sub.add_parser('fixture');f.add_argument('--model',type=Path,required=True);f.add_argument('--output',type=Path,required=True)
    f.add_argument('--device',default='cuda:0')
    args = p.parse_args()
    if args.action == 'serve':
        serve(args.fd,args.plan,local(args.runtime))
    else:
        fixture(args.model,args.output,args.device)
