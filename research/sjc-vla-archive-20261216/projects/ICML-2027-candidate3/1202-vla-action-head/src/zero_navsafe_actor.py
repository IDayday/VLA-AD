"""The isolated, frozen paired policy backend for the official NavSafe adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter
import traceback

import numpy as np

from zero_navsafe_protocol import IL_ORIGINAL, POLICIES, SEEDS, SOURCE, TASK, local, model_spec, read, write
from zero_hug_actor import FrozenAction, half_second_commands
from vlm_prefix import ReCogDrivePrefix, configure_runtime, load_file_module


def states_from_observations(history,status):
    history = np.asarray(history,dtype=np.float64)
    status = np.asarray(status,dtype=np.float32)
    if history.shape!=(4,3) or status.shape!=(8,) or not np.isfinite(history).all() or not np.isfinite(status).all():
        raise ValueError('Expected finite 4×3 current-local past poses and 8-D current state')
    if not np.allclose(history[-1],0.,rtol=0,atol=1e-6) or not np.isin(status[:4],(0.,1.)).all() or status[:4].sum()!=1.:
        raise ValueError('Unexpected current-local origin or official route one-hot')
    command = status[:4].copy()
    # The official NavSafe prompt uses UNKNOWN for this fourth slot. Keep its
    # original categorical value in the action-state vector for both heads.
    text_command = command.copy()
    if text_command[3]==1.:
        text_command[3] = 0.
    states = [{'ego2global_translation':[float(x),float(y),0.],
               'ego2global_rotation':[math.cos(yaw*.5),0.,0.,math.sin(yaw*.5)],
               'ego_dynamic_state':status[4:].tolist(),'driving_command':text_command.tolist()}
              for x,y,yaw in history]
    return states,command


def make_il(device,path):
    import torch
    server = load_file_module('zero_navsafe_official_recogdrive_server',
                              SOURCE/'navsafe/modelzoo/navsim/vla_server/recogdrive_server.py')
    cfg = server.make_planner_config('small')
    cfg.vlm_size = 'small'
    planner = server.ReCogDriveDiffusionPlanner(cfg).to(device)
    state = torch.load(path,map_location='cpu',weights_only=False)['state_dict']
    prefix = 'agent.action_head.'
    policy_weights = {k.removeprefix(prefix):v for k,v in state.items()
                      if k.startswith(prefix) and not k.startswith(f'{prefix}old_policy.')}
    planner.load_state_dict(policy_weights,strict=True)
    if len(policy_weights)!=347 or planner.ddim_t.tolist()!=[80,60,40,20,0]:
        raise ValueError('Unexpected published IL tensors or DDIM horizon')
    return planner.eval().requires_grad_(False)


class FrozenPolicy:
    def __init__(self, config, il, policy, seed, runtime, device='cuda:0'):
        configure_runtime(runtime)
        for name in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR'):
            path=runtime/name.lower(); path.mkdir(parents=True,exist_ok=True); os.environ[name]=str(path)
        os.environ['TORCH_COMPILE_DISABLE']='1'
        sys.path.insert(0,str(TASK/'cache/vlm-deps'))
        if policy=='il_base':
            sys.path.insert(0,str(TASK.parents[1]/'ICML-Drive-Composition/1202-factorial-policy/results/public_recog/runtime/deps'))
        import torch

        self.policy = policy
        self.seed = seed
        self.device = torch.device(device)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.encoder=ReCogDrivePrefix(device)
        if policy=='il_base':
            self.head=make_il(device,il)
        else:
            self.head=FrozenAction(config,device)
        self.count=0
        self.reset_seed()

    def reset_seed(self):
        import torch
        random.seed(self.seed); np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.device.type=='cuda':
            torch.cuda.manual_seed(self.seed)

    def infer(self, image, history, status):
        import torch

        started=perf_counter()
        states,command=states_from_observations(history,status)
        native=self.policy=='il_base'
        with torch.inference_mode():
            observed=self.encoder.encode(image,states,return_hidden=native)
            observed['aux'][12:16]=command; observed['aux'][20:24]=command
            vlm_time=perf_counter()-started
            aux=torch.as_tensor(observed['aux'],device=self.device)[None]
            if native:
                from transformers.feature_extraction_utils import BatchFeature
                hidden=torch.as_tensor(observed['hidden'],device=self.device)[None]
                dtype=next(self.head.parameters()).dtype
                pose=aux[:,:12].to(dtype)
                state=aux[:,12:20].to(dtype)
                features=BatchFeature({'state':torch.cat([state,pose],dim=1),'his_traj':pose,'status_feature':state})
                plan=self.head.get_action(hidden.to(dtype),features)['pred_traj'][0].float().cpu().numpy()
                selected,shortlist=None,[]
            else:
                features=torch.as_tensor(observed['prefix'],device=self.device)[None]
                native_plan,selected,shortlist=self.head.decide(features,aux)
                plan=half_second_commands(native_plan,self.head.interval)
        ended=perf_counter()
        if plan.shape!=(8,3) or not np.isfinite(plan).all():
            raise ValueError('Invalid 2 Hz ReCogDrive trajectory')
        self.count+=1
        return {'trajectory':plan.tolist(),'choice':selected,'shortlist':shortlist,
                'vlm_ms':vlm_time*1000,'head_ms':(ended-started-vlm_time)*1000,'actor_ms':(ended-started)*1000,
                'aux':observed['aux'].tolist(),'prefix_sha256':hashlib.sha256(observed['prefix'].tobytes()).hexdigest()}


def serve(frozen,policy,seed,runtime):
    plan=read(frozen)
    model=FrozenPolicy(plan['model'],plan['published_il']['path'],policy,seed,runtime)
    print('READY',flush=True)
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if set(request)!= {'image_npy','history','status'}:
                raise ValueError('Actor receives the official observed RGB/history/status only')
            image=np.load(request['image_npy'],allow_pickle=False)
            if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:
                raise ValueError('Unexpected official RGB frame')
            result=model.infer(image,request['history'],request['status'])
            print(json.dumps(result,allow_nan=False),flush=True)
        except Exception as error:
            print(json.dumps({'error':str(error),'traceback':traceback.format_exc()}),flush=True)


def fixture(model,output):
    from PIL import Image
    from vlm_extract import policy_inputs
    from vlm_prefix import observations
    config=model_spec(model)
    row=read(TASK/'cache/vlm-manifests/TRAIN.json')['rows'][0]
    image_path,raw_states=policy_inputs(row)
    history,_,aux=observations(raw_states)
    with Image.open(image_path) as image:
        front=np.asarray(image.convert('RGB'))
    results=[]
    for policy in POLICIES:
        model=FrozenPolicy(config,str(IL_ORIGINAL),policy,SEEDS[0],TASK/'cache/zero_navsafe-runtime'/f'fixture-{policy}')
        first=model.infer(front,history,aux[12:20]); model.reset_seed()
        replay=model.infer(front,history,aux[12:20])
        if first['trajectory']!=replay['trajectory'] or first['prefix_sha256']!=replay['prefix_sha256']:
            raise ValueError('Same seed and observed NAVTRAIN frame did not reproduce the trajectory')
        np.testing.assert_allclose(first['aux'],aux,atol=1e-6,rtol=0)
        results.append({'policy':policy,'fixture':replay})
        del model
    if results[0]['fixture']['prefix_sha256']!=results[1]['fixture']['prefix_sha256']:
        raise ValueError('The two policies are not fed the same frozen prefix')
    unknown=aux[12:20].copy();unknown[:4]=[0,0,0,1];unknown_state,unknown_aux=states_from_observations(history,unknown)
    assert unknown_state[-1]['driving_command']==[0.,0.,0.,0.] and unknown_aux.tolist()==[0.,0.,0.,1.]
    write(output,{'status':'PASS_NAVTRAIN_NAVSAFE_POLICY_FIXTURE','token':row['token'],'seed':SEEDS[0],
                  'uses_only_NAVTRAIN':True,'official_unknown_route_semantics':True,'both_prefixes_bit_exact':True,
                  'policies':results})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='command',required=True)
    s=subs.add_parser('serve');s.add_argument('--plan',required=True,type=Path);s.add_argument('--policy',choices=POLICIES,required=True)
    s.add_argument('--seed',choices=SEEDS,type=int,required=True);s.add_argument('--runtime',type=Path,required=True)
    f=subs.add_parser('fixture');f.add_argument('--model',type=Path,required=True);f.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='serve':serve(a.plan,a.policy,a.seed,local(a.runtime))
    else:fixture(a.model,a.output)
