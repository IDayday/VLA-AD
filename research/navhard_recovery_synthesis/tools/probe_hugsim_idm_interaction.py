"""Exercise original HUGSIM IDM with a controlled ego-braking counterfactual.

Loads the exact IDM and constant_headaway source AST without importing HUGSIM's
unrelated map/planner dependencies. This unit test has no image or real map;
it is not a physically qualified recovery scene or a closed-loop benchmark.
"""
import ast
import hashlib
import json
import math
import os
from copy import deepcopy
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'repos/HUGSIM/sim/utils/agent_controller.py'
out=ROOT/'operations/hugsim_idm_interaction_20261125/results'

def main():
    code=source.read_text();tree=ast.parse(code)
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('IDM','constant_headaway')]
    assert {n.name for n in nodes}=={'IDM','constant_headaway'}
    namespace={'torch':torch,'math':math,'deepcopy':deepcopy}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
    IDM=namespace['IDM']; predict=namespace['constant_headaway']
    path=torch.stack((torch.zeros(601),torch.arange(601)*0.2,torch.zeros(601)),dim=1)
    dt=.1
    def rollout(brake):
        model=IDM(v0=10.,s0=4.,T=1.5,a=2.,b=4.,delta=4.,lookahead_path_length=500,lead_distance_threshold=1.)
        follower=torch.tensor([0.,0.,0.,8.]);ego=torch.tensor([0.,20.,0.,8.]);history=[]
        for step in range(41):
            assert torch.isfinite(follower).all() and torch.isfinite(ego).all()
            history.append({'step':step,'time':step*dt,'follower':follower.tolist(),'ego':ego.tolist(),'center_gap_m':float(ego[1]-follower[1])})
            if step==40:break
            neighbors=predict(ego[None,:],num_steps=20,dt=dt)
            follower=model.update(follower,path,dt,neighbors)
            if brake and step>=5:ego[3]=torch.clamp(ego[3]-.3,min=0.)
            ego[1]+=ego[3]*dt
        return history
    steady=rollout(False);brake=rollout(True);again=rollout(True)
    assert brake==again,'determinism mismatch'
    assert all(r['center_gap_m']>4.0 for r in steady+brake)
    assert brake[-1]['follower'][3]<steady[-1]['follower'][3], 'follower did not respond to ego braking'
    out.mkdir(parents=True,exist_ok=False)
    result={'status':'passed','test_data_used':False,'optimizer_updates':0,'GPU_hours':0,
            'controller_source':str(source),'controller_sha256':hashlib.sha256(code.encode()).hexdigest(),
            'extraction':'unchanged AST for IDM class and constant_headaway; imports resolved explicitly',
            'horizon_s':4.,'dt_s':dt,'states':{'ego_steady':steady,'ego_braking':brake},
            'steady_end_follower_speed_mps':steady[-1]['follower'][3],
            'braking_end_follower_speed_mps':brake[-1]['follower'][3],
            'minimum_center_gap_m':min(r['center_gap_m'] for r in brake),
            'scope':'1D straight-line unit test using predetermined ego profiles; no map, visual rendering, model policy or qualified recovery data'}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='states'}),flush=True)

if __name__=='__main__':main()
