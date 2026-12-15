"""Apply the selected NAVSIM policy to a manifest of genuine NAVSIM cases."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

from adapter import configure, infer, observations
from cohorts import TASK
from resample import prepare

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['1.5','edge-single'])
    parser.add_argument('manifest',type=Path,help='JSON list with token, raw_path, sensor_root and frame_index')
    parser.add_argument('output',type=Path)
    parser.add_argument('--policy',default='accepted',choices=['accepted','baseline','history','three','history-three','wide','jitter','flow','cfg','route'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[20261121])
    args=parser.parse_args()
    name=args.model
    policy=args.policy
    if policy=='accepted':
        policy=infer.read(TASK/'work/policy.json')[name]
    supported={'1.5':{'baseline','history','three','history-three','wide','flow','cfg','route'},
               'edge-single':{'baseline','wide','jitter','flow','route'}}[name]
    if policy not in supported:
        parser.error(f'{policy} incompatible with {name}')
    if policy=='cfg':
        import alpamayo1_5.models.alpamayo1_5 as sdk
        expected=hashlib.sha256((TASK/'work/navigation/alpamayo1_5.py').read_bytes()).digest()
        if hashlib.sha256(Path(sdk.__file__).read_bytes()).digest()!=expected:
            parser.error('Use run_policy.sh for the private SDK compatibility mount')
    if not args.output.resolve().is_relative_to(TASK.parent.resolve()):
        parser.error('Output belongs inside the Alpamayo project')
    rows=infer.read(args.manifest)
    tokens=[c['token'] for c in rows]
    if not rows or len(set(tokens))!=len(tokens) or len(set(args.seeds))!=len(args.seeds):
        parser.error('Empty manifest or duplicate scene or seed')
    if torch.cuda.device_count()!=1:
        parser.error('Expose one device per process')
    model=infer.load_model(name)
    torch.set_num_threads(1)
    cameras=tuple(model.camera_ids)
    if policy=='cfg':
        model._cfg_guidance_weight=1.5
    configure(model,name,policy,cameras)
    for case in rows:
        token=case['token']
        if '/' in token or token in {'.','..'}:
            raise ValueError('Invalid token')
        path=args.output/(token+'.json')
        case_hash=hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()
        if path.exists():
            saved=infer.read(path)
            if (saved.get('source_sha256'),saved.get('model'),saved.get('token'),saved.get('seeds'),saved.get('variant'))!=(
                    case_hash,name,token,args.seeds,policy):
                raise ValueError(f'Existing result has a different source or policy: {path}')
            existing=np.asarray(saved['plans'],dtype=float)
            if existing.shape!=(len(args.seeds),8,3) or not np.isfinite(existing).all():
                raise ValueError(f'Invalid saved trajectory {path}')
            continue
        if case.get('synthetic') and case['frame_index']==-1:
            matches=[i for i,f in enumerate(infer.log(case['raw_path'])) if f['token']==token]
            if len(matches)!=1:
                raise ValueError('Unresolved synthetic frame')
            case=dict(case,frame_index=matches[0])
        obs=prepare(case,model,name,policy) if policy=='flow' else observations(case,model,name,policy)
        if policy=='route':
            from route import route_text
            route_text(obs)
        plans=[infer.trajectory(model.predict(infer.PredictionInput(**obs,inference_seed=seed))).tolist() for seed in args.seeds]
        infer.write(path,dict(token=token,model=name,seeds=args.seeds,variant=policy,source_sha256=case_hash,device=str(torch.cuda.get_device_properties(0).uuid),candidate_count=1,plans=plans))
if __name__=='__main__':
    main()
