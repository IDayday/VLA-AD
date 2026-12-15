"""Infer paired candidate trajectories, with independent model RNG reset per case."""
import argparse
import hashlib
import json
from pathlib import Path

from adapter import configure, infer, observations
import numpy as np
import torch

TASK=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('plan',type=Path)
    p.add_argument('model',choices=['1.5','edge-single'])
    p.add_argument('variants',nargs='+',choices=['baseline','three','history','history-three','jitter','wide'])
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--ranks',type=int,default=1)
    p.add_argument('--stage',required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[20261121])
    a=p.parse_args()
    if torch.cuda.device_count()!=1:
        raise ValueError('One physical PPU per rank required')
    torch.set_num_threads(1)
    model=infer.load_model(a.model)
    cameras=tuple(model.camera_ids)
    cases=json.loads(a.plan.read_text())[a.rank::a.ranks]
    output=TASK/'work'/a.stage/a.model
    for c in cases:
        for variant in a.variants:
            if (a.model=='1.5' and variant=='jitter') or (a.model!='1.5' and variant not in ['baseline','jitter','wide']):
                raise ValueError('Incompatible variant')
            path=output/variant/(c['token']+'.json')
            identity=dict(model=a.model,token=c['token'],variant=variant,seeds=a.seeds,
                          manifest=hashlib.sha256(a.plan.read_bytes()).hexdigest())
            if path.exists():
                prior=infer.read(path)
                if any(prior[k]!=v for k,v in identity.items()):
                    raise ValueError(path)
                continue
            configure(model,a.model,variant,cameras)
            obs=observations(c,model,a.model,variant)
            plans=[]
            for seed in a.seeds:
                pred=model.predict(infer.PredictionInput(**obs,inference_seed=seed))
                plans.append(infer.trajectory(pred).tolist())
            infer.write(path,dict(identity,plans=plans,candidate_count=1,device=str(torch.cuda.get_device_properties(0).uuid)))
        print(a.rank,c['token'],flush=True)
if __name__=='__main__':
    main()
