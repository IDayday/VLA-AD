"""Exercise the exact epoch-4 frozen-vision nCoC training configuration."""

import argparse
from collections import defaultdict
from itertools import zip_longest
import json
from pathlib import Path
import time

from accelerate.utils import send_to_device
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from joint import FROZEN, TRAINABLE, UPDATE_PROBES, write_json
from navsim_data import load, observation


TASK=Path(__file__).resolve().parents[1]
MODEL=TASK.parent.parent/'Alpamayo/1210-edge-navsim-llm-only'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('index',type=Path)
    parser.add_argument('receipt',type=Path)
    parser.add_argument('--examples',type=int,default=3)
    args=parser.parse_args()
    cfg=OmegaConf.load(MODEL/'configs/joint.yaml')
    ranking=json.loads((TASK/'inputs/navsafe-ranking.json').read_text())
    cfg.model.pretrained_model_name_or_path=ranking['checkpoint']
    cfg.model.audit_isolation=True
    cfg.data.train_dataset.index_dir=str(args.index.resolve())
    if list(cfg.data.train_dataset.preprocess.label_components)!=['traj_future']:
        raise ValueError('Expected future-trajectory supervision with no CoC label')
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    device=torch.device('cuda',0)
    model=instantiate(cfg.model,_convert_='partial').to(device).train()
    dataset=instantiate(cfg.data.train_dataset,_partial_=True,_convert_='partial')(model_config=model.config)
    collate=instantiate(cfg.data.collator,_partial_=True,_convert_='partial')(model_config=model.config)
    named=dict(model.named_parameters())
    freeze=[param for name,param in named.items() if name.startswith(FROZEN)]
    if not freeze or any(param.requires_grad!=name.startswith(TRAINABLE) for name,param in named.items()):
        raise ValueError('nCoC freezing scope differs from the epoch-4 recipe')
    torch.cuda.reset_peak_memory_stats()
    examples=[]
    count=min(args.examples,len(dataset))
    if count<1:
        raise ValueError('No training examples to verify')
    categories=defaultdict(list)
    for index,(_,key,_) in enumerate(dataset.rows):
        categories[key.rsplit('-',1)[0]].append(index)
    if count>=len(categories):
        groups=[]
        for indices in categories.values():
            center=len(indices)//2
            groups.append([indices[center],*indices[:center],*indices[center+1:]])
        checks=[i for band in zip_longest(*groups) for i in band if i is not None][:count]
    else:
        checks=[offset*(len(dataset)-1)//max(1,count-1) for offset in range(count)]
    for i in checks:
        started=time.monotonic()
        sample=dataset[i]
        token,key,point=dataset.rows[i]
        root,frames,inputs=load(dataset.directory/f'{key}.inputs.pkl')
        raw=observation(root,[frames[j] for j in range(point-3,point+1)],*inputs[point],dataset.wide,dataset.bounds)
        if (tuple(raw['image_frames'].shape)!=(22,1,3,480,832)
                or tuple(raw['ego_history_xyz'].shape)!=(1,20,3)
                or tuple(sample['ego_future_xyz'].shape)!=(1,64,3)
                or not bool(sample['ego_future_xyz'].isfinite().all()) or token!=sample['clip_id']):
            raise ValueError(f'Invalid nCoC input geometry {key}')
        batch=send_to_device(collate([sample]),device)
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=model(**batch)
        if not bool(output.loss.isfinite()):
            raise ValueError(f'Non-finite nCoC training loss {key}')
        output.loss.backward()
        norms={}
        for name in UPDATE_PROBES:
            grad=named[name].grad
            if grad is None or not bool(grad.isfinite().all()) or not bool(grad.ne(0).any()):
                raise ValueError(f'Missing finite nonzero gradient for {name}')
            norms[name]=float(grad.float().norm())
        if any(parameter.grad is not None for parameter in freeze):
            raise ValueError('Frozen vision or projection acquired a gradient')
        result=dict(sample_id=key,token=token,loss=float(output.loss.detach()),gradient_norms=norms,
                    sample_count=22,history_count=20,future_count=64,seconds=time.monotonic()-started)
        examples.append(result)
        print(result,flush=True)
        del output,batch,raw
    write_json(args.receipt,dict(status='PASS',checkpoint=ranking['checkpoint'],recipe=str(MODEL/'configs/joint.yaml'),
                                expert_isolation=model.isolation_receipt,frozen_parameter_tensors=len(freeze),
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(),examples=examples))


if __name__=='__main__':
    main()
