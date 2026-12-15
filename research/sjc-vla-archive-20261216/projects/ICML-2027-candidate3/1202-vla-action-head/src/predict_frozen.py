"""Generate predictions from a sealed set of policies without loading any outcome labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from deploy_policy import FrozenPolicy
from pack_labels import atomic_json
from train_head import Population, ROOT


def worker(args, specs):
    data = Population(ROOT / 'cache/corpus-v1' / args.split, torch.device('cuda:0'))
    by_token = {token: i for i, token in enumerate(data.tokens)}
    if args.panel:
        if args.split not in ('TUNE', 'TRAIN'):
            raise ValueError('Final populations require every input')
        wanted = json.loads(args.panel.read_text())['tokens']
        indices = np.asarray([by_token[t] for t in wanted])
    else:
        indices = np.arange(len(data))
    if len(np.unique(indices)) != len(indices):
        raise ValueError('Duplicate evaluation input')
    for spec in specs[args.rank::args.devices]:
        instance = FrozenPolicy(spec, data.device)
        beginning = time.monotonic()
        predictions = []
        for offset in range(0, len(indices), args.batch):
            ix = torch.as_tensor(indices[offset:offset+args.batch], device=data.device)
            ids, _ = instance.decide(data.prefix[ix], data.aux[ix])
            predictions.append(ids.cpu().numpy())
        action_ids = np.concatenate(predictions)
        path = args.out / (spec['name']+'.npz')
        temp = path.with_suffix('.pending.npz')
        positions = instance.commands[torch.as_tensor(action_ids, device=data.device)].float().cpu().numpy()
        if not np.isfinite(positions).all() or positions.shape[:2] != (len(indices), round(4/instance.interval)):
            raise ValueError('Invalid selected trajectory')
        np.savez(temp,token=data.tokens[indices],poses=positions,action_id=action_ids)
        temp.replace(path)
        atomic_json(path.with_suffix('.json'), {'name':spec['name'],'path':str(path),'interval':instance.interval,
                    'count':len(indices),'split':args.split,'output_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                    'spec_sha256':hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest(),
                    'seconds':time.monotonic()-beginning})
        del instance
        torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--specs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--split',choices=['TRAIN','TUNE','TEST','NAVHARD'],required=True)
    parser.add_argument('--panel',type=Path)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--rank',type=int)
    parser.add_argument('--devices',type=int,default=16)
    args=parser.parse_args()
    args.out=args.out.resolve()
    specs=json.loads(args.specs.read_text())['policies']
    n=len({s['name'] for s in specs})
    if not n or n!=len(specs):raise ValueError('Policy names must be distinct')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.rank is not None:
        worker(args,specs)
        return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=args.devices:raise RuntimeError('Allocation mismatch')
    jobs=[]
    for rank,device in enumerate(devices[:n]):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':device}
        log=(args.out/f'rank-{rank}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)]
        jobs.append((rank,subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log))
    failures=[]
    for rank,job,log in jobs:
        if job.wait():failures.append(rank)
        log.close()
    if failures:raise RuntimeError(f'Failed prediction ranks {failures}')
    outputs=[json.loads((args.out/(spec['name']+'.json')).read_text()) for spec in specs]
    atomic_json(args.out/'policies.json',{'policies':outputs})
    atomic_json(args.out/'PASS.json',{'status':'PASS','policies':n,'split':args.split,'rows':outputs[0]['count']})

if __name__=='__main__':main()
