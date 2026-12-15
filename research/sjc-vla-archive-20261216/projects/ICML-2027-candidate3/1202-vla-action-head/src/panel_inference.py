"""Generate trajectories using only token identifiers, observed VLM prefixes and ego history."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from deploy_policy import FrozenPolicy
from pack_labels import atomic_json

ROOT = Path(__file__).resolve().parents[1]
SENSORS = {'front':'corpus-v1', 'multi':'multiview-corpus'}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Observations:
    def __init__(self,sensor,split):
        folder=ROOT/'cache'/SENSORS[sensor]/split
        receipt=read(folder/'complete.json')
        if receipt['split']!=split or receipt['status']!='PASS':
            raise ValueError(f'Unexpected feature source {folder}')
        self.tokens=np.load(folder/'tokens.npy',allow_pickle=False)
        self.prefix=np.load(folder/'prefix.npy',mmap_mode='r',allow_pickle=False)
        self.aux=np.load(folder/'aux.npy',mmap_mode='r',allow_pickle=False)
        self.index={t:i for i,t in enumerate(self.tokens)}
        if not len(self.tokens)==len(self.index)==len(self.prefix)==len(self.aux):
            raise ValueError('Duplicate or missing observations')
        self.receipt=sha(folder/'complete.json')

    def predict(self,model,tokens,batch):
        indices=np.array([self.index[t] for t in tokens])
        ids=[]
        for start in range(0,len(indices),batch):
            ix=indices[start:start+batch]
            p=torch.from_numpy(self.prefix[ix]).to(model.device)
            a=torch.from_numpy(self.aux[ix]).to(model.device)
            selected,_=model.decide(p,a)
            ids.append(selected.cpu().numpy())
        return np.concatenate(ids)


def rank_work(a,contract,devices):
    panel=read(a.panel)
    if panel['split']!='TUNE' or len(panel['tokens'])!=len(set(panel['tokens'])):
        raise ValueError('A development or confirmation panel is required')
    if a.scope=='confirmation' and (len(panel['tokens'])!=15859 or
            contract['source_sha256'].get(str(a.panel.resolve()))!=sha(a.panel)):
        raise ValueError('Unrecognized held-out panel')
    stores={}
    for spec in contract['policies'][a.rank::devices]:
        if spec['sensor'] not in stores:
            stores[spec['sensor']]=Observations(spec['sensor'],'TUNE')
        source=stores[spec['sensor']]
        model=FrozenPolicy(spec,'cuda:0')
        batch=contract['batch']
        if sha(spec['dev_prediction'])!=spec['dev_sha256']:
            raise ValueError('Source development predictions changed')
        with np.load(spec['dev_prediction'],allow_pickle=False) as dev:
            check_tokens=dev['token'][:2*batch]
            check_ids=source.predict(model,check_tokens,batch)
            if not np.array_equal(check_ids,dev['action_id'][:len(check_ids)]):
                raise ValueError(f'Action replay differs from the frozen model {spec["name"]}')
        tokens=panel['tokens'] if a.scope=='confirmation' else panel['tokens'][:2*batch]
        chosen=source.predict(model,tokens,batch)
        poses=model.commands[torch.from_numpy(chosen).to(model.device)].float().cpu().numpy()
        if not np.isfinite(poses).all() or poses.shape!=(len(tokens),round(4/model.interval),3):
            raise ValueError('Invalid decision trajectory')
        path=a.out/(spec['name']+'.npz')
        temporary=path.with_suffix('.pending.npz')
        np.savez(temporary,token=np.asarray(tokens),poses=poses,action_id=chosen)
        temporary.replace(path)
        atomic_json(path.with_suffix('.json'),{'name':spec['name'],'path':str(path),'interval':model.interval,
            'rows':len(tokens),'baseline_replay':len(check_ids),'sensor':spec['sensor'],'specs_sha256':sha(a.contract),
            'input_receipt_sha256':source.receipt,'output_sha256':sha(path)})
        del model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scope',choices=('confirmation','smoke'),default='smoke')
    p.add_argument('--devices',type=int,default=16)
    p.add_argument('--rank',type=int)
    a=p.parse_args()
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    contract=read(a.contract)
    if a.rank is not None:
        rank_work(a,contract,a.devices)
        return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=a.devices or len(devices)!=a.devices:
        raise ValueError('Allocated devices do not match')
    processes=[]
    for rank,device in enumerate(devices[:len(contract['policies'])]):
        log=(a.out/f'worker-{rank:02d}.log').open('a')
        args=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)]
        processes.append((subprocess.Popen(args,env={**os.environ,'CUDA_VISIBLE_DEVICES':device},stdout=log,stderr=subprocess.STDOUT),log))
    failures=[]
    for rank,(process,log) in enumerate(processes):
        if process.wait():failures.append(rank)
        log.close()
    if failures:raise RuntimeError(f'Prediction workers failed: {failures}')
    rows=[read(a.out/(s['name']+'.json')) for s in contract['policies']]
    atomic_json(a.out/'policies.json',{'policies':rows})
    atomic_json(a.out/'PASS.json',{'status':'PASS','scope':a.scope,'policies':len(rows),'rows':rows[0]['rows'],
        'dev_replay_rows_per_policy':rows[0]['baseline_replay'],'contract_sha256':sha(a.contract)})


if __name__=='__main__':main()
