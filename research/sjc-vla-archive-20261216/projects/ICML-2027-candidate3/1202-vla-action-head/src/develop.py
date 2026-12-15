"""Select a shared epoch on the development logs, and export paired actions for native scoring."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from action_head import ActionHead,HeadConfig
from campaign import configs
from pack_labels import atomic_json
from residual_transport import ResidualTransport
from train_head import Population, ROOT, native_input, seeded

DEV=ROOT/'evidence/native/tune-panels/dev.json'


def choose_epochs(run_dir,out):
    families=defaultdict(list)
    for name,config,seed in configs():families[name.rsplit('-s',1)[0]].append(name)
    chosen={}; evidence={}
    for family,names in families.items():
        hist={n:json.loads((run_dir/n/'history.json').read_text())['epochs'] for n in names}
        common=set.intersection(*[{h['epoch'] for h in hist[n] if (run_dir/n/f"epoch-{h['epoch']:03d}.pt").is_file()} for n in names])
        scores={e:np.mean([(hist[n][e-1]['historical_proxy_v1']+hist[n][e-1]['historical_proxy_v2'])/2. for n in names]) for e in common}
        best=max(sorted(common),key=scores.__getitem__)
        chosen.update({n:best for n in names});evidence[family]={'common_epochs':scores,'selected':best,'names':names}
    atomic_json(out/'epochs.json',{'chosen':chosen,'development':str(DEV),'evidence':evidence,
                                  'rule':'maximize paired mean of both historical surrogate utilities across all seeds of the family; earliest tie'})


def load_head(path,device):
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    model=ActionHead(HeadConfig(**checkpoint['config']),ROOT/'cache/cells256.npz',ROOT/'cache/tracking-native-v22',device)
    model.load_state_dict(checkpoint['model']);model.eval()
    return model


def calibrate(transport,training,seed,steps,batch):
    if not steps:return
    seeded(seed)
    # Draw fresh TRAIN scenes for fitting the spatial scale and attenuation. Backbone weights stay fixed.
    parameters=[transport.log_bandwidth,transport.log_range,*transport.gate.parameters()]
    opt=torch.optim.AdamW(parameters,lr=1e-3,weight_decay=.01)
    for step in range(steps):
        ix=torch.randint(len(training),(batch,),device=training.device)
        k=(8,16,32,64)[step%4]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=transport.calibration_loss(training.prefix[ix],training.aux[ix],training.metrics[ix],k)
        loss.backward();opt.step()
        if step%100==0:print(json.dumps({'step':step,'calibration_mse':float(loss.detach())}),flush=True)


def worker(a):
    out=a.out.resolve();name,_,seed=configs()[a.rank]
    chosen=json.loads((out/'epochs.json').read_text())['chosen'][name]
    weights=a.run_dir/name/f'epoch-{chosen:03d}.pt'
    device=torch.device('cuda:0');model=load_head(weights,device)
    panel=json.loads(DEV.read_text())['tokens'];pop=Population(ROOT/'cache/corpus-v1/TUNE',device)
    row_index={t:i for i,t in enumerate(pop.tokens)};ix=torch.tensor([row_index[t] for t in panel],device=device)
    prefix=pop.prefix[ix];aux=pop.aux[ix];del pop
    local=out/name;local.mkdir(exist_ok=True)
    policies=[]
    def export(label,ids,k,prior,transport,anchors):
        path=local/f'{label}.npz';sql=native_input(model,ids)
        np.savez(path,token=np.array(panel),poses=sql,action_id=ids.cpu().numpy())
        policies.append({'name':f'{name}--{label}','path':str(path),'interval':.1,'checkpoint':str(weights),'epoch':chosen,
                         'K':k,'prior':prior,'transport':transport,'selected_outside':float((ids[:,None]!=anchors).all(1).float().mean())})
    def evaluate(readout,k,prior,kind,label):
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            ids=[];probes=[]
            for i in range(0,len(aux),32):
                result=readout.decide(prefix[i:i+32],aux[i:i+32],k=k,prior_weight=prior)
                ids.append(result[0]);probes.append(result[1])
        export(label,torch.cat(ids),k,prior,kind,torch.cat(probes))
    # Broad architecture comparisons hold all inference weights fixed.
    ks=(8,16,32,64) if name in ('executed-executed-s1202','nominal-topk-s1202','nominal-nominal-s1202') else (64,)
    for k in ks:evaluate(model,k,.025,'none',f'base-k{k}')
    # Dev only. Keep seed pairs intact for primary competing heads.
    if name.startswith(('executed-executed-s','nominal-topk-s')):
        for w in (.01,.05):evaluate(model,64,w,'none',f'base-k64-prior{int(w*1000)}')
    if name.startswith('executed-executed-s') or name=='nominal-topk-s1202':
        training=Population(ROOT/'cache/corpus-v1/TRAIN',device,True)
        spaces=['nominal','fixed','executed'] if seed==1202 and name.startswith('executed') else ['executed']
        for space in spaces:
            readout=ResidualTransport(model,ROOT/'cache/tracking-native-v22',device,space)
            calibrate(readout,training,seed,400,48)
            transport_state={'gate':readout.gate.state_dict(),'log_range':readout.log_range.cpu().detach(),
                             'log_bandwidth':readout.log_bandwidth.cpu().detach(),'space':space,'neighbors':readout.neighbors,'base':str(weights)}
            torch.save(transport_state,local/f'transport-{space}.pt')
            for k in ((8,16,32,64) if seed==1202 else (16,64)):
                evaluate(readout,k,.025,space,f'fill-{space}-k{k}')
            del readout
    atomic_json(local/'policies.json',{'policies':policies,'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--run-dir',type=Path,default=ROOT/'runs/head-factorial-v1');p.add_argument('--rank',type=int)
    a=p.parse_args();a.out=a.out.resolve();a.run_dir=a.run_dir.resolve()
    if a.rank is not None:worker(a);return
    a.out.mkdir(parents=True,exist_ok=True);choose_epochs(a.run_dir,a.out)
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(set(devices))==16
    jobs=[]
    for i,(name,_,_) in enumerate(configs()):
        d=a.out/name;d.mkdir(exist_ok=True);env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[i]
        log=(d/'develop.log').open('a');cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--out',str(a.out),'--run-dir',str(a.run_dir),'--rank',str(i)]
        jobs.append((name,subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log))
    errors={}
    for name,proc,log in jobs:
        status=proc.wait();log.close()
        if status:errors[name]=status
    if errors:raise RuntimeError(f'Development workers failed: {errors}')
    items=[]
    for name,_,_ in configs():items.extend(json.loads((a.out/name/'policies.json').read_text())['policies'])
    atomic_json(a.out/'policies.json',{'policies':items});atomic_json(a.out/'PASS.json',{'status':'PASS','policies':len(items),'count':1577})

if __name__=='__main__':main()
