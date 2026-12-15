"""Run frozen single-plan policies on observation-only feature arrays and merge audited shards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from continuous import ContinuousActor
from direct_actor import DirectActor


def load_policy(path,device):
    state=torch.load(path,map_location='cpu',weights_only=True);key=state['architecture'];spec=state['spec']
    if key=='continuous_actor':model=ContinuousActor(**spec)
    elif key=='direct_actor':model=DirectActor(**spec)
    elif key=='clean_direct_actor':
        from clean_actor import CleanDirectActor
        model=CleanDirectActor(**spec)
    else:raise ValueError(f'Unknown checkpoint architecture {key}')
    model.load_state_dict(state['state_dict'],strict=True);return model.to(device).eval(),spec.get('input_width',384)


@torch.inference_mode()
def worker(args):
    models=json.loads(args.models.read_text());root=args.corpus/args.split
    device=torch.device(args.device);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    idx=np.array_split(np.arange(len(np.load(root/'token.npy',mmap_mode='r'))),args.devices)[args.rank]
    obs={}
    for name in ('z','mask','aux'):
        a=np.load(root/(name+'.npy'),mmap_mode='r',allow_pickle=False);obs[name]=torch.from_numpy(np.array(a[idx],copy=True)).to(device)
    z=obs['z'].view(torch.bfloat16);all_plans=[]
    for m in models:
        net,width=load_policy(m['checkpoint'],device)
        if width!=z.shape[-1]:raise ValueError('Input width and policy architecture disagree')
        outputs=[]
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            for start in range(0,len(idx),args.batch):
                rows=slice(start,start+args.batch);outputs.append(net(z[rows].float(),obs['mask'][rows],obs['aux'][rows]).float().cpu().numpy())
        all_plans.append(np.concatenate(outputs))
    arr=np.stack(all_plans)
    if not np.isfinite(arr).all() or arr.shape!=(len(models),len(idx),8,3):raise ValueError('Invalid single-plan output')
    dest=args.out/'lanes'/f'{args.rank:03d}.npz';tmp=dest.with_suffix('.part')
    with tmp.open('wb') as f:np.savez(f,indices=idx,plans=arr)
    tmp.replace(dest)


def launch(args):
    args.out.mkdir(parents=True,exist_ok=False);(args.out/'lanes').mkdir();(args.out/'logs').mkdir();listed=json.loads(args.models.read_text());roster=os.getenv('CUDA_VISIBLE_DEVICES','').split(',')
    if roster==['']:roster=list(map(str,range(args.devices)))
    if len(roster)!=args.devices:raise ValueError('Worker visibility mismatch')
    def run(rank):
        cmd=[sys.executable,'-B','-u',__file__,'--mode','worker','--corpus',str(args.corpus),'--split',args.split,'--models',str(args.models),'--out',str(args.out),'--devices',str(args.devices),'--rank',str(rank),'--batch',str(args.batch)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=roster[rank],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (args.out/'logs'/f'{rank:03d}.log').open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(args.devices) as ex:list(ex.map(run,range(args.devices)))
    tokens=np.load(args.corpus/args.split/'token.npy',allow_pickle=False);n=len(tokens);found=np.zeros(n,bool);merged=np.empty((len(listed),n,8,3),np.float32)
    for rank in range(args.devices):
        with np.load(args.out/'lanes'/f'{rank:03d}.npz',allow_pickle=False) as sh:
            idx=sh['indices'];
            if found[idx].any():raise ValueError('Duplicate scene in rank outputs')
            found[idx]=True;merged[:,idx]=sh['plans']
    if not found.all():raise ValueError('Missing policy outputs')
    for i,m in enumerate(listed):
        target=args.out/m['name'];target.mkdir();path=target/(args.split+'-plans.json');path.write_text(json.dumps(dict(zip(map(str,tokens),merged[i].tolist())),separators=(',',':'))+'\n');record=dict(status='complete',name=m['name'],split=args.split,count=n,checkpoint=m['checkpoint'],state_sha256=hashlib.sha256(Path(m['checkpoint']).read_bytes()).hexdigest(),predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest());(target/'complete.json').write_text(json.dumps(record,indent=2)+'\n')
    (args.out/'complete.json').write_text(json.dumps(dict(split=args.split,policies=len(listed),count=n,devices=args.devices,observations=['z','mask','aux','token']),indent=2)+'\n');print(args.split,len(listed),n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['worker','launch'],default='launch');p.add_argument('--corpus',type=Path,required=True);p.add_argument('--split',choices=['TRAIN','TUNE','TEST','NAVHARD'],required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--devices',type=int,default=16);p.add_argument('--rank',type=int,default=0);p.add_argument('--batch',type=int,default=256);p.add_argument('--device',default='cuda');a=p.parse_args();(worker if a.mode=='worker' else launch)(a)
