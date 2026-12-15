from pathlib import Path
import sys,os,time,collections,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code'))
import ga_driver,store
import torch, numpy as np
actor=ga_driver.Driver('ga2-ec',20261122)
vlm=actor.actor.model.edge.vlm.model
original=vlm.get_image_features
out=[]
def probe(pix,grid):
    torch.cuda.synchronize()
    t=time.monotonic()
    res=original(pix,grid)
    torch.cuda.synchronize()
    first=time.monotonic()-t
    print('features',pix.shape,grid.tolist(),first, type(res),type(res.pooler_output),len(res.pooler_output),res.pooler_output[0].shape,flush=True)
    if len(out)<3:
        lens=grid.prod(-1).tolist()
        chunks=pix.split(lens)
        inds=[2,7,10,13,16,21]
        t=time.monotonic()
        subset=original(torch.cat([chunks[i] for i in inds]),grid[inds]).pooler_output
        torch.cuda.synchronize()
        print('new only',time.monotonic()-t,[(int((res.pooler_output[i]!=x).sum()),float((res.pooler_output[i]-x).abs().max())) for i,x in zip(inds,subset)],flush=True)
        if out:
            print('shift',[(i,int((res.pooler_output[i-1]!=out[-1][i]).sum())) for i in inds],flush=True)
        out.append([x.clone() for x in res.pooler_output])
    return res
vlm.get_image_features=probe
for j,z in enumerate(store.load(Path('runs/final-dsw/02-lanes4/76768687ffad553b/samples.zip'))):
    t=time.monotonic();x=actor.plan('probe',z['history'])
    print(j,'elapsed',time.monotonic()-t,'max err',np.abs(x-z['prediction']).max(),flush=True)
