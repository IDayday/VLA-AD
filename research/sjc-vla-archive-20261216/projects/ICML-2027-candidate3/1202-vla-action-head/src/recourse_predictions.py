"""Frozen, causal per-frame predictions for the TRAIN recourse falsification pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from clean_head import CleanConfig, CleanHead
from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=[ROOT/'runs/clean-trials-v1'/f'executed-dense-4k-s{seed}'/'best.pt' for seed in (1202,1203)]


def model_outputs(device, prefixes, aux, ids):
    outputs=[]
    for weights in WEIGHTS:
        state=torch.load(weights,weights_only=False,map_location='cpu')
        if state['train_count']!=4000:raise ValueError('Pilot requires the 4k-trained downstream policy')
        model=CleanHead(CleanConfig(**state['config']),ROOT/'cache/clean-execution/geometry.npz',device)
        model.load_state_dict(state['model']);model.eval();chunks=[]
        with torch.inference_mode():
            for begin in range(0,len(ids),24):
                sl=slice(begin,begin+24)
                coords=torch.as_tensor(ids[sl],dtype=torch.long,device=device)
                # Compare CPU and GPU in FP32 for the pilot at a fixed mathematical precision.
                score,prior,_,fine,anchors,_=model.decode(torch.as_tensor(prefixes[sl],device=device),
                                       torch.as_tensor(aux[sl],device=device),coords,64)
                if not torch.equal(anchors,torch.arange(64,device=device).expand(len(anchors),-1)):
                    raise ValueError('The dense scorer must cover each candidate exactly once')
                heads=fine.float().sigmoid()[:,:,:8]
                log_prior=prior.float().log_softmax(-1).gather(1,coords)
                chunks.append(torch.cat([heads,score,log_prior[:,:,None]],dim=-1).cpu().numpy())
        outputs.append(np.concatenate(chunks))
    return np.mean(outputs,axis=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--limit',type=int)
    args=p.parse_args();torch.set_num_threads(min(8,len(__import__('os').sched_getaffinity(0))))
    z=np.load(args.data);tokens=sorted(set(z['token_prev'][:args.limit])|set(z['token_next'][:args.limit]))
    corpus=ROOT/'cache/corpus-v1/TRAIN';index={t:i for i,t in enumerate(np.load(corpus/'tokens.npy'))};rows=[index[t] for t in tokens]
    source=ROOT/'cache/clean_bank/v2.2-TRAIN-20k';ci={t:i for i,t in enumerate(np.load(source/'token.npy'))};sr=[ci[t] for t in tokens]
    excluded=set(np.load(ROOT/'cache/clean_bank/v2.2-TRAIN-4k/token.npy'))
    if excluded.intersection(tokens):raise ValueError('A downstream policy saw a pilot token during 4k training')
    ids=np.load(source/'candidate_ids.npy')[sr];prefix=np.load(corpus/'prefix.npy',mmap_mode='r')[rows];aux=np.load(corpus/'aux.npy',mmap_mode='r')[rows]
    scores=model_outputs(torch.device(args.device),prefix,aux,ids)
    if not np.isfinite(scores).all():raise ValueError('Non-finite model predictions')
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez(args.out/'predictions.npz',token=np.array(tokens),ids=ids,pred=scores,aux=aux,
             # Hash-seeded projection for a small causal diagnostic model. This uses the current image and text only.
             scene=np.concatenate([prefix[:,64],prefix[:,66]],axis=1).astype(np.float32) @ np.random.default_rng(120203).normal(0,1/np.sqrt(3072),size=(3072,48)).astype(np.float32))
    atomic_json(args.out/'PASS.json',{'status':'PASS','tokens':len(tokens),'device':str(args.device),'weights':{str(w):hashlib.sha256(w.read_bytes()).hexdigest() for w in WEIGHTS}})
if __name__=='__main__':main()
