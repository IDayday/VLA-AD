"""Training loop for decision objectives, with immutable warm starts and one executable head per run."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from continuous import ContinuousActor
from train_direct import autocast, dump, predict
from train_data import tensor

class RawCorpus:
    def __init__(self,root,split,device,rows=None):
        self.device=device
        path=Path(root)/split
        meta=json.loads((path/"complete.json").read_text())
        read=lambda key:np.load(path/(key+".npy"),mmap_mode="r",allow_pickle=False)
        load=lambda key:read(key) if rows is None else read(key)[rows]
        self.token=load("token");self.size=len(self.token);self.info=meta
        self.z=tensor(load("z"),device).view(torch.bfloat16)
        self.aux=tensor(load("aux"),device);self.mask=tensor(load("mask"),device);self.gt=tensor(load("gt"),device)
        if self.z.shape!=(self.size,64,1536):raise ValueError("Expected the raw VLM feature corpus")

def train(prepare,step,sources):
    parser=argparse.ArgumentParser();parser.add_argument("--recipe",type=Path,required=True);parser.add_argument("--trial",required=True)
    parser.add_argument("--out",type=Path,required=True);parser.add_argument("--device",default="cuda");args=parser.parse_args()
    recipe=json.loads(args.recipe.read_text());matches=[t for t in recipe["trials"] if t["name"]==args.trial]
    if len(matches)!=1:raise ValueError("Ambiguous trial")
    cfg=SimpleNamespace(**{**recipe["common"],**matches[0]})
    dev=torch.device(args.device);torch.set_num_threads(1);torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("highest")
    if dev.type=="cuda":torch.cuda.manual_seed_all(cfg.seed)
    args.out.mkdir(parents=True,exist_ok=False)
    rows,data=prepare(cfg,dev)
    start_weights=torch.load(cfg.init,map_location="cpu",weights_only=True)
    if start_weights["architecture"]!="continuous_actor":raise ValueError("Unexpected initial policy")
    model=ContinuousActor(**start_weights["spec"]).to(dev);model.load_state_dict(start_weights["state_dict"],strict=True)
    training=RawCorpus(cfg.corpus,"TRAIN",dev,rows)
    tune_rows=np.arange(cfg.tune_limit) if getattr(cfg,"tune_limit",None) else None
    eval_set=RawCorpus(cfg.corpus,"TUNE",dev,tune_rows)
    if "tokens" in data and not np.array_equal(data["tokens"],training.token):raise ValueError("Feature alignment mismatch")
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    generator=torch.Generator(device=dev).manual_seed(cfg.seed+101)
    stat_rng=torch.Generator(device=dev).manual_seed(cfg.seed+435)
    source_names=["direct_finetune.py","continuous.py","direct_actor.py",*sources]
    design=dict(config=vars(cfg),architecture=start_weights["architecture"],spec=start_weights["spec"],parameters=sum(p.numel() for p in model.parameters()),
                initial_sha256=hashlib.sha256(Path(cfg.init).read_bytes()).hexdigest(),train_rows=training.size,tune_rows=eval_set.size,
                input_source_sha256={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in source_names},
                recipe_sha256=hashlib.sha256(args.recipe.read_bytes()).hexdigest(),train_token_sha256=hashlib.sha256(training.token.tobytes()).hexdigest(),
                data=data.get("design",{}),torch=str(torch.__version__))
    dump(args.out/"design.json",design);begin=time.monotonic();history=[];totals={};count=0
    for itr in range(1,cfg.steps+1):
        model.train()
        idx=torch.randint(training.size,(cfg.batch,),generator=generator,device=dev)
        if itr==1:design["first_batch_sha256"]=hashlib.sha256(idx.cpu().numpy().tobytes()).hexdigest()
        warm=min(200,max(1,cfg.steps//16));phase=max(0,itr-warm)/max(1,cfg.steps-warm)
        factor=min(1,itr/warm)*(.10+.90*(1+math.cos(math.pi*phase))/2)
        optimizer.param_groups[0]["lr"]=cfg.lr*factor
        with autocast(dev,True):
            image,latent,plan=model.observe(training.z[idx].float(),training.mask[idx],training.aux[idx])
        with torch.autocast(device_type=dev.type,enabled=False):
            loss,stats=step(model,latent,plan,idx,training,data,cfg,stat_rng)
        optimizer.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
        for key,val in {**stats,"loss":loss,"gradient":grad}.items():
            if key not in totals:totals[key]=val.detach().float().clone()
            else:totals[key].add_(val.detach().float())
        count+=1
        if itr==1 or itr%200==0 or itr==cfg.steps:
            record={k:float(v/count) for k,v in totals.items()}
            if not np.isfinite(list(record.values())).all():raise ValueError(f"Non-finite measurements {record}")
            record["step"]=itr;record["elapsed_s"]=time.monotonic()-begin
            print(json.dumps(record),flush=True);history.append(record);totals={};count=0
    pred=predict(model,eval_set,256)
    dump(args.out/"TUNE-plans.json",dict(zip(eval_set.token.tolist(),pred.tolist())))
    checkpoint=args.out/"weights.pt"
    torch.save(dict(architecture="continuous_actor",spec=start_weights["spec"],state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},step=cfg.steps),checkpoint)
    dump(args.out/"history.json",history)
    design.update(status="complete",steps=cfg.steps,scene_exposures=cfg.steps*cfg.batch,elapsed_s=time.monotonic()-begin,
                  weights_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),peak_device_bytes=torch.cuda.max_memory_allocated() if dev.type=="cuda" else 0)
    dump(args.out/"complete.json",design)
