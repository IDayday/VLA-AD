"""Equal-capacity source-only controls for identifying useful reactive supervision."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from opportunity import PRIMARY, bootstrap, safety_events, verified
from source_panel import ARMS, ROOT, ROLES, bind, once, read, sha

WORLDS = ("logged", "idm")
SEEDS = (271171,271172,271173)
GRID = tuple((margin, risk) for margin in (0., .01, .02) for risk in (0., .025, .05))
ANCHOR = ARMS.index(PRIMARY)
SHAPE = (len(ARMS),8,3)


def geometry(poses):
    x,y,yaw=poses.unbind(-1)
    raw=torch.stack((x/20,y/5,yaw.sin(),yaw.cos()),-1).flatten(2)
    delta=poses-poses[:,ANCHOR:ANCHOR+1]
    dx,dy,angle=delta.unbind(-1)
    relative=torch.stack((dx/5,dy/2,angle.sin(),angle.cos()),-1).flatten(2)
    arms=torch.eye(len(ARMS),device=poses.device).expand(len(poses),-1,-1)
    return torch.cat((raw,relative,arms),-1)


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(441))
        self.register_buffer("scale",torch.ones(441))
        width=96
        self.scene=nn.Sequential(nn.Linear(441,width),nn.LayerNorm(width),nn.GELU())
        self.command=nn.Sequential(nn.Linear(64+len(ARMS),width),nn.LayerNorm(width),nn.GELU())
        self.score=nn.Sequential(nn.Linear(width*3,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,3))

    def forward(self, context, poses):
        env=self.scene(((context-self.center)/self.scale).clamp(-8,8))[:,None].expand(-1,len(ARMS),-1)
        actions=self.command(geometry(poses))
        return self.score(torch.cat((env,actions,env*actions),-1))


def atomic_model(path, model):
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temporary=Path(f.name)
        try:
            torch.save(model.state_dict(),f)
            f.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def make_tensors(z, world):
    field = "idm" if world=="idm" else "log_v2"
    safety_field = "idm_metrics" if world=="idm" else "log_metrics"
    state=torch.from_numpy(z["context"])
    paths=torch.from_numpy(z["poses"].astype(np.float32))
    value=torch.tensor(z[field]/100,dtype=torch.float32)
    logged=torch.tensor(z["log_v2"]/100,dtype=torch.float32)
    events=safety_events(z[safety_field],z["metric_names"]).any(-1)
    risk=torch.tensor(events,dtype=torch.float32)
    if (paths.shape[1:]!=SHAPE or not torch.isfinite(paths).all() or not torch.isfinite(state).all() or
            not torch.isfinite(value).all() or not torch.isfinite(logged).all()):
        raise ValueError("Invalid frozen source inputs")
    return state,paths,value,logged,risk


def train():
    decision=read(ROOT/"pilot-opportunity.json")
    if not decision["opportunity_gate_passed"]:
        raise ValueError("Source B opportunity gate did not pass the preregistered test")
    source=verified("A",0,ROLES["A"][1])
    home=ROOT/"models"
    home.mkdir(exist_ok=True)
    cases={}
    for world in WORLDS:
        features, paths, target, log, risk=make_tensors(source,world)
        for seed in SEEDS:
            path=home/f"{world}-{seed}.pt"
            torch.manual_seed(seed)
            model=Selector()
            model.center.copy_(features.mean(0))
            model.scale.copy_(features.std(0,unbiased=False).clamp_min(.02))
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
            before=target-target[:,ANCHOR:ANCHOR+1]
            steps=0
            for epoch in range(24):
                order=torch.from_numpy(np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(features)))
                for ix in order.split(128):
                    out=model(features[ix],paths[ix])
                    gain=out[...,0]-out[:,ANCHOR:ANCHOR+1,0]
                    score=F.smooth_l1_loss(out[...,0],target[ix],beta=.08)
                    relative=F.smooth_l1_loss(gain,before[ix],beta=.05)
                    same_log=F.smooth_l1_loss(out[...,1],log[ix],beta=.08)
                    failure=F.binary_cross_entropy_with_logits(out[...,2],risk[ix],pos_weight=torch.tensor(3.))
                    loss=score+2*relative+same_log+.15*failure
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                    opt.step()
                    steps+=1
            atomic_model(path,model.eval())
            cases[f"{world}-{seed}"]={"weights":bind(path),"models_code":bind(Path(__file__)),"steps":steps,
                                     "rows":len(features),"epochs":24,"parameters":sum(t.numel() for t in model.parameters())}
    once(home/"complete.json",{"status":"EQUAL_CAPACITY_MATCHED_LOGGED_IDM_FIT",
                              "source_freeze":bind(ROOT/"freeze.json"),"arms":cases,
                              "source_receipts":{key:bind(ROOT/"reactive/A"/f"{i:04}.json")
                                                 for i,key in enumerate(source["tokens"])}})


def load_models(world):
    proof=read(ROOT/"models/complete.json")
    if (proof["status"]!="EQUAL_CAPACITY_MATCHED_LOGGED_IDM_FIT" or
            proof["source_freeze"]!=bind(ROOT/"freeze.json")):
        raise ValueError("Missing source-only same-capacity controls")
    models=[]
    for seed in SEEDS:
        item=proof["arms"][f"{world}-{seed}"]
        if item["models_code"]!=bind(Path(__file__)) or bind(Path(item["weights"]["path"]))!=item["weights"]:
            raise ValueError("Changed fitted policy")
        m=Selector().eval().requires_grad_(False)
        m.load_state_dict(torch.load(item["weights"]["path"],weights_only=True,map_location="cpu"))
        models.append(m)
    return models


@torch.inference_mode()
def prediction(context, paths, world):
    models=load_models(world)
    contexts=torch.from_numpy(np.array(context,dtype=np.float32,copy=True))
    commands=torch.from_numpy(np.array(paths,dtype=np.float32,copy=True))
    pieces=[]
    for c,p in zip(contexts.split(128),commands.split(128),strict=True):
        output=torch.stack([model(c,p) for model in models],dim=0)
        means=output.mean(0)
        differences=output[...,0]-output[:,:,ANCHOR:ANCHOR+1,0]
        gain=differences.mean(0)-.5*differences.std(0,unbiased=False)
        risk=output[...,2].sigmoid().mean(0)
        pieces.append(torch.stack((gain,means[...,1]-means[:,ANCHOR:ANCHOR+1,1],
                                   risk-risk[:,ANCHOR:ANCHOR+1]),dim=-1).numpy())
    return np.concatenate(pieces)


def decide(estimate, margin, max_risk):
    gain, log, risk=estimate.transpose(2,0,1)
    possible=(gain>margin)&(log>=-.02)&(risk<=max_risk)
    facts=np.where(possible,gain,-np.inf)
    facts[:,ANCHOR]=0.
    return facts.argmax(1)


def compare(z, choices):
    s=bootstrap(z["sessions"])
    i=np.arange(len(z["tokens"]))
    y=safety_events(z["idm_metrics"],z["metric_names"]).any(-1)
    a=y[:,ANCHOR]
    r={}
    for name,idx in choices.items():
        v1=z["log_v1"][i,idx]-z["log_v1"][:,ANCHOR]
        v2=z["log_v2"][i,idx]-z["log_v2"][:,ANCHOR]
        idm=z["idm"][i,idx]-z["idm"][:,ANCHOR]
        got=y[i,idx]
        r[name]={"switches":int((idx!=ANCHOR).sum()),"v1_delta":s(v1),"v2_delta":s(v2),"idm_delta":s(idm),
                 "v1_mean":float(z["log_v1"][i,idx].mean()),"v2_mean":float(z["log_v2"][i,idx].mean()),
                 "idm_mean":float(z["idm"][i,idx].mean()),"new_severe":int((got&~a).sum()),
                 "resolved_severe":int((~got&a).sum()),"severe_delta":float(got.mean()-a.mean())}
    return r


def design():
    z=verified("B",0,ROLES["B"][1])
    tables={}
    choices={}
    for world in WORLDS:
        guess=prediction(z["context"],z["poses"],world)
        latents={f"m{int(m*1000):02}-r{int(r*1000):02}":decide(guess,m,r) for m,r in GRID}
        table=compare(z,latents)
        options=[]
        for m,r in GRID:
            key=f"m{int(m*1000):02}-r{int(r*1000):02}"
            stats=table[key]
            if (stats["idm_delta"]["mean"]>0 and stats["v1_delta"]["mean"]>=-.5 and
                    stats["v2_delta"]["mean"]>=-.5 and stats["severe_delta"]<=.01):
                options.append((m,r,stats["idm_delta"]["ci95"][0],stats["idm_delta"]["mean"]))
        best=max(options,key=lambda x:(x[2],x[3],x[0],-x[1])) if options else None
        choices[world]={"eligible":best is not None,"margin":best[0] if best else None,
                        "risk":best[1] if best else None}
        tables[world]=table
    proof={"status":"SOURCE_B_FROZEN_FOR_C_AND_OFFICIAL","source_freeze":bind(ROOT/"freeze.json"),
           "fitted":bind(ROOT/"models/complete.json"),"rows":len(z["tokens"]),"policy":choices,"B":tables}
    once(ROOT/"design.json",proof)


def frozen_choices(context, paths, proof):
    output={arm:np.full(len(paths),i,dtype=int) for i,arm in enumerate(ARMS)}
    config=proof["policy"]
    all_estimates={w:prediction(context,paths,w) for w in WORLDS}
    for world in WORLDS:
        regime=config[world]
        key="learned-"+world
        output[key]=(decide(all_estimates[world],regime["margin"],regime["risk"])
                     if regime["eligible"] else np.full(len(paths),ANCHOR,dtype=int))
    matched=config["idm"]
    output["learned-logged-at-idm-gate"]=(decide(all_estimates["logged"],matched["margin"],matched["risk"])
                                          if matched["eligible"] else np.full(len(paths),ANCHOR,dtype=int))
    return output


def confirm():
    proof=read(ROOT/"design.json")
    z=verified("C",0,ROLES["C"][1])
    indices=frozen_choices(z["context"],z["poses"],proof)
    proof={"status":"C_REACTIVE_CHOICE_CONFIRMATION","design":bind(ROOT/"design.json"),
           "rows":len(z["tokens"]),"recordings":len(np.unique(z["sessions"])),"C":compare(z,indices)}
    once(ROOT/"confirm.json",proof)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","design","confirm"))
    o=p.parse_args()
    torch.set_num_threads(1)
    {"train":train,"design":design,"confirm":confirm}[o.action]()
