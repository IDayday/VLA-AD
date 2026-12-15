"""Bind the complete menu, rank fixed physical actions and nominate once on development B."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch

from dense import TASK,ROOT,TYPES,SEEDS,Field,original,CONTRACT
from advantage import read,store,sha
from selection import SUPPORT,ood
from compact_eval import load_network
from menu import mean_pose
from capture import inputs,arrays
from features import bound_train,past_state
from full_eval import external_observation
from train import atomic_file

MIX=(.25,.50,.75)
MARGINS=(0.,.01)

def get_observation(split):
    if split in ("fit","design"):return inputs(split)
    if not (ROOT/"frozen-policy.json").is_file():raise ValueError("Development choice required for this cohort")
    if split=="confirm":
        m,rows,_,b=bound_train("sft-g2","confirm",ROOT/"frozen-policy.json");return m,past_state(rows),b,np.arange(len(rows))
    m,aux,b=external_observation("sft-g2",split);return m,aux,b,np.arange(len(aux))


class Base(torch.nn.Module):
    def __init__(self):
        super().__init__();self.generator=original();self.anchors=torch.nn.ModuleList()
        from edge_student.model import TrajectoryHead
        for seed in (270991,270992,270993):
            p=TASK/f"runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-{seed}/weights.pt"
            if sha(p)!=read(p.with_name("complete.json"))["weights_sha256"]:raise ValueError("Changed source anchor")
            m=TrajectoryHead(192);m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"));self.anchors.append(m)
        self.support=torch.load(SUPPORT,weights_only=True,map_location="cpu");self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self,z,q,aux):
        saved=[];hook=self.generator.value.register_forward_pre_hook(lambda m,a:saved.append(a[0]))
        try:p,l=self.generator(z,q,aux)
        finally:hook.remove()
        a=mean_pose(torch.stack([m(z,q,aux) for m in self.anchors],1),1)
        ctx=torch.cat([self.generator.last(q.float()),aux.float()],-1)
        low=ood(ctx,self.support)
        return torch.cat((p,a[:,None]),1),saved[0],l.sigmoid(),low


def capture(split,small=False):
    torch.set_num_threads(5);m,aux,b,ids=get_observation(split);ids=ids[:6] if small else ids
    dst=ROOT/("engineering" if small else "cohorts")/split;dst.mkdir(exist_ok=True,parents=True)
    bmodel=Base();parts=[[],[],[],[]]
    for lo in range(0,len(ids),32):
        ix=ids[lo:lo+32];v=m.gather(ix);res=bmodel(v["z"],v["query"],torch.from_numpy(aux[ix]))
        for dest,t in zip(parts,res,strict=True):dest.append(t.numpy())
    p,x,l,flag=(np.concatenate(g) for g in parts);tok=m.tokens[ids]
    if p.shape!=(len(tok),65,8,3) or x.shape!=(len(tok),64,224):raise ValueError("Changed physical menu or student latent")
    path=dst/"commands.npz";arrays(path,tokens=tok,poses=p,candidate_ids=np.broadcast_to(np.arange(65),(len(tok),65)))
    files={}
    for key,val in (("latent",x),("prior",l),("outside",flag)):
        f=dst/(key+".npy");atomic_file(f,lambda h:np.save(h,val,allow_pickle=False));files[key]=sha(f)
    store(dst/"complete.json",dict(rows=len(tok),feature_binding=b,commands=sha(path),files=files,source_guard=sha(SUPPORT),reference=sha(TASK/"runtime/edge-scale-support/trained/six-components/weights.pt")))


def panel(split,v,small):
    home=ROOT/("engineering" if small else "cohorts")/split;r=read(home/"complete.json");cmd=home/"commands.npz";dst=home/("native-"+v)
    if sha(cmd)!=r["commands"]:raise ValueError("Changed signed physical menu")
    if not (dst/"complete.json").is_file():
        with TemporaryDirectory(dir=home) as tmp:
            stage=Path(tmp)/"native";argv=[sys.executable,"-Bu",str(TASK/"src/score_candidates.py"),"--split","TRAIN","--protocol",v,
                    "--input",str(cmd),"--output",str(stage),"--workers","1" if small else "31","--batch-size","65","--verify-per-scene","65" if small else "1"]
            subprocess.run(argv,cwd=TASK,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),check=True)
            stage.rename(dst)
    native=read(dst/"complete.json")
    with np.load(cmd) as z:good=np.array_equal(z["tokens"],np.load(dst/"tokens.npy")) and np.array_equal(z["candidate_ids"],np.load(dst/"candidate_ids.npy"))
    if not good or sha(dst/"metrics.npy")!=native["files_sha256"]["metrics.npy"] or native["verified"]<r["rows"] or native["input_sha256"]!=r["commands"]:raise ValueError("Native full action binding failed")
    store(home/(v+"-verified.json"),dict(rows=r["rows"],native=sha(dst/"complete.json"),metric="score" if v=="v1" else "score_no_ec"))


class Rank(torch.nn.Module):
    def __init__(self):
        super().__init__();self.models=torch.nn.ModuleDict()
        info=read(ROOT/"trained/complete.json")
        for k in TYPES:
            nets=torch.nn.ModuleList()
            for seed in SEEDS:
                name=f"{k}-{seed}";p=ROOT/"trained"/(name+".pt")
                if sha(p)!=info["weights"][name]:raise ValueError("Changed fitted dense critic")
                m=Field(k);m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"));nets.append(m)
            self.models[k]=nets
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self,x,p,low,only=None):
        n=len(x);row=torch.arange(n,device=x.device);inc=p.mean(-1).argmax(1);ref=p-p[row,inc][:,None];indices={"six-components":inc,"drivor-mean":torch.full_like(inc,64)}
        for kind,models in self.models.items():
            if only is not None and not any(k.startswith(kind+"-r") for k in only):continue
            gains=[];ties=[]
            for m in models:
                logits,res=m(x,p,inc);est=(logits.softmax(-1)*m.atoms).sum(-1)
                gains.append(est-est[row,inc][:,None]);ties.append((res-res[row,inc][:,None])/5)
            raw=torch.stack(gains);avg=raw.mean(0);proxy=avg-raw.std(0,unbiased=False)
            if kind in ("tie","permuted"):
                weight=torch.exp(-avg.abs().amax(-1,keepdim=True)/.05)
                proxy=proxy+.20*weight*torch.stack(ties).mean(0)
            for frac in MIX:
                mixed=(frac*proxy+(1-frac)*ref).mean(-1);val,ix=mixed.max(1)
                for threshold in MARGINS:
                    name=f"{kind}-r{round(frac*100)}-m{round(threshold*100):02}";indices[name]=torch.where(val>threshold,ix,inc)
        more={name+"-guard":torch.where(low,64,idx) for name,idx in indices.items() if name!="drivor-mean"};indices.update(more)
        return indices if only is None else {k:indices[k] for k in only}


def decisions(split):
    home=ROOT/"cohorts"/split;rec=read(home/"complete.json")
    if any(sha(home/(k+".npy"))!=v for k,v in rec["files"].items()):raise ValueError("Changed scorer input")
    x=np.load(home/"latent.npy",mmap_mode="r");prior=np.load(home/"prior.npy",mmap_mode="r");low=np.load(home/"outside.npy")
    out={};model=Rank();torch.set_num_threads(5)
    for st in range(0,len(x),72):
        scores=model(torch.from_numpy(np.array(x[st:st+72])),torch.from_numpy(np.array(prior[st:st+72])),torch.from_numpy(low[st:st+72]))
        for name,idx in scores.items():out.setdefault(name,[]).append(idx.numpy())
    return {k:np.concatenate(v) for k,v in out.items()}


def choose_or_measure(split):
    home=ROOT/"cohorts"/split;ix=decisions(split);values={}
    for v in ("v1","v2"):
        native=home/("native-"+v);s=read(home/(v+"-verified.json"));r=read(native/"complete.json")
        if s["native"]!=sha(native/"complete.json"):raise ValueError("Changed candidate native scores")
        values[v]=np.load(native/"metrics.npy",mmap_mode="r")[:,:,r["metric_names"].index(s["metric"])]
    idx=np.arange(len(values["v1"]));score={k:{v:float(100*x[idx,i].mean()) for v,x in values.items()} for k,i in ix.items()}
    if split=="design":
        def best(names):return max(names,key=lambda k:min(score[k]["v1"]-94,score[k]["v2"]-92))
        winners={k:best([n for n in ix if n.startswith(k+"-r") and not n.endswith("-guard")]) for k in TYPES}
        champ=best(["six-components",*winners.values()]);names=["six-components","six-components-guard","drivor-mean",*winners.values(),winners["tie"].replace("tie-","permuted-"),winners["permuted"].replace("permuted-","tie-"),champ+"-guard"]
        formal=list(dict.fromkeys(names))
        data=dict(status="FULL_DESIGN_FROZEN_FOR_CONFIRMATION",rows=len(idx),single_nomination=champ,transfer_nomination=champ+"-guard",nominees={"fixed":"six-components",**winners},
           formal_arms=formal,source=sha(ROOT/"trained/complete.json"),registered=sha(CONTRACT),design=score,source_guard=sha(SUPPORT))
        f=ROOT/"frozen-policy.json"
        if f.exists() and read(f)!=data:raise ValueError("Cannot change frozen parameters")
        store(f,data)
        for arm in formal:
            folder=ROOT/"policies"/arm;man=folder/"policy.json";store(man,dict(name=arm,frozen=sha(f)))
            plug=Path(__file__).with_name("dense_deploy.py")
            store(folder/"hug-entry.json",dict(kind="custom",method=arm,weights=str(man),weights_sha256=sha(man),plugin=str(plug),plugin_sha256=sha(plug)))
        print("B",champ,winners,score[champ],flush=True)
    else:
        f=read(ROOT/"frozen-policy.json")
        from advantage import recordings
        with np.load(home/"commands.npz") as a:t=a["tokens"].astype(str)
        rg,keys,counts=np.unique(recordings(t),return_inverse=True,return_counts=True)
        ds=np.random.default_rng(271120).multinomial(len(rg),np.full(len(rg),1/len(rg)),size=10000)
        pairs={}
        for a in f["formal_arms"]:
            for b in ("six-components",f["nominees"]["absolute"],f["nominees"]["paired"],f["nominees"]["permuted"]):
                if a==b:continue
                result={}
                for v,targ in values.items():
                    y=100*(targ[idx,ix[a]]-targ[idx,ix[b]]);grp=np.bincount(keys,weights=y)
                    result[v]=dict(diff=float(y.mean()),ci95=np.quantile((ds@grp)/(ds@counts),[.025,.975]).tolist(),changed=int((ix[a]!=ix[b]).sum()))
                pairs[a+" minus "+b]=result
        store(ROOT/"confirmation.json",dict(rows=len(idx),recordings=len(rg),scores={n:score[n] for n in f["formal_arms"]},comparisons=pairs,frozen=sha(ROOT/"frozen-policy.json")))


def export(split):
    home=ROOT/"cohorts"/split;f=read(ROOT/"frozen-policy.json");ix=decisions(split)
    out=ROOT/"official"/split;out.mkdir(exist_ok=True,parents=True);files={};aliases={};unique={}
    with np.load(home/"commands.npz") as z:t=z["tokens"].astype(str);p=z["poses"]
    r=np.arange(len(t))
    for arm in f["formal_arms"]:
        i=ix[arm];key=i.tobytes()
        if key not in unique:
            unique[key]=arm;actual=p[r,i];path=out/(arm+".json")
            buf=json.dumps(dict(zip(t.tolist(),actual.tolist(),strict=True)),separators=(",",":"),allow_nan=False).encode()
            atomic_file(path,lambda h:h.write(buf));files[arm]=sha(path)
        aliases[arm]=unique[key]
    store(out/"exports.json",dict(rows=len(t),files=files,aliases=aliases,bound=sha(ROOT/"frozen-policy.json")))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("action",choices=["capture","panel","summarize","export"]);ap.add_argument("split",choices=["fit","design","confirm","TEST","NAVHARD"]);ap.add_argument("--smoke",action="store_true");ap.add_argument("--protocol",choices=["v1","v2"]);ar=ap.parse_args()
    if ar.action=="capture":capture(ar.split,ar.smoke)
    elif ar.action=="panel":panel(ar.split,ar.protocol,ar.smoke)
    elif ar.action=="summarize":choose_or_measure(ar.split)
    else:export(ar.split)
