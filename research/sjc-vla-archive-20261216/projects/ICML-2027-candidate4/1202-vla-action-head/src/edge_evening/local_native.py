"""Select on complete original source recordings with the same native cross-frame metric used at test."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from local_consensus import ROOT,REG,CONTROLS,NAMES,KINDS,EPS,RAD,tag,predict_batch,TASK
from dense_eval import Base
from advantage import sha,store,read
from features import bound_train,past_state
from capture import arrays
from train import atomic_file
from physical_eval import assets

def export(split,small):
    internal=split in ("design","confirm")
    if split!="design" and not (ROOT/"frozen-policy.json").is_file():raise ValueError("Freeze source B first")
    names=NAMES if split=="design" else read(ROOT/"frozen-policy.json")["formal_arms"]
    if internal:
        m,ids,_,bind=bound_train("sft-g2",split,ROOT/"frozen-policy.json" if split=="confirm" else None)
        all_idx=np.arange(len(m.tokens));tokens=m.tokens.astype(str);aux=past_state(ids);base=Base();torch.set_num_threads(6)
    else:
        tokens,p,_,s,_=assets(split);all_idx=np.arange(len(tokens));bind=sha(TASK/"runtime/edge-credible-ties/cohorts"/split/"complete.json")
    if small:
        if not internal:raise ValueError("A source-only engineering panel is required")
        from source import TRAIN
        log=np.load(TRAIN/"log.npy",mmap_mode="r")[ids].astype(str);frame=np.load(TRAIN/"frame.npy",mmap_mode="r")[ids]
        pair={(name,int(f)):i for i,(name,f) in enumerate(zip(log,frame,strict=True))}
        seq=next(([i,pair[(l,int(t)+1)],pair[(l,int(t)+2)]] for i,(l,t) in enumerate(zip(log,frame,strict=True)) if (l,int(t)+1) in pair and (l,int(t)+2) in pair),None)
        if seq is None:raise ValueError("Source panel must contain consecutive physical frames")
        all_idx=np.asarray(seq);tokens=tokens[all_idx]
    predictions={k:[] for k in names}
    with torch.inference_mode():
        for st in range(0,len(all_idx),48):
            idx=all_idx[st:st+48]
            if internal:
                d=m.gather(idx);ps,_,v,_=base(d["z"],d["query"],torch.from_numpy(aux[idx]));poses=ps.numpy();prior=v.numpy()
            else:poses,prior=p[idx],s[idx]
            result=predict_batch(poses,prior,names)
            for k,val in result.items():predictions[k].append(val)
    dest=ROOT/("engineering" if small else "evaluations" if internal else "official")/split;dest.mkdir(parents=True,exist_ok=True)
    files={};aliases={};known={}
    import hashlib
    for name,parts in predictions.items():
        y=np.concatenate(parts);h=hashlib.sha256(y.tobytes()).hexdigest()
        if h not in known:
            alias=known[h]=name;file=dest/(name+".json")
            buf=json.dumps(dict(zip(tokens.tolist(),y.tolist(),strict=True)),allow_nan=False,separators=(",",":")).encode()
            atomic_file(file,lambda f:f.write(buf));files[name]=sha(file)
        aliases[name]=known[h]
    panel=dest/"tokens.npz";arrays(panel,tokens=tokens)
    store(dest/"exports.json",dict(files=files,aliases=aliases,rows=len(tokens),panel=sha(panel),source_binding=bind,
          bound=sha(ROOT/"frozen-policy.json") if split!="design" else sha(REG)))
def panel(split,v,small):
    dst=ROOT/("engineering" if small else "evaluations")/split;sig=read(dst/"exports.json");out=dst/("native-"+v)
    if sha(dst/"tokens.npz")!=sig["panel"] or any(sha(dst/(k+".json"))!=h for k,h in sig["files"].items()):raise ValueError("Source predictions changed")
    if not (out/"complete.json").is_file():
        with TemporaryDirectory(dir=dst) as tmp:
            stage=Path(tmp)/"native";argv=[sys.executable,"-Bu",str(Path(__file__).with_name("source_sequence_score.py")),"--role",split,"--protocol",v,"--panel",str(dst/"tokens.npz"),"--workers","1" if small else "30","--output",str(stage)]
            if small:argv+=["--engineering"]
            for k in sig["files"]:argv+=["--predictions",k+"="+str(dst/(k+".json"))]
            subprocess.run(argv,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),check=True);stage.rename(out)
    f=read(out/"complete.json")
    if f["status"]!="panel" or f["scenes"]!=sig["rows"] or {k:v["sha256"] for k,v in f["predictions"].items()}!=sig["files"]:raise ValueError("Source native panel changed")
    vals={n:f["models"][k]["value"] for n,k in sig["aliases"].items()}
    count=None
    if v=="v2":
        ct={x["metric_counts"]["two_frame_extended_comfort"] for x in f["models"].values()}
        if len(ct)!=1:raise ValueError("Inconsistent history coverage")
        count=ct.pop()
        if not small and count<sig["rows"]//2:raise ValueError("The planned full source recordings lost cross-frame comfort")
    store(dst/(v+"-verified.json"),dict(means=vals,rows=sig["rows"],native=sha(out/"complete.json"),extended_comfort=count))

def choose():
    d=ROOT/"evaluations/design";v1,v2=[read(d/(v+"-verified.json")) for v in ("v1","v2")]
    if v1["rows"]!=6843 or v2["rows"]!=6843:raise ValueError("Need all 6,843 B scenes")
    m1,m2=v1["means"],v2["means"];objective=lambda k:min(m1[k]-94,m2[k]-92)
    family={k:max((tag(k,e,r) for e in EPS for r in RAD),key=objective) for k in KINDS}
    champ=max((*CONTROLS[:3],*family.values()),key=objective)
    joint=family["behavior-local-pull"];e,r=next((e,r) for e in EPS for r in RAD if tag("behavior-local-pull",e,r)==joint)
    matched=[tag(k,e,r) for k in KINDS]
    names=list(dict.fromkeys([champ,*CONTROLS,*family.values(),*matched]))
    freeze=ROOT/"frozen-policy.json";meta=dict(status="FULL_DESIGN_FROZEN_FOR_CONFIRMATION",rows=6843,full_source_extended_comfort=v2["extended_comfort"],
          single_nomination=champ,transfer_nomination=joint,nominees={"fixed":"six-components","absolute":tag("behavior-pull",e,r),**family},
          formal_arms=names,design={"v1":m1,"v2":m2},source=sha(d/"exports.json"),registered=sha(REG))
    if freeze.is_file() and read(freeze)!=meta:raise ValueError("Cannot change frozen source nomination")
    store(freeze,meta);plugin=Path(__file__).with_name("local_deploy.py")
    for arm in names:
        kd=ROOT/"policies"/arm;w=kd/"policy.json";store(w,dict(name=arm,freeze=sha(freeze)))
        store(kd/"hug-entry.json",dict(kind="custom",method=arm,weights=str(w),weights_sha256=sha(w),plugin=str(plugin),plugin_sha256=sha(plugin)))
    print(champ,family,v2["extended_comfort"],flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("action",choices=("export","panel","choose","score","stats"));ap.add_argument("split",choices=("design","confirm","TEST","NAVHARD"));ap.add_argument("--protocol",choices=("v1","v2","navhard"));ap.add_argument("--small",action="store_true");a=ap.parse_args()
    if a.action=="export":export(a.split,a.small)
    elif a.action=="panel":panel(a.split,a.protocol,a.small)
    elif a.action=="choose":choose()
    else:
        import official
        official.ROOT=ROOT
        if a.action=="score":official.score(a.split,a.protocol)
        else:official.summarize(a.split)
