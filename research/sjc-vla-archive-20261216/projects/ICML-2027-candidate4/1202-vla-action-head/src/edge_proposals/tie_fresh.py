"""Confirm the joint-tie intervention on recording groups external to the original study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import torch

from joint_native_ties import ARMS,COPIES,OUT as WEIGHTS,ROOT,TASK,atomic,read,sha,verify_grid,write

OUT=TASK/"runtime/edge-tie-fresh"
CONTRACT=TASK/"research/edge-tie-fresh-recordings.md"
FEATURES=TASK/"runtime/edge_backbone"
RAW=TASK/"runtime/corpus-raw/TUNE"
NAMES=[f"{b}.{s}.{a}" for b,s in COPIES for a in ARMS]


def split_rows():
    tok=np.load(RAW/"token.npy").astype(str); session=np.load(RAW/"session.npy").astype(str)
    if len(tok)!=17475 or len(set(tok))!=17475 or len(set(session))!=32:raise ValueError("Wrong external development split")
    old=set(np.load(TASK/"runtime/corpus-raw/TRAIN/session.npy").astype(str))
    if old.intersection(session):raise ValueError("New confirmation drives overlap scorer fitting")
    rows={s:sorted(np.flatnonzero(session==s),key=lambda i:hashlib.sha256(("271059-"+tok[i]).encode()).digest()) for s in sorted(set(session))}
    pick=[]
    for depth in range(max(map(len,rows.values()))):
        for indices in rows.values():
            if depth<len(indices):pick.append(indices[depth])
            if len(pick)==2048:
                chosen=np.array(sorted(pick,key=lambda n:tok[n]))
                return tok[chosen],session[chosen],chosen
    raise ValueError("Could not cover the declared new cohort")


def extract(bone,ids,indices):
    folder=FEATURES/(bone+"-formal")/"TUNE"
    plan=FEATURES/(bone+"-formal-priority-plans")/"TUNE/plan.json"
    spec=read(plan);check=read(folder/"complete.json");digest=sha(plan)
    if check["plan_sha256"]!=digest or spec["count"]!=17475 or check["count"]!=17475:raise ValueError("Changed full VLM observation plan")
    loc={t:i for i,t in enumerate(ids)}
    z=np.empty((len(ids),132,2048),np.uint16);q=np.empty((len(ids),2048),np.uint16);seen=np.zeros(len(ids),bool)
    expected=np.load(RAW/"index.npy")[indices]
    for c,p in zip(check["chunks"],spec["chunks"],strict=True):
        f=folder/c["name"];receipt=f/"complete.json";proof=read(receipt)
        if c["name"]!=p["name"] or c["sha256"]!=sha(receipt) or proof["plan_sha256"]!=digest or proof["rows_sha256"]!=p["sha256"]:
            raise ValueError("Changed visual block receipt")
        t=np.load(f/"token.npy").astype(str);hits=[(i,loc[v])for i,v in enumerate(t) if v in loc]
        if not hits:continue
        for key in ("token","index","z","query"):
            if sha(f/(key+".npy"))!=proof["files"][key]:raise ValueError("Changed verified observed feature file")
        src,dst=map(np.asarray,zip(*hits,strict=True))
        if seen[dst].any() or not np.array_equal(np.load(f/"index.npy")[src],expected[dst]):raise ValueError("Mismatched feature row index")
        z[dst]=np.load(f/"z.npy",mmap_mode="r")[src];q[dst]=np.load(f/"query.npy",mmap_mode="r")[src];seen[dst]=True
    if not seen.all():raise ValueError("Missing visual observations")
    return torch.from_numpy(z).view(torch.bfloat16),torch.from_numpy(q).view(torch.bfloat16),digest


def export(smoke):
    ids,session,ix=split_rows()
    if smoke: ids,session,ix=ids[:4],session[:4],ix[:4]
    dst=OUT/("engineering" if smoke else "external");f=dst/"commands.npz";seal=read(WEIGHTS/"fits/sealed.json")
    past=torch.from_numpy(np.array(np.load(RAW/"aux.npy",mmap_mode="r")[ix],copy=True))
    plans={};features={};chosen={};max_earlier=0.
    for bone in sorted(set(b for b,_ in COPIES)):
        z,q,features[bone]=extract(bone,ids,ix)
        for b,s in COPIES:
            if b!=bone:continue
            model,gen=verify_grid(b,s);model.eval();heads={}
            for arm in ARMS:
                key=f"{bone}.{s}.{arm}";c=WEIGHTS/"fits"/f"{b}-{s}"/arm;proof=read(c/"complete.json")
                if proof["identity"]["base"]!=gen["weights_sha256"] or sha(c/"weights.pt")!=proof["weights_sha256"] or seal["choices"][key]!=proof["choices_sha256"]:
                    raise ValueError("New confirmation changed its frozen readout or generator")
                head=verify_grid(b,s)[0].value.eval();head.load_state_dict(torch.load(c/"weights.pt",weights_only=True,map_location="cpu"));heads[arm]=head
                plans[key]=[];chosen[key]=[]
            with torch.inference_mode():
                for start in range(0,len(ids),32):
                    features_in=[];hook=model.value.register_forward_pre_hook(lambda _,args:features_in.append(args[0]))
                    try:poses,_=model(z[start:start+32],q[start:start+32],past[start:start+32])
                    finally:hook.remove()
                    for arm,head in heads.items():
                        key=f"{bone}.{s}.{arm}";slot=head(features_in[0]).sigmoid().mean(-1).argmax(1)
                        selected=poses[torch.arange(len(slot)),slot]
                        plans[key].append(selected.numpy());chosen[key].append(slot.numpy())
                        if smoke:
                            independent=verify_grid(b,s)[0].eval();independent.value.load_state_dict(head.state_dict())
                            pos,log=independent(z[start:start+32],q[start:start+32],past[start:start+32]);index=log.sigmoid().mean(-1).argmax(1)
                            max_earlier=max(max_earlier,float((selected-pos[torch.arange(len(slot)),index]).abs().max()))
    if max_earlier!=0:raise ValueError("Packed joint scorer differs from independent deployment")
    arrays=np.stack([np.concatenate(plans[k]) for k in NAMES],axis=1)
    atomic(f,lambda h:np.savez(h,tokens=ids,sessions=session,candidate_ids=np.tile(NAMES,(len(ids),1)),poses=arrays,
                                choices=np.stack([np.concatenate(chosen[k]) for k in NAMES],axis=1)))
    write(dst/"sealed.json",{"rows":len(ids),"recordings":len(set(session)),"commands":sha(f),"weights":sha(WEIGHTS/"fits/sealed.json"),
          "contract":sha(CONTRACT),"features":features,"smoke":smoke,"independent_deployment_check":max_earlier if smoke else None})


def score(v,smoke,workers):
    dst=OUT/("engineering" if smoke else "external");f=dst/"commands.npz";signed=read(dst/"sealed.json")
    if sha(f)!=signed["commands"] or signed["weights"]!=sha(WEIGHTS/"fits/sealed.json"):raise ValueError("Changed predictions after sealing")
    if (dst/v/"complete.json").exists():return
    with tempfile.TemporaryDirectory(dir=dst) as temp:
        out=Path(temp)/"native"
        subprocess.run([sys.executable,"-B",str(TASK/"src/score_candidates.py"),"--protocol",v,"--split","TUNE","--workers",str(workers),
                        "--batch-size","64","--verify-per-scene",str(len(NAMES)),"--input",str(f),"--output",str(out)],
                        check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1"))
        out.rename(dst/v)


def report(smoke):
    dst=OUT/("engineering" if smoke else "external");f=dst/"commands.npz";proof=read(dst/"sealed.json")
    with np.load(f) as z: ids,session=z["tokens"],z["sessions"]
    group,ix,cnt=np.unique(session,return_inverse=True,return_counts=True)
    draw=np.random.default_rng(271059).multinomial(len(group),np.full(len(group),1/len(group)),size=10000)
    result={}
    for v,m in (("v1","score"),("v2","score_no_ec")):
        base=dst/v; native=read(base/"complete.json")
        if (native["input_sha256"]!=proof["commands"] or native["verified"]!=len(ids)*len(NAMES)
                or not np.array_equal(np.load(base/"tokens.npy").astype(str),ids) or not np.array_equal(np.load(base/"candidate_ids.npy"),np.tile(NAMES,(len(ids),1)))
                or sha(base/"metrics.npy")!=native["files_sha256"]["metrics.npy"]):raise ValueError("New confirmation did not replay every selected trajectory")
        matrix=100*np.load(base/"metrics.npy")[:,:,native["metric_names"].index(m)].astype(np.float64);result[v]={}
        for b in ("release","sft-g2"):
            data={a:np.stack([matrix[:,NAMES.index(f"{bone}.{s}.{a}")] for bone,s in COPIES if b==bone]) for a in ARMS}
            difference=(data["teacher"]-data["permuted-pairs"]).mean(0)
            totals=np.bincount(ix,weights=difference)
            result[v][b]={"by_seed":{a:t.mean(1).tolist() for a,t in data.items()},"teacher_minus_permuted":float(difference.mean()),
                          "recording_ci95":np.quantile((draw@totals)/(draw@cnt),[.025,.975]).tolist()}
    write(dst/"complete.json",{"contract":sha(CONTRACT),"source":sha(f),"rows":len(ids),"recordings":len(group),"scope":"Independent new-scorer validation; complete protocol per chosen scene, no EC","results":result})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("smoke","run"));p.add_argument("--workers",type=int,default=18)
    a=p.parse_args();small=a.phase=="smoke";torch.set_num_threads(2)
    destination=OUT/("engineering" if small else "external")
    if not (destination/"sealed.json").exists():export(small)
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda v:score(v,small,1 if small else a.workers),("v1","v2")))
    report(small)
