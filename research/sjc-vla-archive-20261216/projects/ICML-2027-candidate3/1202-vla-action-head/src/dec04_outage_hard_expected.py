"""Exact two-stage expectation conditional on original endpoint and synthetic pair outcomes."""
from itertools import product
import sys

import numpy as np

from dec04_interrupted_memory import DEST,RATES
from navhard_recording_clusters import parents
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as pn


def read_native(folder,name,split,tokens,cases):
    spec=pn.native_rows(folder,[name],split,"v2.2",tokens)[0]
    return pn.load_scores(spec,tokens,cases,pn.score.V2_FIELDS,True).loc[tokens],spec["sha256"]


def branch_data(frame,parent,children):
    labels=list(children)
    w=frame.loc[labels,"weight"].to_numpy(dtype=float)
    if (w<0).any() or w.sum()<=0:raise ValueError("Invalid native continuation weight")
    return float(frame.at[parent,"score"]),w/w.sum(),frame.loc[labels,"score"].to_numpy(dtype=float)


def group_expectation(online,lost,p):
    a,wa,c=online;b,wb,d=lost
    child_mean=(1-p)*c+p*d
    return (1-p)*a*(wa@child_mean)+p*b*(wb@child_mean)


def explicit_group(online,lost,p):
    a,wa,c=online;b,wb,d=lost
    k=len(c)
    total=0.
    for pattern in product((False,True),repeat=k+1):
        count=sum(pattern);prob=p**count*(1-p)**(k+1-count)
        parent,weights=(b,wb) if pattern[0] else (a,wa)
        total+=prob*parent*float(weights@np.where(pattern[1:],d,c))
    return total


def validate_mixed(frames,mapping,pair_loss):
    online,reconstructed,mixed=frames
    prediction=mixed.copy()
    for first,children in mapping.items():
        parent_source=reconstructed if pair_loss[first] else online
        for tok in first:
            prediction.loc[tok,["score","weight","action_id"]]=parent_source.loc[tok,["score","weight","action_id"]]
        for pair in children:
            child_source=reconstructed if pair_loss[pair] else online
            for tok in pair:
                prediction.at[tok,"weight"]=parent_source.at[tok,"weight"]
                prediction.loc[tok,["score","action_id"]]=child_source.loc[tok,["score","action_id"]]
    errors={}
    for k in ("score","weight","action_id"):
        errors[k]=float(np.abs(prediction[k].to_numpy()-mixed[k].to_numpy()).max())
        np.testing.assert_allclose(prediction[k],mixed[k],rtol=0,atol=2e-12)
    aa=pn.groups(prediction,mapping,["score"]);bb=pn.groups(mixed,mapping,["score"])
    np.testing.assert_allclose(aa,bb,rtol=0,atol=2e-12)
    errors["group_score"]=float(np.abs(aa[:,0]-bb[:,0]).max())
    return errors


def main():
    folder=DEST/"NAVHARD"
    pred=read(folder/"predictions.json")
    if pred["manifest"]!=sha(folder/"policies.json") or pred["mask"]!=sha(folder/"mask.npz"):
        raise ValueError("Changed mixed intervention")
    if read(folder/"native/PASS.json")["versions"]!={"v2.2":{"policies":2,"tokens":5912}}:
        raise ValueError("Incomplete independent native scoring")
    split,tokens,cases,mapping,recordings,_=parents()
    cluster=[r["session"] for r in recordings]
    old=ROOT/"evidence/native/metric-first-history-v1/NAVHARD/v2.2"
    common=ROOT/"evidence/native/three-references-v1/NAVHARD/v2.2"
    new=folder/"native/v2.2"
    panels={"base":(old,"base"),"o01":(old,"online-constrained"),"o04":(old,"online-metric-first"),
            "r01":(common,"reconstructed-common"),"r04":(new,"reconstruct-common-004"),"mixed":(new,"reconstruct-mixed-001")}
    frames={};sources={}
    for key,(where,arm) in panels.items():
        frames[key],sources[key]=read_native(where,arm,split,tokens,cases)
    with np.load(folder/"mask.npz") as z:
        ids=z["token"];pair_loss={(ids[j],ids[i]):bool(a) for (i,j),a in zip(z["edges"],z["loss"],strict=True)}
    linked={p for g,children in mapping.items() for p in (g,*children)}
    if set(pair_loss)!=linked or len(linked)!=2956:raise ValueError("Incomplete native pair partition")
    roots=[old for _,old in linked]
    for f in frames.values():np.testing.assert_array_equal(f.loc[roots,"action_id"],frames["base"].loc[roots,"action_id"])
    mixed_errors=validate_mixed([frames["o01"],frames["r01"],frames["mixed"]],mapping,pair_loss)
    values={};exact_checks=0
    for strength in ("01","04"):
        for rule in ("base","reconstruct"):
            online=frames["o"+strength];lost=frames["base" if rule=="base" else "r"+strength]
            endpoints=[pn.groups(f,mapping,["score"])[:,0] for f in (online,lost)]
            outcomes=np.zeros((len(mapping),len(RATES)))
            for i,(first,children) in enumerate(mapping.items()):
                for j,parent in enumerate(first):
                    kids=[v[j] for v in children]
                    pre=branch_data(online,parent,kids);post=branch_data(lost,parent,kids)
                    outcomes[i]+=np.array([group_expectation(pre,post,p) for p in RATES])/2
                    if len(kids)<=7 and exact_checks<64:
                        np.testing.assert_allclose(group_expectation(pre,post,.2),explicit_group(pre,post,.2),rtol=0,atol=2e-12)
                        exact_checks+=1
            np.testing.assert_allclose(outcomes[:,[0,-1]],np.stack(endpoints,axis=1),rtol=0,atol=2e-12)
            values[(strength,rule)]=outcomes
    if exact_checks<8:raise ValueError("Insufficient exact joint-pattern enumeration checks")
    result={}
    for strength in ("01","04"):
        for j,p in enumerate(RATES):
            m=pn.contrasts([values[strength,"reconstruct"][:,j,None]],[values[strength,"base"][:,j,None]],
                           cluster,["score"],10000,20261204)
            result[f"b{strength}-p{round(100*p):02d}"]=m
    path=folder/"expected-groups.npz"
    with (folder/".groups.npz").open("wb") as f:
        np.savez_compressed(f,original_pairs=np.array(list(mapping)),rates=RATES,
                            **{b+"-"+r:x for (b,r),x in values.items()})
    (folder/".groups.npz").replace(path)
    report={"status":"PASS","panel":"NAVHARD","requests":len(tokens),"groups":len(mapping),"recordings":len(set(cluster)),
            "pairwise":result,"verified_native_mixed_max_abs_error":mixed_errors,"verified_native_rows":len(tokens),
            "finite_enumeration_checks":exact_checks,"sources":sources,"group_file_sha256":sha(path),
            "independent_interruptions_between_pairs":True,"recording_bootstrap_draws":10000,
            "registration":sha(ROOT/"notes/interrupted-memory-navhard-dec04.md")}
    atomic_json(folder/"opened.json",report)
    main_value=result["b01-p20"]["score"]
    print("NavHard",100*main_value["difference"],100*np.array(main_value["ci95"]),mixed_errors,flush=True)


if __name__=="__main__":main()
