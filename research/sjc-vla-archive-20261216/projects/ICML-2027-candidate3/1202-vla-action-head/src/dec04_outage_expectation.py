"""Exact expected native score under intermittent planner-state loss on fixed NAVSIM observations."""
import argparse
from itertools import product
import sys

import numpy as np

from dec04_interrupted_memory import BETAS,DEST,PANEL,RATES,REG,RULES,chains
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as native


def packed(s):
    return s["edge_index"].astype(np.int64)*4096+s["old_slot"].astype(np.int64)*64+s["new_slot"]


def advance(prob,transition,fallback,p,values):
    alive=np.flatnonzero(prob>0)
    kept=transition[alive]
    mass=prob[alive]
    after=np.bincount(kept,weights=(1-p)*mass,minlength=64)
    after[fallback]+=p*mass.sum()
    # The evaluator always sees the actually issued pair, including on a loss.
    physical=sum(float(w)*((1-p)*values[64*int(i)+int(j)]+p*values[64*int(i)+int(fallback)])
                 for i,j,w in zip(alive,kept,mass,strict=True))
    return after,physical


def run_policy(base,edges,routes,transition,fallback,p,root_score,values):
    n=len(base)
    expected=np.zeros(n);agreement=np.zeros(n);intact=base.copy()
    for root,path in routes:
        mass=np.zeros(64);mass[base[root]]=1
        expected[root]=root_score[root];agreement[root]=1
        for e in path:
            i,j=edges[e];intact[j]=transition[e,intact[i]]
            mass,expected[j]=advance(mass,transition[e],fallback[j],p,values[e])
            if not np.isclose(mass.sum(),1,atol=2e-12,rtol=0):raise ValueError("Probability mass changed")
            agreement[j]=mass[intact[j]]
    return expected,agreement,intact


def short_chain_check(base,edges,routes,transition,fallback,p,values,score,agreement):
    checked=0
    for root,path in routes:
        if len(path)<3:continue
        path=path[:6];L=len(path)
        direct=np.zeros((L,2));online=[];choice=base[root]
        for e in path:
            choice=transition[e,choice];online.append(choice)
        for lost in product((False,True),repeat=L):
            count=sum(lost);weight=p**count*(1-p)**(L-count)
            choice=base[root]
            for k,e in enumerate(path):
                j=edges[e,1]
                current=fallback[j] if lost[k] else transition[e,choice]
                direct[k]+=weight*np.array([values[e][64*int(choice)+int(current)],float(current==online[k])])
                choice=current
        indices=edges[path,1]
        np.testing.assert_allclose(direct,np.column_stack((score[indices],agreement[indices])),rtol=0,atol=2e-12)
        checked+=1
        if checked==16:break
    if checked<1:raise ValueError("No genuine short trajectory chains verified")
    return checked


def resynchronization(base,edges,routes,transition,fallback,intact):
    total=0;changed=0;never=0;by_h={h:[0,0] for h in (1,2,3,4,8)}
    for _,path in routes:
        for k,e in enumerate(path):
            total+=1
            j=edges[e,1];choice=fallback[j]
            if choice==intact[j]:continue
            changed+=1;remaining=len(path)-1-k;recovered=None
            for h,ne in enumerate(path[k+1:],start=1):
                choice=transition[ne,choice]
                if choice==intact[edges[ne,1]]:
                    recovered=h;break
            if recovered is None:never+=1
            for h,row in by_h.items():
                if remaining>=h:
                    row[0]+=1;row[1]+=int(recovered is not None and recovered<=h)
    return {"candidate_interruptions":total,"changed_at_loss":changed,"branch_ended_before_observed_resync":never,
            "followup":{str(h):{"changed_with_at_least_h_following_edges":a,"resynchronized_by_h":b}
                        for h,(a,b) in by_h.items()}}


def native_endpoint(folder,scope,name,tokens,version="v2.2"):
    ds,tok,cases,_,_,_=native.cohort(PANEL[scope],version)
    spec=native.native_rows(folder,[name],ds,version,tok)[0]
    return native.load_scores(spec,tok,cases,native.score.V2_FIELDS,False).loc[tokens,"score"].to_numpy()


def main(panel,algorithm_only):
    folder=DEST/panel;support=folder/"support.npz";q=read(folder/"support.json")
    if sha(support)!=q["support_sha256"] or q["registration"]!=sha(REG):
        raise ValueError("Support no longer matches the registration")
    with np.load(support) as z:s={k:z[k] for k in z.files}
    tokens=s["token"].tolist();base=s["base_slot"];edges=s["edges"];routes=chains(len(tokens),edges)
    keys=packed(s)
    if not (np.diff(keys)>0).all():raise ValueError("The sparse pair index must be sorted and unique")
    if algorithm_only:
        # Exercise mathematical enumeration on the real support before native scores are opened.
        roots=(base.astype(float)+1)/65
        reward=((keys%4093)+1)/4094
        reward_source=None
    else:
        path=folder/"rewards.npz"
        checked=read(folder/"rewards.json")
        if (checked["status"]!="PASS" or not checked["native_adjacency_exact"] or
                checked["support_sha256"]!=q["support_sha256"] or checked["rewards_sha256"]!=sha(path)):
            raise ValueError("The pair rewards do not match the verified native support")
        with np.load(path) as z:
            for k in ("token","edges","edge_index","old_slot","new_slot"):np.testing.assert_array_equal(z[k],s[k])
            roots=z["root_score"];reward=z["pair_score"]
        reward_source=sha(path)
    if not (np.isfinite(reward).all() and np.isfinite(roots[[r for r,_ in routes]]).all()):
        raise ValueError("An eligible root or pair lacks a native score")
    values=[{} for _ in edges]
    for code,v in zip(keys,reward,strict=True):
        e,k=divmod(int(code),4096);values[e][k]=float(v)
    _,_,_,_,source_records,_=native.cohort(PANEL[panel],"v2.2")
    clusters=[source_records[t] for t in tokens]
    matrices={};boots={};clocks={};brute={};extremes={}
    for beta,abbr in ((.01,"01"),(.04,"04")):
        t=s["t"+abbr];r=s["r"+abbr]
        for rule in RULES:
            fallback=base if rule=="base" else r
            for p in RATES:
                score,agree,intact=run_policy(base,edges,routes,t,fallback,p,roots,values)
                key=f"b{abbr}-{rule}-p{round(100*p):02d}"
                matrices[key]=np.stack((score,agree),axis=1)
                if p==.20:brute[key]=short_chain_check(base,edges,routes,t,fallback,p,values,score,agree)
                if p==0:clocks[f"b{abbr}-{rule}"]=resynchronization(base,edges,routes,t,fallback,intact)
        for p in RATES:
            tag=f"p{round(100*p):02d}"
            a=matrices[f"b{abbr}-reconstruct-{tag}"];b=matrices[f"b{abbr}-base-{tag}"]
            boots[f"b{abbr}-{tag}"]=native.contrasts([a],[b],clusters,["score","agreement"],10000,20261204)
        np.testing.assert_allclose(matrices[f"b{abbr}-base-p00"],matrices[f"b{abbr}-reconstruct-p00"],rtol=0,atol=2e-12)
        if not algorithm_only:
            ep=ROOT/"evidence/native/metric-first-history-v1"/panel/"v2.2"
            for key,name,where in ((f"b{abbr}-base-p00","online-constrained" if abbr=="01" else "online-metric-first",ep),
                                   (f"b{abbr}-base-p100","base",ep)):
                orig=native_endpoint(where,panel,name,tokens)
                extremes[key]=float(np.abs(matrices[key][:,0]-orig).max())
                np.testing.assert_allclose(matrices[key][:,0],orig,rtol=0,atol=3e-12)
            if abbr=="01":
                key="b01-reconstruct-p100"
                orig=native_endpoint(ROOT/"evidence/native/three-references-v1"/panel/"v2.2",panel,"reconstructed-common",tokens)
                extremes[key]=float(np.abs(matrices[key][:,0]-orig).max())
                np.testing.assert_allclose(matrices[key][:,0],orig,rtol=0,atol=3e-12)
    if algorithm_only:
        atomic_json(folder/"enumeration-audit.json",{"status":"PASS","scope":"probability propagation only, illustrative edge values",
            "real_support_sha256":sha(support),"exhaustively_enumerated_prefixes":brute,"native_scores_used":False})
        print(panel,"brute force matches propagated laws",brute,flush=True);return
    rows=folder/"expected-by-request.npz"
    with (folder/".expected.npz").open("wb") as dest:
        np.savez_compressed(dest,token=s["token"],**matrices)
    (folder/".expected.npz").replace(rows)
    opened={"status":"PASS","panel":panel,"requests":len(tokens),"native_edges":len(edges),"recordings":len(set(clusters)),
            "support_sha256":sha(support),"native_reward_sha256":reward_source,"row_expectations_sha256":sha(rows),
            "verified_reference_maximum_absolute_errors":extremes,"exhaustively_enumerated_prefixes":brute,
            "probability_assumption":"independent loss on each true non-root transition; shared observed logs and actual adjacent commands for scoring",
            "pairwise":boots,"single_interruption_resynchronization":clocks,
            "registration":sha(REG),"reported_values":"score fractions, agreement fractions"}
    atomic_json(folder/"opened.json",opened)
    primary=boots["b01-p20"]["score"]
    print(panel,len(tokens),"p=.20, beta=.01",100*primary["difference"],100*np.array(primary["ci95"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",choices=PANEL);parser.add_argument("--algorithm-only",action="store_true")
    args=parser.parse_args()
    main(args.panel,args.algorithm_only)
