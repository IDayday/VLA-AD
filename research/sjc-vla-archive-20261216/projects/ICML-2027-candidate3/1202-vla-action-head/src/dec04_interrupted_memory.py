"""Propagate the issued-action distribution along logged requests under independent memory losses."""
import argparse
from pathlib import Path
import sys

import numpy as np

from pack_labels import atomic_json
from residual_panel import ROOT, read, sha


DEST=ROOT/"evidence/resume-1204/interrupted-memory"
REG=ROOT/"notes/interrupted-memory-dec04.md"
BETAS=(.01,.04)
RATES=(0.,.05,.20,.50,1.)
RULES=("base","reconstruct")
PANEL={"TUNE-dev":"tune-dev","TUNE-confirmation":"tune-confirmation","TEST":"navtest"}


def chains(n,edges):
    successor=np.full(n,-1,np.int32)
    has_previous=np.zeros(n,bool)
    for e,(i,j) in enumerate(edges):
        if successor[i]>=0 or has_previous[j] or i==j:
            raise ValueError("Official edge graph is not a union of chains")
        successor[i]=e
        has_previous[j]=True
    routes=[]
    visited=set()
    for root in np.flatnonzero(~has_previous):
        path=[];i=root
        while successor[i]>=0:
            e=int(successor[i])
            if e in visited:raise ValueError("Unexpected cycle")
            visited.add(e);path.append(e);i=edges[e,1]
        routes.append((int(root),path))
    if len(visited)!=len(edges):raise ValueError("Unreachable closed cycle in official scheduling graph")
    return routes


def inputs(panel):
    obs=ROOT/"cache/agentinput-inertia-v1"/panel
    graph=ROOT/"cache/agentinput-memory-edges-v1"/panel
    paths=(obs/"current/menu.npz",obs/"strict-ec/menu-ec.npz",graph/"table.npz")
    for path,key in zip(paths,("menu_sha256","sha256","digest"),strict=True):
        if read(path.parent/"PASS.json")[key]!=sha(path):raise ValueError("Frozen menu, reference or graph changed")
    with np.load(paths[0]) as c,np.load(paths[1]) as s,np.load(paths[2]) as g:
        tokens=g["token"];ids=g["ids"];edges=g["edges"];packed=g["bits"]
        pos={t:i for i,t in enumerate(c["token"])};order=[pos[t] for t in tokens]
        np.testing.assert_array_equal(c["ids"][order],ids)
        q=c["base"][order].astype(np.float64)
        base=q.argmax(axis=1).astype(np.uint8)
        np.testing.assert_array_equal(c["chosen"][order],ids[np.arange(len(tokens)),base])
        pos={t:i for i,t in enumerate(s["token"])};order=[pos[t] for t in tokens]
        np.testing.assert_array_equal(s["ids"][order],ids)
        strict=s["ec"][order].astype(bool)
    if len(set(tokens))!=len(tokens) or not np.isfinite(q).all():raise ValueError("Invalid current scores")
    maps={};reconstruction={}
    for beta in BETAS:
        penalty=beta*np.log(.01)
        reconstruction[beta]=(q+np.where(strict,0.,penalty)).argmax(axis=1).astype(np.uint8)
        transition=np.zeros((len(edges),64),dtype=np.uint8)
        for a in range(0,len(edges),128):
            b=min(a+128,len(edges))
            bits=np.unpackbits(packed[a:b].reshape(-1,64,8),axis=2).astype(bool)
            transition[a:b]=(q[edges[a:b,1],None,:]+np.where(bits,0.,penalty)).argmax(axis=2)
        maps[beta]=transition
    return tokens,ids,base,edges,maps,reconstruction,{str(p.relative_to(ROOT)):sha(p) for p in paths}


def verify_extremes(panel,tokens,ids,base,edges,routes,maps,reconstruction):
    for beta,name in ((.01,"online-constrained"),(.04,"online-metric-first")):
        take=base.copy()
        for _,path in routes:
            for e in path:
                i,j=edges[e];take[j]=maps[beta][e,take[i]]
        path=ROOT/"runs/metric-first-history-v1"/panel/(name+".npz")
        with np.load(path) as old:
            result=dict(zip(old["token"].tolist(),old["action_id"].tolist(),strict=True))
        np.testing.assert_array_equal(ids[np.arange(len(ids)),take],[result[t] for t in tokens])
    reference=ROOT/"runs/three-references-v1"/panel/"reconstructed-common.npz"
    if reference.exists():
        fallback=base.copy();fallback[edges[:,1]]=reconstruction[.01][edges[:,1]]
        with np.load(reference) as old:
            result=dict(zip(old["token"].tolist(),old["action_id"].tolist(),strict=True))
        np.testing.assert_array_equal(ids[np.arange(len(ids)),fallback],[result[t] for t in tokens])


def support(panel):
    tokens,ids,base,edges,maps,reconstruction,sources=inputs(panel)
    routes=chains(len(tokens),edges)
    verify_extremes(panel,tokens,ids,base,edges,routes,maps,reconstruction)
    pairs=[set() for _ in edges]
    reach=np.zeros_like(ids,dtype=bool)
    for beta in BETAS:
        for fallback in (base,reconstruction[beta]):
            for root,path in routes:
                possible={int(base[root])};reach[root,base[root]]=True
                for e in path:
                    j=edges[e,1];lost=int(fallback[j]);new={lost}
                    for old in possible:
                        kept=int(maps[beta][e,old])
                        pairs[e].update((64*old+kept,64*old+lost));new.add(kept)
                    possible=new;reach[j,list(possible)]=True
    pair_e=np.repeat(np.arange(len(edges),dtype=np.int32),[len(s) for s in pairs])
    packed=np.array([v for s in pairs for v in sorted(s)],np.int32)
    folder=DEST/panel;folder.mkdir(parents=True,exist_ok=True)
    path=folder/"support.npz"
    with (folder/".support.npz").open("wb") as f:
        np.savez_compressed(f,token=tokens,ids=ids,base_slot=base,reachable=reach,edges=edges,
            edge_index=pair_e,old_slot=(packed//64).astype(np.uint8),new_slot=(packed%64).astype(np.uint8),
            t01=maps[.01],t04=maps[.04],r01=reconstruction[.01],r04=reconstruction[.04])
    (folder/".support.npz").replace(path)
    result={"status":"PASS","panel":panel,"rows":len(tokens),"roots":len(routes),"edges":len(edges),
           "reachable_token_actions":int(reach.sum()),"maximum_current_actions_on_one_request":int(reach.sum(axis=1).max()),
           "reachable_pairs":len(pair_e),"source_files":sources,"support_sha256":sha(path),"registration":sha(REG)}
    atomic_json(folder/"support.json",result)
    print(panel,result["rows"],result["reachable_token_actions"],result["reachable_pairs"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",choices=PANEL)
    args=parser.parse_args()
    support(args.panel)
