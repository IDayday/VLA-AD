"""Load one-world camera/VLA observations independently from paired physical evaluation targets."""

import json
from pathlib import Path

import numpy as np

from motion_factor_flow import FILES,OUT,ROOT,TASK
from motion_observed import ego_features
from motion_within_pair_data import digest,native_menu,one_native,one_track,read,subset,write
from world_action_menu import longitudinal_menu


def load(profile,folds,menu):
    if profile=="late" and not (OUT/"frozen.json").exists():raise RuntimeError("Frozen fit required")
    base=TASK/"inputs/world-late-ramp" if profile=="late" else ROOT
    cases=[c for c in read(base/FILES[profile])["cases"] if c["fold"] in folds]
    ids={c.get("parent_id",c["id"]) for c in cases}
    labels={r["id"]:r["h4"] for r in read(TASK/"results/world-motion/common-menu.json")["rows"] if r["id"] in ids}
    rows=[]
    for c in cases:
        cid=c["id"];parent=c.get("parent_id",cid)
        folder=base/"rendered"/cid
        action=read(folder/"ACTIONS.json"); render=read(folder/"RENDER.json")
        assert render["current_rgb_exact"] and action["frames_sha256"]==render["frames_sha256"]
        assert digest(folder/"VLM.npz")==action["vlm_vectors_sha256"]
        with np.load(folder/"VLM.npz") as v:
            hidden,plans,cost=zip(*(one_native(action,v,w) for w in ("slow","fast")))
        # A per-side track is built only from the one world's camera frames. Current front is pixel identical.
        track=read(TASK/"results/world-ssdlite/motion"/(cid+".json"))["worlds"]
        optical=read(TASK/"results/motion-flow-ssdlite"/(cid+".json"))["worlds"]
        perception,vision=zip(*(one_track(track[w]["track"],optical[w]) for w in ("slow","fast")))
        assert np.array_equal(perception[0],perception[1])
        with np.load(OUT/"single-world-flow"/(cid+".npz")) as f:
            assert f["source_frames"]==render["frames_sha256"]
            multi=f["features"].reshape(2,-1)
            mc=f["seconds"]
        ego=ego_features(c)
        ctrl=longitudinal_menu(np.r_[0.,0.,0.,ego[:2]],16)
        length=np.asarray([(ego[0]+.25*np.cumsum(u[:,0])).sum()*.25 for u in ctrl])
        native=[np.abs(length-p[-1]).argmin() for p in plans]
        obs=dict(id=cid,parent=parent,group=c["group"],fold=c["fold"],profile=profile,
                 static=np.r_[ego,perception[0]],plan=plans,hidden=hidden,vision=vision,multiflow=multi,
                 native=native,scores=labels[parent]["score"],contact=labels[parent]["contact"],
                 qwen_cost=cost,multi_cost=mc)
        rows.append(obs)
    data={key:np.asarray([v[key] for v in rows]) for key in rows[0]}
    return native_menu(data) if menu=="native" else data


def combine(a,b):
    return {k:np.concatenate((v,b[k])) for k,v in a.items()}


def worlds(data):
    n=len(data["id"])
    result={k:np.asarray(data[k],dtype=float).reshape(2*n,-1) for k in ("vision","multiflow","hidden","plan")}
    result["static"]=np.repeat(data["static"],2,axis=0)
    return result


def check_pairs(mixed):
    lookup={v:i for i,v in enumerate(mixed["id"])}
    for i,q in enumerate(mixed["profile"]=="endpoints"):
        if not q:continue
        j=lookup[mixed["parent"][i]]
        assert mixed["group"][i]==mixed["group"][j]
        assert np.array_equal(mixed["scores"][i],mixed["scores"][j])
        assert np.allclose(mixed["static"][i],mixed["static"][j])
