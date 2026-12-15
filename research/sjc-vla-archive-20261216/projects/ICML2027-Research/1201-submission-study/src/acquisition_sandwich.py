"""Sandwich continuous-geometry certificate complexity between realizable and conservative finite families."""
from itertools import combinations
from pathlib import Path
import argparse
import json

import numpy as np

from acquisition import Model, independent_policy, replay
from acquisition_exact import minimum_certificate
from acquisition_dev import BOARDS, OLD, OUT, TASK, foreground, geometry, load, save


def center_foreground(paths, speeds):
    length = (geometry.LENGTH_EDGES[:-1]+geometry.LENGTH_EDGES[1:])/2
    width = (geometry.WIDTH_EDGES[:-1]+geometry.WIDTH_EDGES[1:])/2
    l,b = np.meshgrid(length/2,width/2,indexing="ij")
    states = []
    for v in speeds:
        stack=[]
        for path in paths:
            collision=geometry.contact_possible(path,v,l.ravel(),b.ravel(),0)
            stack.append(collision.ravel().astype(np.int8)*2-1)
        states.append(stack)
    center = np.stack(np.meshgrid(length,width,geometry.GAPS,indexing="ij"),axis=-1).reshape(-1,3)
    return np.asarray(states), center


def local_certificate(model,y):
    total=0
    truth=y.T@(1<<np.arange(model.worlds))
    for a,t in enumerate(truth):
        alternatives=np.flatnonzero(model.start().domains[a])
        other=alternatives[alternatives!=t]^t
        best=min(m.bit_count() for m in range(1<<model.worlds) if (other&m).all())
        total+=best
    return total


def calibrated_local(m, y, training):
    # Independent, no cross-action observations at deployment. Six Laplace-style
    # pseudo-observations from its own public marginal guarantee full support.
    agg=np.asarray(training).sum(axis=0)
    start=m.start()
    events=[]
    from acquisition import local_optimal
    for a in range(m.actions):
        prior=6*start.marginal[a]+agg[a]*start.domains[a]
        prior/=prior.sum()
        while True:
            _,w=local_optimal(prior,m.bits)
            if w is None:
                if not np.array_equal(m.bits[prior.argmax()],y[:,a]):
                    raise ValueError("missed bit")
                break
            bit=y[w,a]
            events.append([w,a,int(bit)])
            prior*=m.bits[:,w]==bit
            prior/=prior.sum()
    return events


def go(menu):
    same=menu!="confirm_qwen5"
    folder=OLD/"results"/("world-bit-transport" if same else "world-bit-confirm")
    binding=load(folder/"binding.json")
    cases=[load(p) for p in sorted((OUT/menu).glob("*.json"))]
    items=[]
    for c in cases:
        y=np.asarray(c["truth_from_archived_native_receipt"])
        row=next(r for r in binding["sample"] if r["id"]==c["id"])
        with np.load(OLD/c["public_input_path"]) as d:
            indices=row["dedup"][menu]["canonical"] if same else np.arange(y.shape[1])
            paths,speed=d["local_xy_yaw"][indices,1:],d["speed"]
        geometry.TIMES=np.arange(1,17)*.25
        outer=foreground(paths,speed)
        inner,centers=center_foreground(paths,speed)
        if np.any((outer!=0) & (outer!=inner)):
            raise ValueError("center SAT violates enclosing interval certificate")
        m=Model(inner,c["eligible"])
        outer_model=Model(outer,c["eligible"])
        words=y.T@(1<<np.arange(m.worlds))
        cert=minimum_certificate(m,y)
        for cut in cert.get("hitting_constraints",[]):
            wr=cut["rival"]
            i=wr["geometry_index"]
            wr["length_width_gap_m"]=centers[i].tolist()
            yp=np.asarray(wr["action_words"])
            fg=((inner[:,:,i]==1).T@(1<<np.arange(m.worlds)))
            if not ((yp==fg)|(yp==(1<<m.worlds)-1)).all():
                raise ValueError("rival did not correspond to an OR background vector")
            wr["background_bits_canonical"]=(yp!=fg).astype(int).tolist()
        partial = replay(outer_model,lambda w,a:bool(y[w,a]),"fixed",budget=y.shape[1])
        inner_state=m.start()
        for w,a,b in partial["events"]:
            inner_state=inner_state.observe(w,a,bool(b))[0]
        pairs=[]
        for a,w in np.argwhere(np.asarray(partial["labels"]).T<0):
            pair=[inner_state.witness(w,a,b) for b in (False,True)] if inner_state else [None,None]
            if all(pair):
                for wr in pair:
                    i=wr["geometry_index"]
                    fg=(inner[:,:,i]==1).T@(1<<np.arange(m.worlds))
                    wr["length_width_gap_m"]=centers[i].tolist()
                    wr["background_bits_canonical"]=(np.asarray(wr["action_words"])!=fg).astype(int).tolist()
            pairs.append({"cell":[int(w),int(a)],"coordinate_witnesses":pair})
        training=[]
        for other in cases:
            if c["group"]==other["group"]:
                continue
            other_words=np.asarray(other["truth_from_archived_native_receipt"]).T@(1<<np.arange(m.worlds))
            training.append(np.eye(1<<m.worlds,dtype=int)[other_words])
        loo=calibrated_local(outer_model,y,training)
        items.append({"id":c["id"],"group":c["group"],"inner":cert,"outer":c["min_certificate"]["minimum"],
                      "local_inner":local_certificate(m,y),"local_outer":local_certificate(outer_model,y),
                      "per_action_loo_empirical_events":loo,"partial_fixed_events":partial["events"],
                      "partial_witnesses":pairs})
    dest=TASK/"results/acquisition-sandwich"
    save(dest/(menu+".json"),items)
    summary={"cases":len(items),"outer":sum(i["outer"] for i in items),
        "inner":sum(i["inner"]["minimum"] for i in items),"local_outer":sum(i["local_outer"] for i in items),
        "local_inner":sum(i["local_inner"] for i in items),
        "loo_independent":sum(len(i["per_action_loo_empirical_events"]) for i in items),
        "exactly_sandwiched":sum(i["outer"]==i["inner"]["minimum"] for i in items),
        "ambiguous_at_midpoint":sum(len(i["partial_witnesses"]) for i in items),
        "center_witness_pairs":sum(all(r["coordinate_witnesses"]) for i in items for r in i["partial_witnesses"])}
    save(dest/(menu+"-summary.json"),summary)
    print(menu,summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("menu",choices=BOARDS)
    go(parser.parse_args().menu)
