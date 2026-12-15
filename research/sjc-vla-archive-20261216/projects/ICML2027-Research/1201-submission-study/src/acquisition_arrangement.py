"""Conservative exact gap-axis partition for the axis-aligned scripted actor.

The unknown initial gap is continuous. For fixed size bounds and ego motion
each time step gives a closed gap interval (intersection of four SAT slabs).
Union across time and sweep *joint* endpoints, retaining singleton atoms.
"""
from time import perf_counter
from pathlib import Path
import argparse
import numpy as np

from acquisition import Model, independent_policy, replay
from acquisition_exact import minimum_certificate
from acquisition_dev import BOARDS, OLD, OUT, TASK, geometry, load, save
from acquisition_sandwich import local_certificate, calibrated_local


def merged(low,high,valid,extent):
    left,right=extent
    pairs=sorted((max(lo,left),min(hi,right)) for lo,hi in zip(low[valid],high[valid])
                 if lo<=right and hi>=left)
    union=[]
    for lo,hi in pairs:
        if union and lo<=union[-1][1]:
            union[-1][1]=max(union[-1][1],hi)
        else:
            union.append([lo,hi])
    return np.asarray(union,float).reshape(-1,2)


def membership(union,points):
    if not len(union):
        return np.zeros(len(points),bool)
    idx=union[:,0].searchsorted(points,side="right")-1
    return (idx>=0)&(points<=union[idx,1])


def arrange(paths,speeds,divisions=(14,8),tolerance=.001):
    paths,speeds=np.asarray(paths),np.asarray(speeds)
    le=np.linspace(1,15,divisions[0]+1)
    we=np.linspace(.5,4.5,divisions[1]+1)
    extent=(0.,100.)
    shape=(len(speeds),len(paths))
    points_by_kind=[]
    for bl,bw,tol in [(le[:-1],we[:-1],-tolerance),(le[1:],we[1:],tolerance),
                       ((le[:-1]+le[1:])/2,(we[:-1]+we[1:])/2,-tolerance),
                       ((le[:-1]+le[1:])/2,(we[:-1]+we[1:])/2,tolerance)]:
        l,b=np.meshgrid(bl/2,bw/2,indexing="ij")
        intervals=[geometry.projection_intervals(path,v,l.ravel(),b.ravel(),tol)
                   for v in speeds for path in paths]
        points_by_kind.append(intervals)
    outer,inner,weights,coords=[],[],[],[]
    for i in range((len(le)-1)*(len(we)-1)):
        unions=[[merged(low[:,i],high[:,i],ok[:,i],extent) for low,high,ok in kind]
                for kind in points_by_kind]
        edges=np.unique(np.concatenate([np.asarray(extent)]+[u.ravel() for kind in unions for u in kind]))
        mids=(edges[1:]+edges[:-1])/2
        # The endpoint atom is required in the support even though it has zero
        # Lebesgue measure. Its tiny planning-only mass never issues a label.
        points=np.concatenate([mids,edges])
        atom_weights=np.concatenate([np.diff(edges),np.full(len(edges),1e-12)])
        mask=np.asarray([[membership(u,points) for u in kind] for kind in unions])
        must,may,center_must,center_may=mask
        if np.any(must & ~may) or np.any(must & ~center_must) or np.any(center_may & ~may):
            raise AssertionError("invalid enclosure")
        outer.append(np.where(must,1,np.where(may,0,-1)).astype(np.int8))
        certain=np.all(center_must==center_may,axis=0)
        inner.append((center_must[:,certain]*2-1).astype(np.int8))
        li,wi=divmod(i,len(we)-1)
        coords.extend(([float((le[li]+le[li+1])/2),float((we[wi]+we[wi+1])/2),float(g)]
                       for g in points[certain]))
        weights.extend(atom_weights*(le[li+1]-le[li])*(we[wi+1]-we[wi]))
    return (np.concatenate(outer,axis=1).reshape(*shape,-1),np.asarray(weights),
            np.concatenate(inner,axis=1).reshape(*shape,-1),np.asarray(coords))


def run(menu):
    folder=OLD/"results"/("world-bit-confirm" if menu=="confirm_qwen5" else "world-bit-transport")
    bind=load(folder/"binding.json")
    cases=[load(p) for p in sorted((OUT/menu).glob("*.json"))]
    out=TASK/"results/acquisition-arrangement"/menu
    for c in cases:
        y=np.asarray(c["truth_from_archived_native_receipt"])
        row=next(r for r in bind["sample"] if r["id"]==c["id"])
        with np.load(OLD/c["public_input_path"]) as d:
            indices=np.arange(y.shape[1]) if menu=="confirm_qwen5" else row["dedup"][menu]["canonical"]
            paths,speeds=d["local_xy_yaw"][indices,1:],d["speed"]
        geometry.TIMES=np.arange(1,17)*.25
        start=perf_counter()
        g,weights,fg,coords=arrange(paths,speeds)
        m,inner=Model(g,c["eligible"],weights),Model(fg,c["eligible"])
        seconds=perf_counter()-start
        cert,lower=minimum_certificate(m,y),minimum_certificate(inner,y)
        for witness in lower["hitting_constraints"]:
            rival=witness["rival"]
            idx=rival["geometry_index"]
            rival["length_width_gap_m"]=coords[idx].tolist()
            words=(fg[:,:,idx]>0).T@(1<<np.arange(m.worlds))
            rival["background_bits_canonical"]=(words!=rival["action_words"]).astype(int).tolist()
        oracle=lambda w,a:bool(y[w,a])
        results={}
        for alg in ("fixed","lookahead","ec2","gbs","independent_bayes"):
            result=independent_policy(m,oracle) if alg=="independent_bayes" else replay(m,oracle,alg)
            if not np.array_equal(result["labels"],y):
                raise ValueError("wrong bit in development replay")
            results[alg]=len(result["events"])
        local_fixed=0
        for a in range(m.actions):
            result=replay(Model(g[:,a:a+1],weights=weights),lambda w,unused:oracle(w,a),"fixed")
            if not np.array_equal(result["labels"],y[:,a:a+1]):
                raise ValueError("local fixed mismatch")
            local_fixed+=len(result["events"])
        training=[np.eye(1<<m.worlds,dtype=int)[np.asarray(d["truth_from_archived_native_receipt"]).T@
                  (1<<np.arange(m.worlds))] for d in cases if d["group"]!=c["group"]]
        results["independent_empirical"]=len(calibrated_local(m,y,training))
        results["independent_fixed"]=local_fixed
        data={"menu":menu,"id":c["id"],"group":c["group"],"shape":list(y.shape),
              "seconds_geometry_and_model":seconds,"outer_signatures":len(m.weights),
              "inner_signatures":len(inner.weights),"outer_atoms":len(weights),"inner_points":len(coords),
              "exact_upper":cert,"exact_lower":lower,"local_upper":local_certificate(m,y),
              "local_lower":local_certificate(inner,y),"calls":results}
        save(out/(c["id"]+".json"),data)
        print(c["id"],cert["minimum"],lower["minimum"],results,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("menu",choices=BOARDS)
    run(parser.parse_args().menu)
