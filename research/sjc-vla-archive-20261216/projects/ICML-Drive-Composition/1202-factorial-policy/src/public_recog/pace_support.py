"""Audit polyline support, endpoint conservation, and sparse-chord shortening in pure pace swaps."""
import argparse
from pathlib import Path
import numpy as np

import infer
from frontend_sensitivity import plans
import sys
sys.path.insert(0,str(infer.ROOT/"src"))
from operators import compose

def length(plan):
    return np.linalg.norm(np.diff(np.vstack((np.zeros(2),plan[:,:2])),axis=0),axis=1).sum()

def audit(inference,output,per_token=False):
    by_token={}
    results={"aab":[],"bba":[]}
    zero={k:0 for k in results}
    overs={k:[] for k in results}
    endpoints={k:[] for k in results}
    for token,row in plans(inference).items():
        by_token[token]={}
        a,b=(np.asarray(row[key],dtype=float) for key in ("il","rl"))
        for name,g,donor in (("aab",a,b),("bba",b,a)):
            target=length(g)
            ds=np.linalg.norm(np.diff(np.vstack([np.zeros(2),donor[:,:2]]),axis=0),axis=1)
            total=ds.sum()
            if total<=1e-10:
                zero[name]+=1
                steps=np.full(len(g),target/len(g))
            else:
                steps=ds*(target/total)
            graft=compose(g,donor,distance=target)
            over=float(np.cumsum(steps).max()-target)
            endpoints[name].append(float(np.linalg.norm(graft[-1,:2]-g[-1,:2])))
            overs[name].append(max(0,over))
            results[name].append(float(target-length(graft)))
            by_token[token][name]=results[name][-1]
    values={}
    for key,lost in results.items():
        lost=np.asarray(lost)
        if max(overs[key])>1e-9 or max(endpoints[key])>1e-9 or lost.min()<-1e-9:
            raise ValueError("Geometric invariants failed")
        values[key]=dict(frames=len(lost),zero_donor_length=zero[key],maximum_endpoint_error_m=max(endpoints[key]),
                         maximum_overshoot_m=max(overs[key]),mean_sparse_chord_shortening_m=float(lost.mean()),
                         sparse_chord_shortening_quantiles_m=dict(zip(("p50","p90","p95","p99","max"),
                                                                       np.quantile(lost,(.5,.9,.95,.99,1)).tolist())))
    infer.write(output,dict(status="accepted",source_protocol_sha256=infer.filehash(inference/"protocol.json"),
                            note="Positive shortening compares lengths of the sparse submitted chords; all sampled points stay on the receiving native polyline.",arms=values))

    return by_token if per_token else None

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inference",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    audit(a.inference,a.output)
