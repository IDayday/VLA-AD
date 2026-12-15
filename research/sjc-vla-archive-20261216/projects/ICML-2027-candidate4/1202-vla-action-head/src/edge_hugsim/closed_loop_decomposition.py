"""Describe how route completion and episode quality enter the observed strict HD difference."""
import json
from pathlib import Path
import numpy as np
from proposal_aggregate import METRICS,REFERENCE,ROOT,case_rows,episode,read,sha


def main():
    source=ROOT/"native-soft-mix-native-paired.json"
    prior=read(source);protocol=read(REFERENCE/"protocol.json")
    if (prior["scenes"],prior["reconstructions"],prior["controller"])!=(436,81,protocol["controller"]):
        raise ValueError("Need the complete strict calibrated zero-shot cohort")
    roster=case_rows(protocol);arms=("expert","bc","winner","native-soft-mix");values={a:[] for a in arms}
    for case in roster:
        fingerprints=[]
        for arm in arms:
            state,measured=episode(REFERENCE if arm in ("expert","bc") else ROOT/arm,arm,case)
            fingerprints.append(state);values[arm].append(measured)
        if any(x!=fingerprints[0] for x in fingerprints[1:]):raise ValueError("Different initial observations")
    decoded={k:np.asarray(v)[:,[METRICS.index(i) for i in ("hdscore","pdms","rc")]] for k,v in values.items()}
    for k,(hd,p,r) in ((k,data.T) for k,data in decoded.items()):
        if not np.allclose(hd,p*r,atol=2e-7,rtol=0) or abs(100*hd.mean()-prior["mean_points"][k]["hdscore"])>1e-6:
            raise ValueError(f"Native product or official mean differs for {k}")
    unique,ix,cnt=np.unique([c["reconstruction"] for c in roster],return_inverse=True,return_counts=True)
    draws=np.random.default_rng(271066).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=10000)
    compar={}
    for candidate,ref in (("winner","expert"),("native-soft-mix","expert"),("native-soft-mix","bc"),("native-soft-mix","winner")):
        h1,p1,c1=decoded[candidate].T;h0,p0,c0=decoded[ref].T
        measure={"quality":100*(p1-p0)*(c1+c0)/2,"route":100*(c1-c0)*(p1+p0)/2,"observed":100*(h1-h0)}
        if not np.allclose(measure["quality"]+measure["route"],measure["observed"],atol=3e-5,rtol=0):raise ValueError("Exact per-episode decomposition failed")
        compar[candidate+" minus "+ref]={k:{"mean_hd_points":float(x.mean()),"interval95":np.quantile((draws@np.bincount(ix,weights=x))/(draws@cnt),[.025,.975]).tolist()} for k,x in measure.items()}
    result={"source":sha(source),"scenarios":len(roster),"reconstructions":len(unique),"scope":"Symmetric descriptive decomposition of observed HD=PDMS*RC on paired live rollouts",
            "measurements":compar};out=ROOT/"quality-and-route-contributions.json";out.write_text(json.dumps(result,indent=2)+"\n")
    print(compar["native-soft-mix minus expert"],flush=True)


if __name__=="__main__":main()
