"""Exact accounting of frozen two-stage ePDMS differences on the same NavHard branches."""
import sys
import numpy as np
from navhard_recording_clusters import parents
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as pn

DEST=ROOT/"evidence/resume-1204"
HOME=ROOT/"evidence/native/augmented-memory-full-v1/NAVHARD/v2.2"


def unpack(frame,mapping):
    bundles=[]
    for (orig,previous),pairs in mapping.items():
        left,right=zip(*pairs,strict=True)
        result=[]
        for first,kids in ((orig,left),(previous,right)):
            child=frame.loc[list(kids)]
            w=child["weight"].to_numpy(float)
            if (w<0).any() or w.sum()<=0:
                raise ValueError("Invalid native branch weights")
            result.append((float(frame.loc[first,"score"]),w/w.sum(),child["score"].to_numpy(float)))
        bundles.append(result)
    return bundles


def factor(a,b):
    results=[]
    for pair_a,pair_b in zip(a,b,strict=True):
        rows=[]
        for (p,x,u),(q,y,v) in zip(pair_a,pair_b,strict=True):
            ua=x@u;vb=y@v
            first=(p-q)*(ua+vb)/2
            second=(p+q)*((x+y)@(u-v))/4
            weights=(p+q)*((x-y)@(u+v))/4
            measured=p*ua-q*vb
            if abs(first+second+weights-measured)>2e-12:
                raise ValueError("Branch-level score identity does not close")
            rows.append([measured,first,second,weights])
        results.append(np.mean(rows,axis=0))
    return np.stack(results)


def paired(y,labels):
    groups,index=np.unique(labels,return_inverse=True)
    sample=np.random.default_rng(20261204).integers(len(groups),size=(6000,len(groups)))
    totals=np.bincount(index,minlength=len(groups))[sample].sum(1)
    metrics={}
    for j,key in enumerate(("score","first_stage","second_stage_outcomes","second_stage_weights")):
        total=np.bincount(index,weights=y[:,j],minlength=len(groups))
        boot=total[sample].sum(1)/totals
        metrics[key]={"points":float(100*y[:,j].mean()),"ci95":(100*np.quantile(boot,[.025,.975])).tolist()}
    return metrics


def main():
    check=DEST/"augmented-history-audit.json"
    if read(check)["status"]!="PASS":raise ValueError("Unverified training and native scores")
    ds,tok,cases,mapping,_,_=pn.cohort("navhard","v2.2")
    rows=parents()[4];clusters=[r["session"] for r in rows]
    expected=read(check)["results"]["NAVHARD"]["v2.2"]["scores"]
    refs=pn.native_rows(HOME,list(expected),ds,"v2.2",tok)
    data={};native={}
    for ref in refs:
        name=ref["name"]
        frame=pn.load_scores(ref,tok,cases,pn.score.V2_FIELDS,True)
        data[name]=unpack(frame,mapping)
        native[name]=pn.groups(frame,mapping,["score"])[:,0]
        np.testing.assert_allclose(native[name].mean(),expected[name],atol=2e-13,rtol=0)
    pairs=[]
    for mode in ("none","request","online"):
        arm="am-joint-synthetic_both-"+mode
        pairs.extend((arm,"am-"+other+"-"+mode) for other in ("base","joint-extra_real","noec-synthetic_both"))
    for method in ("base","joint-synthetic_both"):
        pairs.extend(("am-"+method+"-"+mode,"am-"+method+"-none") for mode in ("request","online"))
    contrasts={}
    for arm,control in pairs:
        y=factor(data[arm],data[control])
        np.testing.assert_allclose(y[:,0],native[arm]-native[control],atol=2e-13,rtol=0)
        contrasts[arm+"__"+control]={"recording":paired(y,clusters),"official_group":paired(y,np.arange(len(mapping)))}
    interactions={}
    for mode in ("request","online"):
        original=factor(data["am-base-"+mode],data["am-base-none"])
        amended=factor(data["am-joint-synthetic_both-"+mode],data["am-joint-synthetic_both-none"])
        interactions[mode]={"recording":paired(amended-original,clusters),"official_group":paired(amended-original,np.arange(len(mapping)))}
    doc={"status":"PASS","run_type":"post hoc exact decomposition","rows":len(tok),"groups":len(mapping),"recordings":len(set(clusters)),
         "sources":{str(p.relative_to(ROOT)):sha(p) for p in (HOME/"summary.json",check,ROOT/"notes/navhard-augmentation-components-dec04.md")},
         "paired":contrasts,"augmentation_times_memory":interactions,"scale":"benchmark points"}
    atomic_json(DEST/"navhard-augmentation-components.json",doc)
    for key in ("am-joint-synthetic_both-request__am-base-request","am-joint-synthetic_both-online__am-base-online"):
        print(key,{k:round(v["points"],3) for k,v in contrasts[key]["recording"].items()},flush=True)


if __name__=="__main__":
    main()
