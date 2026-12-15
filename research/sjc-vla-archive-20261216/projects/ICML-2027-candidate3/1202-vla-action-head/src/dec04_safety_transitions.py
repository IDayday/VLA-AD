"""Count measured safety recoveries and introduced deficits over the entire paired population."""
import sys
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,sha
from credit_inertia_select import NC,TTC
sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as pn


def summarize(a,b):
    result={}
    for key in ("NC","TTC","either"):
        if key=="either":
            before=(b[:,0]<1)|(b[:,1]<1);after=(a[:,0]<1)|(a[:,1]<1)
        else:
            j=("NC","TTC").index(key)
            before=b[:,j]<1;after=a[:,j]<1
        result[key]={"base_deficit":int(before.sum()),"base_pass":int((~before).sum()),
                     "recovered":int((before&~after).sum()),"introduced":int((~before&after).sum()),
                     "persisting":int((before&after).sum()),"always_pass":int((~before&~after).sum())}
    jointly=(b==1).all(1)
    result["among_base_passing_both"]={"count":int(jointly.sum()),"NC_introduced":int((a[jointly,0]<1).sum()),
                    "TTC_introduced":int((a[jointly,1]<1).sum()),"both_introduced":int((a[jointly]<1).all(1).sum())}
    return result


def main():
    out={};sources={}
    for split,cohort in (("TEST","navtest"),("TUNE-confirmation","tune-confirmation")):
        ds,tok,cases,_,_,_=pn.cohort(cohort,"v2.2")
        for study,names in (("credit_inertia-formal",["base","history-ctra","history-previous-vla","online-memory"]),
                            ("metric-first-history-v1",["base","request-constrained","request-metric-first","online-constrained","online-metric-first"])):
            directory=ROOT/"evidence/native"/study/split/"v2.2"
            refs=pn.native_rows(directory,names,ds,"v2.2",tok)
            values={r["name"]:pn.load_scores(r,tok,cases,pn.score.V2_FIELDS,False).loc[tok,[NC,TTC]].to_numpy() for r in refs}
            out.setdefault(split,{})[study]={name:summarize(values[name],values["base"]) for name in names[1:]}
            path=directory/"summary.json";sources[str(path.relative_to(ROOT))]=sha(path)
            if split=="TEST" and study=="credit_inertia-formal" and out[split][study]["history-previous-vla"]["either"]["base_deficit"]!=248:
                raise ValueError("Different population from the cited braking analysis")
    atomic_json(ROOT/"evidence/resume-1204/safety-transitions.json",{"status":"PASS","rule":"deficit whenever native NC or TTC is below 1",
                "sources":sources,"populations":out,"scope":"row-level native events, multiple requests can involve the same traffic interaction"})
    print(out["TEST"]["credit_inertia-formal"]["history-previous-vla"],flush=True)


if __name__=="__main__":
    main()
