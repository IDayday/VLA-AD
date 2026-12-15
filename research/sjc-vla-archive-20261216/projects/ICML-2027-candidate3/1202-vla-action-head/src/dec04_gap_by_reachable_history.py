"""Allocate the matched-reference native score differences to strata of attainable start histories."""
import sys
import numpy as np

from dec04_interrupted_memory import DEST,chains
from dec04_reachable_starts import OUT
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as pn


def calculate(panel,scope):
    dataset,tok,cases,_,session,_=pn.cohort(scope,"v2.2")
    directory=ROOT/"evidence/native/three-references-v1"/panel/"v2.2"
    arms=["base","reconstructed-common","exact-base","actual-recurrent"]
    frames={d["name"]:pn.load_scores(d,tok,cases,pn.score.V2_FIELDS,False).loc[tok]
            for d in pn.native_rows(directory,arms,dataset,"v2.2",tok)}
    with np.load(DEST/panel/"support.npz") as s:
        edges=s["edges"];seq=s["token"]
        eligible={seq[edges[e,1]] for _,route in chains(len(seq),edges) for e in route[2:]}
    file=OUT/("VLA-"+panel+"-01-witnesses.json")
    ambiguous={d["target"] for d in read(file)}
    if not ambiguous<=eligible:raise ValueError("Ambiguous starts require all four observed ticks")
    groups={"short_history":set(tok)-eligible,"eligible_agree":eligible-ambiguous,"eligible_ambiguous":ambiguous}
    cats=list(groups)
    keys,clusters=np.unique([session[t] for t in tok],return_inverse=True)
    counts=np.bincount(clusters);indices=np.random.default_rng(20261204).integers(len(keys),size=(10000,len(keys)))
    total=counts[indices].sum(axis=1)
    cs=[("full_gap","actual-recurrent","reconstructed-common"),("missing_decision","actual-recurrent","exact-base"),
        ("missing_observation","exact-base","reconstructed-common")]
    scores={a:f["score"].to_numpy() for a,f in frames.items()}
    actions={a:f["action_id"].to_numpy() for a,f in frames.items()}
    results={}
    for name,a,b in cs:
        delta=scores[a]-scores[b]
        parts={};all_contrib=[]
        for k in cats:
            flag=np.array([t in groups[k] for t in tok]);n=int(flag.sum())
            sums=np.bincount(clusters,weights=delta*flag,minlength=len(keys))
            sample=100*sums[indices].sum(axis=1)/total
            mass=100*float(delta[flag].sum()/len(tok));all_contrib.append(sample)
            parts[k]={"requests":n,"recordings":int(len(set(clusters[flag]))),
                      "mean_points_within_stratum":100*float(np.mean(delta[flag])),
                      "points_contributed_to_all":mass,"recording_ci95_points_contributed":np.quantile(sample,[.025,.975]).tolist(),
                      "different_current_commands":int((actions[a][flag]!=actions[b][flag]).sum()),
                      "score_diff_with_same_current":int(((actions[a][flag]==actions[b][flag]) & (np.abs(delta[flag])>1e-12)).sum())}
        np.testing.assert_allclose(sum(x["points_contributed_to_all"] for x in parts.values()),100*delta.mean(),rtol=0,atol=2e-13)
        sums=np.bincount(clusters,weights=delta)
        np.testing.assert_allclose(np.sum(all_contrib,axis=0),100*sums[indices].sum(1)/total,rtol=0,atol=2e-12)
        results[name]={"whole_population_points":100*float(delta.mean()),"strata":parts}
    return {"population":len(tok),"native":sha(directory/"summary.json"),"witnesses":sha(file),"outcomes":results}


if __name__=="__main__":
    panels={k:calculate(k,p) for k,p in (("TEST","navtest"),("TUNE-confirmation","tune-confirmation"))}
    out={"status":"PASS","post_review":True,"beta":.01,"panels":panels,
         "scope":"Accounting on the recorded scheduler and model, not a lower bound on achievable driving return"}
    atomic_json(OUT/"gap-by-history.json",out)
    for k,s in panels.items():
        for c,r in s["outcomes"].items():print(k,c,[(n,round(q["points_contributed_to_all"],6),q["different_current_commands"]) for n,q in r["strata"].items()],flush=True)
