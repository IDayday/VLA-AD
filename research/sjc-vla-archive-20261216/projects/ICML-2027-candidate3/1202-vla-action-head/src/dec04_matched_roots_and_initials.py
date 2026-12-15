"""Post-review diagnostics of invisible resets and feasible initial commands, with frozen submissions."""
from pathlib import Path
import sys
import numpy as np
from lazy_inertia import possible
from navhard_recording_clusters import parents
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as pn

OUT=ROOT/"evidence/resume-1204"


def world4():
    base=ROOT/"cache/world4scorer-public/full";proof=read(OUT/"native-audit/world4scorer-mechanism-verified.json")
    for p,val in proof["mechanism_sources"].items():
        if sha(ROOT/p)!=val:raise ValueError("Frozen mechanism audit changed")
    with np.load(base/"requests.npz") as e,np.load(base/"mechanism/audited-chains.npz") as z,np.load(base/"predictions/routing.npz") as route:
        tokens=e["token"];score=e["base"];action=e["chosen"]
        pos={t:i for i,t in enumerate(tokens)};names=route["names"].tolist()
        actual=route["action_id"][:,names.index("online")]
        current=route["action_id"][:,names.index("base")]
        certified=z["certified_transition"]
        ids=[pos[t] for t in z["token"]];maps=z["local_F"]
        np.testing.assert_array_equal(tokens,route["token"])
        initial=score[ids,0]
        for i,v in enumerate(score[:,3]):
            if actual[i] not in possible(v,1.)[1]:
                raise ValueError("Attainable online action was removed by the score bound")
        rows=[]
        for i,values in enumerate(initial):
            leader,rule=possible(values,1.)
            if leader!=action[ids[i],0]:raise ValueError("Current request and initial menu disagree")
            a=np.arange(64);b=rule.copy();counts=[];original=[]
            for transition in maps[i]:
                a=np.unique(transition[a]);b=np.unique(transition[b])
                if not set(b).issubset(a):raise ValueError("Bound enlarged the initial uncertainty")
                counts.append(len(b));original.append(len(a))
            j=ids[i]
            if certified[i] and actual[j] not in b:raise ValueError("Actual prior was excluded on a matched window")
            rows.append((len(rule),counts,original,len(b)==1 and b[0]!=current[j]))
        groups={}
        for name,mask in (("all_comparisons_exact",certified),("all_three_edges",np.ones(len(rows),bool))):
            chosen=[r for r,ok in zip(rows,mask,strict=True) if ok]
            sz=np.array([r[0] for r in chosen]);a=np.array([r[2] for r in chosen]);b=np.array([r[1] for r in chosen])
            groups[name]={"windows":len(chosen),"initial_size_median":float(np.median(sz)),"initial_size_mean":float(sz.mean()),
                          "initial_size_range":[int(sz.min()),int(sz.max())],"original_singletons":(a==1).sum(0).tolist(),
                          "bounded_singletons":(b==1).sum(0).tolist(),"new_three_step_singletons":int(((b[:,2]==1)&(a[:,2]>1)).sum()),
                          "bounded_singleton_nonbase":sum(bool(r[3]) for r in chosen)}
    return {"status":"PASS","source":sha(OUT/"native-audit/world4scorer-mechanism-verified.json"),
            "all_actual_online_choices_inside_current_score_bound":len(tokens),"results":groups}


def root_rows(scope,cohort):
    native=ROOT/"evidence/native/three-references-v1"/scope/"v2.2"
    frozen=ROOT/"results/three-references-v1"/scope/"summary.json"
    scheduling=ROOT/"cache/agentinput-memory-edges-v1"/scope
    if sha(scheduling/"table.npz")!=read(scheduling/"PASS.json")["digest"]:raise ValueError("Changed branch graph")
    ds,tok,cases,mapping,session,_=pn.cohort(cohort,"v2.2")
    fields=pn.score.V2_FIELDS
    names=["base","reconstructed-all","reconstructed-common","exact-base","actual-recurrent"]
    spec=pn.native_rows(native,names,ds,"v2.2",tok)
    with np.load(scheduling/"table.npz") as z:
        all_token=z["token"]
        edges=z["edges"]
        successors=set(all_token[edges[:,1]].tolist())
    root=np.array([t not in successors for t in tok])
    if int(root.sum())!=read(frozen)["root_count"]:raise ValueError("Root indicator differs")
    frames={s["name"]:pn.load_scores(s,tok,cases,fields,mapping is not None).loc[tok] for s in spec}
    a=frames["reconstructed-all"];b=frames["reconstructed-common"]
    def primary(df):
        return df["score"].to_numpy() if mapping is None else pn.groups(df,mapping,["score"])[:,0]
    before=primary(a);after=primary(b)
    if mapping is None:
        root_delta=(after-before)*root
        edge_delta=(after-before)*~root
        units=[session[t] for t in tok]
    else:
        # The hybrids substitute already scored row records including their
        # native weights. They are an accounting device, not rollout policies.
        mr=a.copy();me=a.copy()
        mr.loc[root,["score","weight"]]=b.loc[root,["score","weight"]]
        me.loc[~root,["score","weight"]]=b.loc[~root,["score","weight"]]
        root_delta=(primary(mr)-before+after-primary(me))/2
        edge_delta=(primary(me)-before+after-primary(mr))/2
        units=[d["session"] for d in parents()[4]]
    np.testing.assert_allclose(root_delta+edge_delta,after-before,atol=2e-13,rtol=0)
    y=np.stack((after-before,root_delta,edge_delta),axis=1)
    effect=pn.contrasts([y],[np.zeros_like(y)],units,["sum","roots","edges"],10000,20261204)
    values={k:float(primary(d).mean()) for k,d in frames.items()}
    for k,v in values.items():np.testing.assert_allclose(v,read(frozen)["results"]["v2.2"]["individual_scores"][k],atol=2e-13,rtol=0)
    def predictions(name):
        d=next(s for s in read(native/"seal.json")["policies"] if s["name"]==name)
        if sha(Path(d["path"]))!=d["predictions_sha256"]:raise ValueError("Changed policy array")
        with np.load(d["path"]) as z:
            index={t:i for i,t in enumerate(z["token"])}
            return z["poses"][[index[t] for t in tok]]
    different=(predictions("reconstructed-all")!=predictions("reconstructed-common")).any(axis=(1,2))
    return {"rows":len(tok),"roots":int(root.sum()),"edges":int((~root).sum()),"groups":len(mapping) if mapping else None,
            "recordings":len(set(units)),"scores":values,"common_root_minus_unflagged":effect,
            "physical_changes_on_root_rows":int(different[root].sum()),"physical_changes_on_edge_rows":int(different[~root].sum()),
            "source":sha(frozen)}


if __name__=="__main__":
    capture={"status":"PASS","scope":"post-review descriptive analysis of already frozen outputs","world4":world4(),
             "matched_roots":{s:root_rows(s,c) for s,c in (("TUNE-confirmation","tune-confirmation"),("TEST","navtest"),("NAVHARD","navhard"))}}
    atomic_json(OUT/"score-bounded-initials-and-roots.json",capture)
    print(capture["world4"]["results"],flush=True)
