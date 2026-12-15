"""Measure the physical and single-frame safety consequences of removing issued-command memory."""
from pathlib import Path
import sys

import numpy as np

from pack_labels import atomic_json
from residual_panel import ROOT, read, sha

sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as native


OUT = ROOT/"evidence/resume-1204"


def inputs(cohort, directory, names):
    split,tokens,cases,_,sessions,_ = native.cohort(cohort,"v2.2")
    specs = native.native_rows(directory,names,split,"v2.2",tokens)
    seal = read(directory/"seal.json")
    by_name = {v["name"]:v for v in seal["policies"]}
    scores,poses,files = {},{},{}
    for s in specs:
        name=s["name"];p=by_name[name];path=Path(p["path"])
        if sha(path)!=p["predictions_sha256"]:
            raise ValueError("Frozen predictions differ from the native scoring receipt")
        scores[name]=native.load_scores(s,tokens,cases,native.score.V2_FIELDS,False).loc[tokens]
        with np.load(path) as pack:
            pos={t:i for i,t in enumerate(pack["token"])}
            if set(pos)!=set(tokens):raise ValueError("Partial trajectory stream")
            poses[name]=pack["poses"][[pos[t] for t in tokens]].astype(np.float64)
        samples=poses[name].shape[1]
        if abs(samples*p["interval"]-4)>1e-12 or samples not in (8,40):
            raise ValueError("Trajectory horizons or intervals differ")
        files[name]={"csv":s["sha256"],"predictions":p["predictions_sha256"]}
    return scores,poses,np.array([sessions[t] for t in tokens]),files


def quantiles(values):
    return dict(zip(("median","p90","p95"),np.quantile(values,[.5,.9,.95]).tolist(),strict=True))


def compare(scores,poses,sessions,arm,online):
    a,b=poses[arm],poses[online]
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Physical plan tensors are incompatible")
    raw_diff=(a!=b).any(axis=(1,2))
    stride=a.shape[1]//8
    offset=a[:,stride-1::stride,:2]-b[:,stride-1::stride,:2]
    meters=np.linalg.norm(offset,axis=2)
    max_m=meters.max(axis=1)
    np.testing.assert_allclose(max_m[~raw_diff],0,rtol=0,atol=0)
    partial={}
    fields=["no_at_fault_collisions","time_to_collision_within_bound"]
    ref=scores[online][fields].to_numpy()
    alt=scores[arm][fields].to_numpy()
    np.testing.assert_allclose(ref[~raw_diff],alt[~raw_diff],rtol=0,atol=1e-12)
    for key,reference,policy in (("NC",ref[:,0]==1,alt[:,0]==1),("TTC",ref[:,1]==1,alt[:,1]==1),
                                ("both",np.all(ref==1,axis=1),np.all(alt==1,axis=1))):
        partial[key]={"reference_both_or_component_passes":int(reference.sum()),
                      "reconstruction_introduced_deficit":int((reference&~policy).sum()),
                      "reconstruction_recovered_deficit":int((~reference&policy).sum())}
    indicator=(max_m>1).astype(float)
    estimate=native.contrasts([indicator[:,None]],[np.zeros((len(a),1))],sessions,["p"],10000,20261204)["p"]
    return {"reference":online,"arm":arm,"requests":len(a),"recordings":len(set(sessions)),
            "any_raw_command_difference":int(raw_diff.sum()),"native_sample_seconds":4/a.shape[1],
            "max_distance_over_common_eight_knots_counts":{str(t):int((max_m>t).sum()) for t in (.5,1.,2.)},
            "over_1m_rate":{"fraction":estimate["difference"],"recording_ci95":estimate["ci95"]},
            "among_raw_differences":{"four_second_max_m":quantiles(max_m[raw_diff]),
                                     "four_second_endpoint_m":quantiles(meters[raw_diff,-1])},
            "native_safety_transitions":partial,
            "native_epdms_delta_points":float((scores[arm]["score"]-scores[online]["score"]).mean()*100)}


def main():
    out={}
    jobs=[("spatial_confirmation","tune-confirmation",ROOT/"evidence/native/three-references-v1/TUNE-confirmation/v2.2",
           ["reconstructed-common","exact-base","actual-recurrent"]),
          ("spatial_navtest","navtest",ROOT/"evidence/native/three-references-v1/TEST/v2.2",
           ["reconstructed-common","exact-base","actual-recurrent"]),
          ("world4_navtest","navtest",OUT/"native-audit/world4scorer-score/evidence/native/world4scorer-public/v2.2",
           ["window-1","window-3","online"])]
    for key,cohort,directory,names in jobs:
        scores,poses,sessions,files=inputs(cohort,directory,names)
        out[key]={"hashes":files,
                  "comparisons":{name:compare(scores,poses,sessions,name,names[-1]) for name in names[:-1]}}
    atomic_json(OUT/"command-disagreement.json",{"status":"PASS","registration":sha(ROOT/"notes/command-disagreement-dec04.md"),
        "method":"common future knots at .5, 1.0, ..., 4.0 seconds; within-request ego frame",
        "points_are_submitted_commands":True,"comparison_is_offline":True,"experiments":out})
    for k,e in out.items():
        print(k,[(a,x["any_raw_command_difference"],x["max_distance_over_common_eight_knots_counts"],
               x["native_safety_transitions"]["both"]) for a,x in e["comparisons"].items()],flush=True)


if __name__=="__main__":
    main()
