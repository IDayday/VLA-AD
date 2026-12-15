"""Official single-submission scoring and preregistered selection for the independent head."""

import argparse
import subprocess
import sys

import numpy as np

from controller_results import bootstrap
from cotrain_history import DEV, HOME, METHODS, NAMES, SIZES, TASK, contract, population
from cotrain_history_policy import name
from credit_inertia import GRID, identity, publish, read
from credit_inertia_formal_data import CONFIRM
from credit_inertia_select import no_ec


NATIVE = TASK/"evidence/native/cotrain-history-v1"


def native_scope(scope,workers,shards):
    root=HOME/scope
    proof=read(root/"POLICY-PASS.json")
    if (proof["status"],proof["contract"],proof["predictions_sha256"])!=(
            "PASS",contract(scope),identity(root/"POLICIES.json")):
        raise ValueError("Candidate history scores require completely frozen predictions")
    split=scope.split("-")[0]
    panel={"TRAIN-fixture":root/"panel.json","TUNE-dev":DEV,"TUNE-confirmation":CONFIRM}.get(scope)
    versions=["v2.2"] if split=="NAVHARD" else ["v1.1","v2.2"]
    dest=NATIVE/scope
    args=[sys.executable,"-B","-u",str(TASK/"src/eval_run.py"),"--split",split,
          "--predictions",str(root/"POLICIES.json"),"--out",str(dest),
          "--shards",str(shards),"--workers",str(workers),"--versions",*versions]
    if panel is not None:
        args+=["--panel",str(panel)]
    subprocess.run(args,check=True)
    actual=read(dest/"PASS.json")
    expected={v:{"tokens":SIZES[scope],"policies":proof["singletons"]} for v in versions}
    if (actual["status"],actual["versions"])!=("PASS",expected):
        raise ValueError("Native coverage did not include each registered singleton")
    verified_groups=None
    if split=="NAVHARD":
        native=read(dest/"v2.2/summary.json")
        if set(native["policies"])!=set(proof["names"]) or any(
                state["mapping_groups"]!=225 for state in native["policies"].values()):
            raise ValueError("Incomplete responsive two-stage NavHard aggregation")
        verified_groups=225
    publish(root/"COVERAGE.json",{"status":"PASS","scope":scope,"contract":contract(scope),
            "predictions_sha256":proof["predictions_sha256"],"native_receipt_sha256":identity(dest/"PASS.json"),
            "versions":expected,"groups":verified_groups,
            "only_coverage_exposed":scope in ("TUNE-confirmation","TEST","NAVHARD")})


def summarize(scope):
    if scope not in ("TRAIN-fixture","TUNE-dev"):
        raise ValueError("Only development or the four-request verification may read outcomes")
    sys.path.insert(0,str(TASK/"src/native"))
    import score
    from paired_native import load_scores,native_rows

    root=HOME/scope
    proof=read(root/"COVERAGE.json")
    if (proof["status"],proof["contract"],proof["native_receipt_sha256"])!=(
            "PASS",contract(scope),identity(NATIVE/scope/"PASS.json")):
        raise ValueError("Original singletons have no accepted score coverage")
    frozen=read(root/"POLICY-PASS.json")
    ids=frozen["names"]
    rows=population(scope)
    tokens=[r["token"] for r in rows]
    sessions=np.array([r["session"] for r in rows])
    tables={}
    for v in ("v1.1","v2.2"):
        fields=score.V1_FIELDS if v=="v1.1" else score.V2_FIELDS
        refs=native_rows(NATIVE/scope/v,ids,scope.split("-")[0],v,tokens)
        tables[v]={ref["name"]:load_scores(ref,tokens,tokens,fields,False).loc[tokens,list(fields)] for ref in refs}
    metrics={policy:np.stack((tables["v1.1"][policy]["score"].to_numpy(),
                              tables["v2.2"][policy]["score"].to_numpy(),no_ec(tables["v2.2"][policy]),
                              tables["v2.2"][policy]["two_frame_extended_comfort"].to_numpy()),axis=-1)
             for policy in ids}
    names=("pdms","epdms","no_ec","ec")
    mean={k:dict(zip(names,value.mean(0).tolist(),strict=True)) for k,value in metrics.items()}
    results={}
    wide={}
    promoted=[]
    for h,head in enumerate(NAMES):
        base=name(h,"base",0.)
        reference=mean[base]
        results[head]={}
        wide[head]={"base":{k:100*v for k,v in reference.items()}}
        for mode in METHODS:
            candidates=[(b,name(h,mode,b) if b else base) for b in GRID]
            sorted_candidates=sorted(candidates,key=lambda x:(-mean[x[1]]["epdms"],x[0]))
            admissible=[(b,k) for b,k in sorted_candidates
                        if mean[k]["pdms"]>=reference["pdms"]-.001 and mean[k]["no_ec"]>=reference["no_ec"]-.001]
            candidates_report={}
            for b,key in candidates:
                diff=(metrics[key]-metrics[base])*100
                candidates_report[str(b)]={"beta":b,"policy":key,
                    "mean_points":{k:100*v for k,v in mean[key].items()},
                    "paired_delta_points":{k:bootstrap(sessions,diff[:,i]) for i,k in enumerate(names)}}
            selected={"best_v2":candidates_report[str(sorted_candidates[0][0])],
                      "guard_no_ec_and_pdms":candidates_report[str(admissible[0][0])]}
            results[head][mode]=selected
            wide[head][mode]=candidates_report
            for criterion,fit in selected.items():
                delta={k:v["mean"] for k,v in fit["paired_delta_points"].items()}
                if fit["beta"]>0 and delta["epdms"]>=.40 and delta["no_ec"]>=-.50 and delta["pdms"]>=-.50:
                    promoted.append({"head":head,"method":mode,"choice":criterion,"beta":fit["beta"],
                                     "delta_points":delta})
    label="ENGINEERING_ONLY" if scope=="TRAIN-fixture" else "UPGRADE" if promoted else "STOP"
    report={"status":"PASS","scope":scope,"contract":contract(scope),"result":label,
            "coverage_sha256":identity(root/"COVERAGE.json"),"predictions_sha256":proof["predictions_sha256"],
            "rows":len(rows),"source_recordings":len(set(sessions)),
            "online_adjacent_edges":frozen["online_adjacent_edges"],
            "causal_prior_per_head":frozen["causal_prior_per_head"],
            "selected":results,"sweep":wide,"promotion":promoted if scope=="TUNE-dev" else []}
    publish(root/"SELECTION.json",report)
    if scope=="TUNE-dev":
        publish(TASK/"evidence/cotrain-history-dev-selection-v1.json",report)
    print(scope,label,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope",choices=SIZES)
    p.add_argument("phase",choices=("native","select"))
    p.add_argument("--workers",type=int,default=24)
    p.add_argument("--shards",type=int,default=2)
    a=p.parse_args()
    if a.phase=="native":
        native_scope(a.scope,a.workers,a.shards)
    else:
        summarize(a.scope)
