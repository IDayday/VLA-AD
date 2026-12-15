"""Compare online API predictions with the frozen batch scheduler and its visual base."""
import argparse
import sys
import numpy as np
from residual_panel import ROOT,read,sha
from pack_labels import atomic_json
from navhard_recording_clusters import parents

sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as pn


def make(scope):
    run=ROOT/"evidence/resume-1204/stream-agent"/scope
    native=ROOT/"evidence/native/stream-api-dec04"/scope
    info=read(run/"PASS.json");natives=read(native/"PASS.json")
    old=ROOT/"evidence/native/metric-first-history-v1"/scope
    sizing={"TEST":(12146,2106),"NAVHARD":(5912,2956)}
    if (info["rows"],info["roots"])!=sizing[scope] or info["predictions"]!=sha(run/"streaming.npz") or info["policy_manifest"]!=sha(run/"policies.json"):
        raise ValueError("Incomplete streaming calls")
    if not (info["status"]==natives["status"]=="PASS" and info["calls"]==info["rows"] and info["num_devices"]==16):
        raise ValueError("Incomplete online validation")
    dat={}
    for version,expected in natives["versions"].items():
        ds,tokens,cases,mapping,sessions,_=pn.cohort("navtest" if scope=="TEST" else "navhard",version)
        if expected!={"tokens":len(tokens),"policies":1}:
            raise ValueError("Unexpected coverage in the native evaluator")
        fields=pn.score.V1_FIELDS if version=="v1.1" else pn.score.V2_FIELDS
        target_fields=list(fields) if mapping is None else [*fields,"stage_one","stage_two"]
        clusters=[sessions[t] for t in tokens] if mapping is None else [r["session"] for r in parents()[4]]
        predicted=pn.native_rows(native/version,["streaming"],ds,version,tokens)[0]
        seal=read(native/version/"seal.json")
        if seal["policies"][0]["predictions_sha256"]!=info["predictions"]:
            raise ValueError("Native scoring used different exported trajectories")
        y=pn.decode(predicted,tokens,cases,mapping,fields)
        comparisons={}
        for ref in pn.native_rows(old/version,["base","online-metric-first"],ds,version,tokens):
            x=pn.decode(ref,tokens,cases,mapping,fields)
            if info["compared_to_batched"]["different"]==0 and ref["name"]=="online-metric-first":
                np.testing.assert_allclose(x,y,rtol=0,atol=1e-12,equal_nan=True)
            paired=pn.contrasts([y],[x],clusters,target_fields,6000,20261202)
            comparisons[ref["name"]]={"recording":{k:v for k,v in paired.items() if k in ("score","stage_one","stage_two")}}
            if mapping:
                by_group=pn.contrasts([y],[x],np.arange(len(y)),target_fields,6000,20261202)
                comparisons[ref["name"]]["group"]={k:v for k,v in by_group.items() if k in ("score","stage_one","stage_two")}
        dat[version]={"score":float(y[:,fields.index("score")].mean()),"recordings":len(set(clusters)),
                      "comparisons":comparisons,"native_source":sha(native/version/"summary.json")}
    out={"status":"PASS","scope":scope,"policy":"StreamingDrivingAgent beta 0.04","rows":info["rows"],
         "branch_roots":info["roots"],"source":sha(run/"PASS.json"),"score_receipt":sha(native/"PASS.json"),
         "physical_parity":info["compared_to_batched"],"units":"fraction","results":dat}
    atomic_json(run/"opened.json",out)
    print(scope,[(k,100*v["score"]) for k,v in dat.items()],info["compared_to_batched"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope",choices=("TEST","NAVHARD"))
    make(parser.parse_args().scope)
