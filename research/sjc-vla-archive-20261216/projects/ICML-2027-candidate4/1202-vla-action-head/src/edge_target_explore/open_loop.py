"""Run the declared target-tuned finite readout grid on complete native NAVTEST."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from readout import TASK, RULES, apply

sys.path.insert(0,str(TASK/"src/edge_evening"))
from transfer_new import digest, read, unchanged

ROOT=TASK/"runtime/edge-target-explore"
REG=TASK/"research/edge-target-exploration.md"
BASE=TASK/"runtime/edge-local-consensus"
PACKAGE=TASK/"delivery/edge-g2-94-92"
REFERENCE=("behavior-pull-e80-r400","behavior-local-pull-e80-r400","same-epsilon-ungated","same-gate-winner-pull","drivor-mean")


def freeze():
    p=ROOT/"target-readout.json"
    inputs=(REG,Path(__file__),Path(__file__).with_name("readout.py"),PACKAGE/"policy.json",PACKAGE/"predict.py",
            TASK/"runtime/edge-credible-ties/cohorts/TEST/complete.json",BASE/"frozen-policy.json")
    data={"status":"NAVTEST_EXPLORATORY_TARGET_SELECTION", "rules":RULES,"reference":list(REFERENCE),"models":{
        str(f.relative_to(TASK)):digest(f) for f in inputs}, "thresholds":{"A_v1":94.,"B_v2":92.}, "scenes":12146}
    if not p.is_file():
        unchanged(p,{**data,"registered_utc":datetime.now(timezone.utc).isoformat()})
    if {k:v for k,v in read(p).items() if k!="registered_utc"}!=data:
        raise ValueError("Changed target-search trial definition")
    return digest(p)


def export():
    from physical_eval import assets

    lock=freeze(); tokens,p,_,score,_=assets("TEST")
    if (len(tokens),p.shape,score.shape)!=(12146,(12146,65,8,3),(12146,64,2)):
        raise ValueError("Expected recorded predictions from the complete common head")
    out=ROOT/"NAVTEST"; artifacts={}
    for name,config in RULES.items():
        adjusted=apply(p,score,config)
        if adjusted.shape!=(len(tokens),8,3) or not np.isfinite(adjusted).all():
            raise ValueError("Invalid physical action in fixed trial")
        target=out/(name+".json"); unchanged(target,dict(zip(tokens.tolist(),adjusted.tolist(),strict=True))); artifacts[name]=digest(target)
    old=BASE/"control-audit/official/TEST/same-epsilon-ungated.json"
    expected=read(old)
    exact=apply(p,score,{"column":"joint","epsilon":.008,"alpha":1/3})
    ref=np.array([expected[t] for t in tokens],dtype=np.float32)
    if not np.array_equal(exact.view(np.uint32),ref.view(np.uint32)):
        raise ValueError("New execution function does not reproduce all accepted joint 1/3 outputs")
    unchanged(out/"exports.json",{"lock":lock,"rows":len(tokens),"joint_one_third_reference":digest(old),"joint_one_third_bitwise":True,"predictions":artifacts})


def scored(version):
    lock=freeze(); home=ROOT/"NAVTEST"; planned=read(home/"exports.json")
    keys=[k for k,v in RULES.items() if v["column"] in ("joint",version)]
    files={k:home/(k+".json") for k in keys}
    if lock!=planned["lock"] or any(digest(p)!=planned["predictions"][k] for k,p in files.items()):
        raise ValueError("Changed physical action export")
    out=home/version
    if not out.is_dir():
        with TemporaryDirectory(dir=home) as state:
            tmp=Path(state)/("explore-"+version)
            argv=[sys.executable,"-Bu",str(TASK/"src/score_policies.py"),"--protocol",version,"--split","TEST","--workers","12",
                  "--verify-scenes","16","--output",str(tmp)]
            for k,p in files.items():
                argv+=['--predictions',k+'='+str(p)]
            subprocess.run(argv,check=True)
            tmp.rename(out)
    proof=out/"complete.json"; formal=read(proof)
    if (not formal["full_split_covered"] or formal["scenes"]!=12146 or formal["protocol"]!=version
            or {k:p["sha256"] for k,p in formal["predictions"].items()}!={k:planned["predictions"][k] for k in keys}):
        raise ValueError("Native NAVTEST evaluation did not use the complete and exact declared trial set")
    threshold=94. if version=="v1" else 92.
    rows={k:{"value":formal["models"][k]["value"],"candidate_rule":RULES[k],"forecast_sha256":planned["predictions"][k],
             "valid_EC":formal["models"][k]["metric_counts"].get("two_frame_extended_comfort"),
             "eligible":formal["models"][k]["value"]>=threshold} for k in keys}
    controls={}
    for k in REFERENCE:
        parent=BASE/("control-audit/official/TEST" if k in ("same-epsilon-ungated","same-gate-winner-pull") else "official/TEST")
        source=parent/f"native-{version}/complete.json"; d=read(source)
        if not d["full_split_covered"] or d["scenes"]!=12146 or d["predictions"][k]["sha256"]!=digest(parent/(k+".json")):
            raise ValueError("A frozen reference lost its original complete native prediction")
        controls[k]={"score":d["models"][k]["value"],"receipt_sha256":digest(source)}
    r={"status":"EXPLORATORY_FULL_NATIVE_COMPLETE","version":version,"rows":formal["scenes"],"freeze":lock,
       "native_receipt":digest(proof),"threshold":threshold,"fixed_reference":controls,"target_search":rows,
       "best_observed":max({**{k:v["score"] for k,v in controls.items()},**{k:v["value"] for k,v in rows.items()}}.items(),key=lambda x:x[1])}
    unchanged(home/(version+"-ledger.json"),r)
    print(version,r["best_observed"],{k:v["value"] for k,v in rows.items() if v["eligible"]},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("phase",choices=("freeze","export","score"));
    p.add_argument("--protocol",choices=("v1","v2")); a=p.parse_args()
    if a.phase=="score": scored(a.protocol)
    else: {"freeze":freeze,"export":export}[a.phase]()
