"""Paired real16 scientific equivalence gate for each microbatched expert bank."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from accept_feedback_profile import compare
from dispatch_workflows_v2 import ROOT, CODE, read, ref, save, stamp
from b21_common_v1 import progress

PHYSICAL=ROOT.parent/"1106-il_v2_core_ablations_batch16/resources/PHYSICAL_INPUTS.json"
EPS_SCORE=.001
EPS_PLAN=2e-4
EPS_TEACHER=2e-4


def bank_cases():
    return read(read(PHYSICAL)["cases"]["path"])


def fixed_roster(physical, path):
    cases=physical["cases"]
    positions={c["token"]:c["global_index"] for c in cases}
    ordered={}
    for pop in ("TRAIN","TUNE","TEST"):
        ids=[c["global_index"] for c in cases if c["population"]==pop and c["previous"]]
        sample=sorted(ids,key=lambda i:sha256(f"b23-batch-verify|{cases[i]['token']}".encode()).hexdigest())
        selected=set()
        seen=0
        teacher=set(physical["teacher32"])
        for i in sample:
            p=positions[cases[i]["previous"]]
            if pop=="TRAIN" and seen<4 and i not in teacher:
                continue
            selected.update([i,p])
            seen+=1
            if len(selected)>=40:
                break
        ordered[pop]=sorted(selected)
    ids=sorted(set().union(*[set(x) for x in ordered.values()]))
    save(path,dict(status="FROZEN_B23_ENGINEERING_PANEL",indices=ids,populations=ordered,
          physical=ref(PHYSICAL),all_populations_checked=True,uses_TEST_for_numerical_equivalence_only=True))
    return ids


def main(bank,out):
    began=time.monotonic()
    cfg=read(bank)
    kind="mixed" if cfg["status"]=="FROZEN_B23_MIXED_BANK" else "translation"
    sample=out/"SAMPLE.json"
    cases_pack=bank_cases()
    ids=fixed_roster(cases_pack,sample)
    env=dict(os.environ)
    data={}
    for ordinal,mode in enumerate(("exact","batch"),1):
        src=CODE/f"gate_{kind}_{mode}_v1.py"
        command=[sys.executable,"-u","-B",str(src),"launch",str(bank),str(out/mode),
                 "--mode","gate16","--processes","2","--sample",str(sample)]
        phase=out/"progress"/mode
        phase.mkdir(parents=True,exist_ok=True)
        subprocess.run(command,env=dict(env,COMPUTE_POOL_RUN_DIR=str(phase)),check=True)
        files={int(f.stem):f for f in (out/mode).glob("rank*/*.npz")}
        assert sorted(files)==ids
        model=read(out/mode/"SHARD_00_COMPLETE.json")
        data[mode]=dict(files=files,receipt=model)
        progress(ordinal,2,"B23_bank_specific_candidate_parity")
    values_a,values_b=[data[x]["files"] for x in ("exact","batch")]
    errors,exact=compare(values_a,values_b)
    cases=cases_pack["cases"]
    by_token={c["token"]:c["global_index"] for c in cases}
    from s0_feedback_v2 import common
    common.environment("bank_batch_accept/"+cfg["name"],"v2")
    from merge_s0 import edge_table
    discrete_diffs, ec_diffs, ec_count = 0,0,0
    for i in ids:
        with np.load(values_a[i]) as a,np.load(values_b[i]) as b:
            x,y=a["components"],b["components"]
            for j in (0,1,2,4,5):
                quantized=np.isin(x[...,j],[0.,.5,1.])
                discrete_diffs+=int((x[...,j][quantized]!=y[...,j][quantized]).sum())
            prev=cases[i]["previous"]
            if not prev or by_token[prev] not in values_a:
                continue
            j=by_token[prev]
            with np.load(values_a[j]) as pa,np.load(values_b[j]) as pb:
                grid_a=edge_table(a["states"],pa["states"],float(a["start_time"]-pa["start_time"]))
                grid_b=edge_table(b["states"],pb["states"],float(b["start_time"]-pb["start_time"]))
                ec_diffs+=int((grid_a!=grid_b).sum())
                ec_count+=grid_a.size
    score_err=max(errors[k] for k in ("terms","conditional_own","conditional_marginal"))
    trajectory_err=errors["trajectories"]
    teacher_err=errors.get("teacher_final",float("inf"))
    # Inputs and offsets must be exactly equal. Float32 G batch arithmetic may
    # differ within the accepted numeric limits; all measured discrete terms must agree.
    other_identities=all(exact.get(k,True) for k in ("index","per_scene_delta","clipped","weighted_weights","start_time"))
    formal_batch=(score_err<=EPS_SCORE and trajectory_err<=EPS_PLAN and teacher_err<=EPS_TEACHER and
                  ec_count>0 and not ec_diffs and not discrete_diffs and other_identities)
    status="PASS_B23_BANK_MICROBATCH" if formal_batch else "FALLBACK_B23_BANK_TO_INDIVIDUAL"
    save(out/"COMPLETE.json",dict(status=status,time=stamp(),bank=ref(bank),role=kind,scenes=len(ids),noises=[0],
        tolerance_ePDMS=EPS_SCORE, max_ePDMS_error=score_err,max_plan_error=trajectory_err,
        max_own_teacher_state_error=teacher_err if np.isfinite(teacher_err) else None,
        changed_discrete_components=discrete_diffs,EC_entries_checked=ec_count,changed_EC_entries=ec_diffs,
        field_errors=errors,identity_matches=other_identities, sample=ref(sample),
        results={m:d["receipt"] for m,d in data.items()},elapsed_wall_seconds=time.monotonic()-began,
        default_path="batch4" if formal_batch else "exact"))
    print(cfg["name"],status, score_err, trajectory_err,discrete_diffs,ec_diffs,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.bank,a.out)
