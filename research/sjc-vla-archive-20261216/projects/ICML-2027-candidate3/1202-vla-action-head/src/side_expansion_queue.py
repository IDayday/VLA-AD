"""Resolve the original preregistered side-camera gate on the bound node."""

import argparse

import queue_job
from credit_inertia import publish, read
from residual_panel import ROOT, sha
from side_expansion_data import FIT, GATE, OBS, OUT, PLAN, SPLITS, STUDY, STUDY_SHA, WAVES, registration
from side_expansion_native import LABELS, VERSIONS
from side_expansion_run import NATIVE


SOURCE=ROOT/"results/side-camera-dev-v1.json"
ORIGINAL_NOTE=ROOT/"notes/complementary-cameras.md"
NATIVE_DEV=ROOT/"evidence/native/side-camera-dev-v1/PASS.json"
PREFIX="c3-1202-side-camera-expansion"
SOURCE_JOB="c3-1202-side-camera-dev-report-v1"
FILES=("src/side_expansion_data.py","src/side_expansion_native.py","src/side_expansion_run.py",
       "src/side_expansion_queue.py","src/side_training.py","src/side_evaluate.py","src/side_readout.py",
       "src/side_native_report.py","src/policy_credit_features.py","src/clean_bank_score.py",
       "src/native/score.py","src/native/score_many.py","notes/complementary-cameras.md",
       "notes/side-camera-expansion.md","cache/side-camera-full-v1/population.json")


def submit(name,gpu,cpu,mem,priority,args,after=(),status=()):
    receipt=ROOT/"evidence"/f"{name}-submission.json"
    required=tuple(str(p.relative_to(ROOT)) for p in status)
    if not receipt.exists():
        queue_job.submit(name,gpu,cpu,mem,priority,["python","-B","-u",*args],code=FILES,after=after,status=required)
    saved=read(receipt)
    if saved["id"]!=name or saved["after"]!=list(after):
        raise ValueError("The held expansion jobs were already bound to another decision")
    return name


def accepted_dev():
    dev=read(SOURCE)
    native=read(NATIVE_DEV)
    expected={v:{"tokens":1577,"policies":21} for v in VERSIONS}
    if sha(STUDY)!=STUDY_SHA or (dev["status"],dev["rows"],dev["registration"],dev["native"])!=(
            "PASS",1577,sha(ORIGINAL_NOTE),sha(NATIVE_DEV)) or (native["status"],native["versions"])!=("PASS",expected):
        raise ValueError("Original preregistration, scoring coverage or developer report changed")
    candidates=("sides","panorama","sides-ensemble","panorama-ensemble")
    stats={k:{v:dev["versions"][v]["paired_to_extra_front"][k]["score"]["difference"] for v in VERSIONS}
           for k in candidates}
    eligible=[name for name in candidates if stats[name]["v1.1"]>=.0025 and stats[name]["v2.2"]>=-.002]
    if dev["eligible_scale"]!=eligible:
        raise ValueError("The frozen eligibility criterion does not reproduce the original report")
    decision="EXPAND" if eligible else "STOP"
    result={"status":"PASS" if eligible else "STOP","decision":decision,"study_sha256":STUDY_SHA,
            "original_development_sha256":sha(SOURCE),"original_native_sha256":sha(NATIVE_DEV),
            "population_sha256":sha(PLAN),"eligible_arms":eligible,"differences_fraction":stats,
            "native_rows":1577,"rule":{"minimum_pdms_fraction":.0025,"minimum_epdms_fraction":-.002}}
    publish(GATE,result)
    publish(ROOT/"evidence/side-camera-expansion-decision-v1.json",result)
    return result


def downstream():
    gate=accepted_dev()
    if gate["decision"]=="STOP":
        publish(OUT/"DISPATCH.json",{"status":"STOP","decision":"STOP","gate_sha256":sha(GATE),"jobs":[]})
        print("STOP",flush=True)
        return []
    jobs=[]
    gate_job=f"{PREFIX}-gate-v1"

    def make(suffix,gpu,cpu,mem,args,after,status=()):
        job=submit(f"{PREFIX}-{suffix}-v1",gpu,cpu,mem,13,args,after=after,status=(GATE,*status))
        jobs.append(job)
        return job

    observations=make("observations",16,56,220,["src/side_expansion_data.py","observe"],(gate_job,))
    start=[]
    proofs=[]
    for wave in range(WAVES):
        for version in VERSIONS:
            v=version[:2]
            job=make(f"labels-{v}-{wave:02d}",0,56,210,
                     ["src/side_expansion_native.py","wave","--version",version,"--wave",str(wave),"--workers","48"],
                     (observations,*start) if wave else (observations,),
                     (OBS/"PASS.json",))
            proofs.append(LABELS/version/f"wave-{wave:02d}/PASS.json")
            if wave==0:
                start.append(job)
    mix=make("label-merge",0,16,42,["src/side_expansion_native.py","combine"],tuple(jobs[1:]),tuple(proofs))
    fit=make("equal-fit",16,64,260,["src/side_expansion_run.py","fit"],(mix,),
             (OBS/"PASS.json",OUT/"learning/PASS.json"))
    select=make("validation-hold",0,8,36,["src/side_expansion_run.py","select"],(fit,),(FIT/"PASS.json",))
    confirmed=None
    natives=[]
    for scope in SPLITS:
        slug=scope.lower()
        pred=make(f"{slug}-infer",16,48,165,["src/side_expansion_run.py","predict","--scope",scope],
                  (select,),(OUT/"SELECTION-PASS.json",))
        extra=() if confirmed is None else (confirmed,)
        expect=() if confirmed is None else (NATIVE/"TUNE-confirmation/COVERAGE.json",)
        native=make(f"{slug}-native",0,60,160,["src/side_expansion_run.py","native","--scope",scope],
                    (pred,*extra),(OUT/scope/"PASS.json",*expect))
        if confirmed is None:
            confirmed=native
        natives.append(native)
    make("sealed-coverage",0,3,12,["src/side_expansion_queue.py","coverage"],tuple(natives),
         tuple(NATIVE/scope/"COVERAGE.json" for scope in SPLITS))
    publish(OUT/"DISPATCH.json",{"status":"PASS","decision":"EXPAND","gate_sha256":sha(GATE),"jobs":jobs})
    print("\n".join(jobs),flush=True)
    return jobs


def coverage():
    gate=read(GATE)
    if gate["decision"]!="EXPAND" or gate["status"]!="PASS":
        raise ValueError("Full native validation needs allowed cohort")
    outcomes={}
    for scope,(_,n) in SPLITS.items():
        receipt=NATIVE/scope/"COVERAGE.json"
        proof=read(receipt)
        versions=("v2.2",) if scope=="NAVHARD" else VERSIONS
        if (proof["status"],proof["score_access"],proof["versions"],proof["groups"])!=(
                "PASS","coverage-only",{v:{"tokens":n,"policies":21} for v in versions},225 if scope=="NAVHARD" else None):
            raise ValueError("Expanded comparison is missing official scoring coverage")
        outcomes[scope]={"rows":n,"models":21,"receipt_sha256":sha(receipt),"versions":list(versions)}
    publish(NATIVE/"SEALED-COVERAGE.json",{"status":"PASS","plan_sha256":sha(PLAN),"gate_sha256":sha(GATE),
            "scopes":outcomes,"outcome_opening":"independent"})


def stage_gate():
    registration()
    return submit(f"{PREFIX}-gate-v1",0,4,16,12,["src/side_expansion_queue.py","dispatch"],
                  after=(SOURCE_JOB,),status=(SOURCE,))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("stage","dispatch","coverage"))
    a=p.parse_args()
    if a.action=="stage":
        print(stage_gate())
    elif a.action=="dispatch":
        downstream()
    else:
        coverage()
