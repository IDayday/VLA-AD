"""Submit only ready B23 descendants, at persisted scientific stage boundaries."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from dispatch_workflows_v2 import CODE, ROOT, TASKS, read, save, stamp
from dispatch_screens import PROFILE, extensions, feedback, primary_panel
from accept_workflows import variants, SEEDS
from spherical_k48_control import BANK as SPHERICAL_K48, dispatch_formal as dispatch_spherical_k48

POOL = TASKS.parent
OPS = ROOT/"screening/operators_v1"
DSW_MIXED = ROOT/"engineering/mixed_DSW_v1/COMPLETE.json"
STATE = ROOT/"resources/AUTO_ADVANCE_V1.json"


def seen_task(task):
    return (TASKS/(task+".json")).is_file()


def state_read():
    return read(STATE) if STATE.exists() else {"status":"B23_AUTO_ADVANCE_V1","submitted":{}}


def merged_id(name):
    if name == "spherical_k32":
        return None
    for task in (f"b23_merge_{name}_fast_v1", f"b23_merge_{name}_s0_v2"):
        if seen_task(task):
            return task
    return None


def run(script,*args):
    subprocess.run([sys.executable,"-u","-B",str(CODE/script),*map(str,args)],check=True)


def ready_for_scientific_completion():
    recipes, tree_ready = variants()
    if not tree_ready:
        return False
    for name,design in recipes:
        bank = name if design == "translation" else name+"_selected_ops"
        receipt=ROOT/"libraries"/bank/"COMPLETE.json"
        if not receipt.exists():
            return False
        original = read(receipt).get("equivalent_to") or bank
        for seed in SEEDS:
            if original=="spherical_k32" and seed==20261027:
                continue
            root=ROOT/"workflows"/original/"v1"/f"s{seed}"/"evaluation/formal"
            if any(not (root/pop/"COMPLETE.json").exists() for pop in ("TRAIN","TUNE","TEST")):
                return False
    return True


def advance():
    state=state_read()
    submitted=state["submitted"]
    dispatch_spherical_k48()
    geometry = ROOT/"acceptance/GEOMETRY_V2.json"
    if SPHERICAL_K48.exists() and not geometry.exists():
        old = read(ROOT/"acceptance/GEOMETRY_V1.json")
        run("analyze_banks.py",geometry,*(r["name"] for r in old["banks"]),"spherical_k48")
    watch=ROOT/"resources/STAGE_WATCH_V1.json"
    if watch.is_file():
        for record in read(watch).get("last_events",[]):
            event=record["event"]
            if event.startswith(("early_feedback:","early_training:")):
                run("accept_early_feedback.py",event.split(":",1)[1])
    for path in sorted((ROOT/"engineering/bank_microbatch_v2").glob("*/COMPLETE.json")):
        bank=path.parent.name
        if bank == "spherical_k48":
            continue
        end=ROOT/"resources/feedback_batch_revisions_v2"/bank/"COMPLETE.json"
        gate=POOL/"results"/f"b23_microbatch_check_{bank}_v2.json"
        if not end.is_file() and gate.is_file() and read(gate)["status"]=="COMPLETE":
            run("activate_batched_feedback.py",bank)
    if PROFILE.exists() and (OPS/"primary_panel/COMPLETE.json").is_file() and "primary_panel" not in submitted:
        primary_panel()
        submitted["primary_panel"]=stamp()
    if PROFILE.exists() and (ROOT/"screening/hierarchy_v1/decision/COMPLETE.json").is_file() and "extensions" not in submitted:
        extensions()
        submitted["extensions"]=stamp()
    if PROFILE.exists() and DSW_MIXED.is_file():
        for p in sorted((ROOT/"libraries").glob("*_selected_ops/COMPLETE.json")):
            receipt=read(p)
            name=receipt["name"]
            if name in submitted:
                continue
            base=read(receipt["source_bank"]["path"])["name"]
            parent=merged_id(base)
            if base!="spherical_k32" and not parent:
                continue
            if not receipt.get("equivalent_to"):
                feedback(name,merge_parent=parent,ds_proof=DSW_MIXED)
            submitted[name]={"at":stamp(),"reused":receipt.get("equivalent_to")}
    final=ROOT/"acceptance/WORKFLOWS_COMPLETE.json"
    if not final.exists() and ready_for_scientific_completion():
        run("accept_workflows.py",final)
        submitted["scientific_acceptance"]=stamp()
    actual_latency=ROOT/"deployment/formal_v1/COMPLETE.json"
    if final.exists() and not seen_task("b23_deployment_raw_formal_v1"):
        run("bench_dispatch.py","dispatch",final)
        submitted["latency_dispatch"]=stamp()
    behavior=ROOT/"acceptance/S0_BEHAVIOR_COMPLETE.json"
    if final.exists() and not behavior.exists():
        run("analyze_feedback.py",behavior,final)
        submitted["behavior_acceptance"]=stamp()
    if final.exists() and actual_latency.exists() and "report" not in submitted:
        costs=ROOT/"acceptance/COST_COMPLETE.json"
        if not costs.exists():
            run("measure_costs.py",costs)
        run("render_report.py",final,actual_latency)
        report=ROOT.parent/"doc/work-output"/ROOT.name/"repair_clustering.html"
        assert report.is_file()
        submitted["report"]=stamp()
        save(ROOT/"acceptance/COMPLETE.json",dict(status="PASS_B23_BATCH_COMPLETE",
             time=stamp(),workflows=str(final),behavior=str(behavior),
             deployment=str(actual_latency),costs=str(costs),report=str(report)))
    save(STATE,state,replace=True)


if __name__=="__main__":
    advance()
