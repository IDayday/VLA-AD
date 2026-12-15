"""Run the fixed pilot comparisons after complete input receipts appear."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from feedback_data import TASK,save_json

ROOT=TASK/"inputs/world-motion"
OUT=TASK/"results/motion-analysis"


def clock():
    return datetime.now(timezone.utc).isoformat()


def read_cases():
    return [c for f in ("manifest.json","equal-endpoints.json")
            for c in json.loads((ROOT/f).read_text())["cases"]]


def ready(case,stage):
    ident=case["id"]
    if stage=="qwen-menu":
        return ((TASK/"results/world-motion/qwen-menu.json").is_file()
                and ready(case,"qwen"))
    if stage=="qwen":
        return ((ROOT/"rendered"/ident/"ACTIONS.json").is_file()
                and (ROOT/"rendered"/ident/"REPEATED_CURRENT.json").is_file()
                and (TASK/"results/world-ssdlite/motion"/(ident+".json")).is_file())
    det="ssdlite" if stage=="lite" else "rcnn"
    return (TASK/f"results/motion-flow-{det}"/(ident+".json")).is_file()


def stages(kind):
    jobs=[]
    def add(script,*args):jobs.append([script,*args])
    if kind=="qwen-menu":
        add("motion_anchored_menu.py")
        for profile in ("constant","endpoints"):
            add("motion_price.py","--channels","lean_vla","--expert","learned","--profile",profile)
            add("motion_expert_audit.py","--channels","lean_vla","--profile",profile)
            add("motion_expert_audit.py","--channels","lite","--profile",profile)
    elif kind=="qwen":
        add("motion_runtime_policy.py","train","--expert","learned")
        for profile in ("constant","endpoints"):
            add("motion_price.py","--channels","lean_vla","--expert","learned","--profile",profile)
            add("motion_expert_audit.py","--channels","lean_vla","--profile",profile)
            add("motion_prior.py","--channels","lean_vla","--expert","learned","--profile",profile)
            add("motion_label_budget.py","--channels","lean_vla","--expert","learned","--profile",profile)
            add("motion_expert_audit.py","--channels","vla","--profile",profile)
    else:
        channel="lite" if kind=="lite" else "tracker"
        for profile in ("constant","endpoints"):
            add("motion_expert_audit.py","--channels",channel,"--profile",profile)
            add("motion_price.py","--channels",channel,"--expert","physics","--profile",profile)
            add("motion_price.py","--channels",channel,"--expert","flow_rule","--profile",profile)
    return jobs


def run(args):
    cases=read_cases()
    out=OUT/args.stage
    out.mkdir(parents=True,exist_ok=True)
    state={"stage":args.stage,"started":clock(),"expected":len(cases),"complete":False,"jobs":[]}
    while True:
        state["available"]=sum(ready(c,args.stage) for c in cases)
        state["checked_utc"]=clock()
        save_json(out/"state.json",state)
        if state["available"]==len(cases):break
        if not args.wait:raise RuntimeError(f"Only {state['available']} of {len(cases)} are ready")
        time.sleep(30)
    for i,(script,*opts) in enumerate(stages(args.stage)):
        entry={"script":script,"args":opts,"start":clock(),"log":f"{i:02d}-{script[:-3]}.log"}
        state["jobs"].append(entry)
        save_json(out/"state.json",state)
        environment=dict(os.environ)
        if args.stage=="qwen-menu":environment["MOTION_ACTION_MENU"]="qwen"
        with (out/entry["log"]).open("w") as log:
            p=subprocess.run([sys.executable,"-u","-B",TASK/"src"/script,*opts],cwd=TASK,env={
                **environment,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
                "PYTHONDONTWRITEBYTECODE":"1"},stdout=log,stderr=subprocess.STDOUT)
        entry.update(end=clock(),returncode=p.returncode)
        save_json(out/"state.json",state)
        if p.returncode:raise RuntimeError(f"Failed {script} {opts}: {out/entry['log']}")
    state.update(complete=True,finished=clock())
    save_json(out/"state.json",state)
    print(args.stage,"complete",len(state["jobs"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("qwen","lite","rcnn","qwen-menu"))
    p.add_argument("--wait",action="store_true")
    run(p.parse_args())
