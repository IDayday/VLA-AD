"""Run an already fixed Edge policy on the official HUGSIM loop with an explicit controller."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

import numpy as np

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "src/edge_hugsim"))
import run as simulator_run
from proposal_followup import FROZEN, REFERENCE, gate_roster, write_once
from contract import ALPA_SIM_CODE, file_ref, read, sha
from transfer_contract import FROZEN as CONTROLLER_SOURCES, write_json

ROOT = TASK / "runtime/edge-evening/hugsim"
GL = TASK.parents[1] / "Alpamayo/1121-first-baselines/work/hugsim/runtime/syslibs/usr/lib/x86_64-linux-gnu"
original_cases = simulator_run.case_rows
original_verify = simulator_run.verify_trace


def folder(controller, arm, stage):
    return ROOT / controller / arm / stage


def plan(controller, arm, stage):
    base = read(REFERENCE / "protocol.json")
    proposal = read(FROZEN)
    candidates = dict(base["models"], **proposal["models"])
    if arm not in candidates:
        manifest = TASK / "runtime/edge-evening/policies" / arm / "hug-entry.json"
        candidates[arm] = read(manifest)
        base["sources"].append(file_ref(manifest))
    entry = candidates[arm]
    if any(sha(entry[name]) != entry[name + "_sha256"] for name in ("weights", "plugin") if name in entry):
        raise ValueError("Frozen action head changed")
    new = dict(base, controller=controller, models={arm: entry}, engineering=stage == "smoke",
               num_scenarios=1 if stage == "smoke" else 436, gate_cases=gate_roster() if stage == "gate" else None)
    new["sources"] = base["sources"] + [file_ref(Path(__file__)), file_ref(FROZEN),
        file_ref(CONTROLLER_SOURCES / "hg_controller_diagnosis.py")]
    root = folder(controller, arm, stage)
    root.mkdir(parents=True, exist_ok=True)
    maps = root / "map-cache"
    existing = TASK/"runtime/edge-hugsim/proposals-v1/map-cache"
    if not maps.exists() and existing.is_dir():
        try:
            maps.symlink_to(existing, target_is_directory=True)
        except FileExistsError:
            pass
    write_once(root / "protocol.json", new)
    return root, new


def cases(protocol):
    picked = protocol["gate_cases"]
    return [dict(row, controller=protocol["controller"]) for row in original_cases(protocol)
            if picked is None or row["scenario_id"] in picked]


def verify(directory, case, check_case, *, accept=True):
    result, receipt = original_verify(directory, case, check_case, accept=False)
    if result["controller"] != case["controller"]:
        raise ValueError("Native simulator used a different controller")
    receipt["status"] = "ACCEPTED_HUGSIM_" + case["controller"]
    receipt["controller"] = case["controller"]
    if accept:
        write_json(directory / "accepted.json", receipt)
    return result, receipt


def work(args):
    root, protocol = plan(args.controller, args.arm, args.stage)
    simulator_run.case_rows = cases
    simulator_run.verify_trace = verify
    simulator_run.worker(root, args.rank, 1 if args.stage == "smoke" else 16)


def launch(args):
    import torch
    root, protocol = plan(args.controller, args.arm, args.stage)
    rows = cases(protocol)
    count = 1 if args.stage == "smoke" else 16
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if len(set(visible)) != count or torch.cuda.device_count() != count:
        raise ValueError(f"Expected {count} physical cards")
    if len(rows) != {"smoke": 1, "gate": 16, "full": 436}[args.stage]:
        raise ValueError("Unexpected scenario selection")
    for item in protocol["sources"]:
        if file_ref(Path(item["path"])) != item:
            raise ValueError("Source changed: " + item["path"])
    env = dict(os.environ, LD_LIBRARY_PATH=str(GL)+":"+os.environ.get("LD_LIBRARY_PATH",""),
               PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    procs = []
    try:
        for rank, device in enumerate(visible):
            argv = [sys.executable, "-uB", __file__, "worker", args.controller, args.arm, args.stage, "--rank", str(rank)]
            with (root/f"rank-{rank:02}.log").open("a") as log:
                procs.append(subprocess.Popen(argv, env=dict(env, CUDA_VISIBLE_DEVICES=device), stdout=log, stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None, 0) for p in procs):
                raise RuntimeError(f"HUGSIM worker failure in {root}")
            sleep(3)
        if any(p.returncode for p in procs):
            raise RuntimeError(f"HUGSIM worker failure in {root}")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            p.wait()
    sys.path.append(str(ALPA_SIM_CODE))
    from batch import check_case
    physical = [read(root/f"worker-{r:03}"/(args.arm+".device.json"))["uuid"] for r in range(count)]
    if len(set(physical)) != count:
        raise ValueError("Device UUIDs repeated")
    scores = []
    for row in rows:
        where = simulator_run.scene_folder(root,args.arm,row)
        official, accepted = verify(where,row,check_case,accept=False)
        if accepted != read(where/"accepted.json"):
            raise ValueError("Live trace changed")
        scores.append(official["raw_official_scores"])
    summary = {k:float(np.mean([v[k] for v in scores])) for k in ("hdscore","pdms","rc","nc","dac","ttc","c")}
    write_once(root/"complete.json", dict(controller=args.controller, arm=args.arm, stage=args.stage,
        scenes=len(rows), devices=count, reconstructions=len({x["reconstruction"] for x in rows}),
        scores=summary, protocol_sha256=sha(root/"protocol.json")))
    print(args.stage,args.arm,summary,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["launch","worker"])
    p.add_argument("controller",choices=["strict_upstream","corrected_heading_v1"])
    p.add_argument("arm");p.add_argument("stage",choices=["smoke","gate","full"])
    p.add_argument("--rank",type=int,default=0)
    args=p.parse_args()
    (work if args.action=="worker" else launch)(args)
