"""Run a frozen ranked-pair actor through the stock corrected-heading HUGSIM loop."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

import numpy as np

HOME = Path(__file__).resolve().parents[1]
ORIGINAL = HOME.parent / "1202-vla-action-head"
sys.path.insert(0, str(ORIGINAL / "src/edge_evening"))
import hug

CONTROLLER = "corrected_heading_v1"


def plan(arm, stage):
    checkpoint = HOME / "inputs/policies" / (arm + ".json")
    actor = HOME / "code/action.py"
    manifests = (checkpoint, actor, Path(__file__))
    entry = {"kind": "custom", "method": arm, "weights": str(checkpoint),
             "weights_sha256": hug.sha(checkpoint), "plugin": str(actor),
             "plugin_sha256": hug.sha(actor)}
    from copy import copy
    original = hug.read(hug.REFERENCE / "protocol.json")
    authority = dict(original, controller=CONTROLLER, engineering=stage=="smoke",
                     models={arm: entry}, num_scenarios=1 if stage=="smoke" else 436,
                     gate_cases=None)
    authority["sources"] = copy(original["sources"]) + [hug.file_ref(p) for p in manifests] + [
        hug.file_ref(hug.CONTROLLER_SOURCES / "hg_controller_diagnosis.py")]
    root = HOME / "results/hugsim" / arm / stage
    root.mkdir(parents=True, exist_ok=True)
    maps = root / "map-cache"
    existing = ORIGINAL / "runtime/edge-hugsim/proposals-v1/map-cache"
    if existing.is_dir() and not maps.exists():
        try:
            maps.symlink_to(existing, target_is_directory=True)
        except FileExistsError:
            pass
    hug.write_once(root / "protocol.json", authority)
    return root, authority


def publish(root, arm, stage, config, count, rows):
    sys.path.append(str(hug.ALPA_SIM_CODE))
    from batch import check_case

    worker_files = [root / f"worker-{rank:03}" / (arm+".device.json") for rank in range(count)]
    devices = [hug.read(p)["uuid"] for p in worker_files]
    if len(set(devices)) != count:
        raise ValueError("Expected one distinct physical device per rank")
    values = []
    for row in rows:
        folder = hug.simulator_run.scene_folder(root, arm, row)
        score, receipt = hug.verify(folder, row, check_case, accept=False)
        if receipt != hug.read(folder / "accepted.json"):
            raise ValueError(f"Different simulator receipt for {row['scenario_id']}")
        values.append(score["raw_official_scores"])
    baseline = ORIGINAL / "runtime/edge-evening/hugsim/corrected_heading_v1/proposal-ensemble-se2-mean/full/episodes/proposal-ensemble-se2-mean"
    if stage == "full":
        comparable = 0
        for row in rows:
            own = hug.read(root / "episodes" / arm / row["scenario_id"] / "accepted.json")
            control = hug.read(baseline / row["scenario_id"] / "accepted.json")
            comparable += int(own["first"] == control["first"])
        if comparable != 436:
            raise ValueError(f"Different initial observation in {436-comparable} paired episodes")
    metrics = {key: float(np.mean([v[key] for v in values])) for key in ("hdscore","rc","nc","dac","ttc","c","pdms")}
    hug.write_once(root/"complete.json", {"arm":arm, "scenes":len(rows), "stage":stage, "controller":CONTROLLER,
        "protocol_sha256":hug.sha(root/"protocol.json"), "devices":devices,
        "reconstructions":len({r["reconstruction"] for r in rows}), "scores":metrics,
        "initial_observations_match_full_original_B":stage == "full"})
    print(arm, len(rows), metrics, flush=True)


def launch(arm, stage, root, config):
    import torch
    n = 1 if stage=="smoke" else 16
    devices = os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    if len(set(devices)) != n or torch.cuda.device_count() != n:
        raise ValueError(f"Expected {n} distinct granted accelerator slots")
    rows = hug.cases(config)
    env = dict(os.environ, LD_LIBRARY_PATH=str(hug.GL)+":"+os.environ.get("LD_LIBRARY_PATH",""),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    children = []
    try:
        for rank, device in enumerate(devices):
            argv = [sys.executable,"-uB",__file__,"worker",arm,stage,"--rank",str(rank)]
            with (root / f"rank-{rank:02}.log").open("ab") as log:
                children.append(subprocess.Popen(argv,env=dict(env,CUDA_VISIBLE_DEVICES=device),
                                                 stdout=log,stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None,0) for p in children):
                raise RuntimeError(f"A HUGSIM rank failed in {root}")
            sleep(5)
        if any(p.returncode for p in children):
            raise RuntimeError(f"A HUGSIM rank failed in {root}")
    finally:
        for process in children:
            if process.poll() is None:
                process.terminate()
        for process in children:
            process.wait()
    publish(root, arm, stage, config, n, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("launch","worker"))
    parser.add_argument("arm")
    parser.add_argument("stage",choices=("smoke","full"))
    parser.add_argument("--rank",type=int)
    args=parser.parse_args()
    root, config = plan(args.arm,args.stage)
    if args.action == "launch":
        launch(args.arm,args.stage,root,config)
    else:
        native=hug.simulator_run
        native.case_rows=hug.cases
        native.verify_trace=hug.verify
        native.worker(root,args.rank,1 if args.stage=="smoke" else 16)
