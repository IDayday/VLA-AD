"""Run the predeclared clean actor arms with at most one process per GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
import uuid

import torch

from clean_actor import ARMS
from clean_actor_data import ref, runtime_path, signed
from features_data import read_json
from features_pack import write_json


SCRIPT = Path(__file__).with_name("clean_actor.py")


def accept(folder, trial, bundle):
    receipt = read_json(folder / "complete.json")
    if receipt["status"] != "complete" or any(receipt[key] != value for key, value in trial.items()):
        raise ValueError(f"Trial receipt disagrees with the frozen grid at {folder}")
    if receipt["bundle"] != bundle:
        raise ValueError("Completed trial used another observation/label bundle")
    for key in ("checkpoint", "tune_predictions"):
        path = Path(receipt[key]["path"])
        if path.parent != folder:
            raise ValueError("Trial receipt points outside its own output")
        signed(path, receipt[key]["sha256"])
    return receipt


def launch(args):
    design = read_json(args.config)
    modes, seeds = design["arms"], design["seeds"]
    if len(set(modes)) != len(modes) or not set(modes).issubset(ARMS) or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid declared trial identities")
    common = design["common"]
    bundle_path = args.bundle / "complete.json"
    bundle = ref(bundle_path)
    contract = read_json(bundle_path)
    for split, info in contract["splits"].items():
        for name, digest in info["files_sha256"].items():
            signed(args.bundle / split / name, digest)
    if contract["partial"] and args.devices != 1:
        raise ValueError("Use the full declared panel for formal multi-device trials")
    if args.devices == 1 and not contract["partial"]:
        raise ValueError("The full clean experiment is intended for the 16-card node")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = mask.split(",") if mask else [str(index) for index in range(torch.cuda.device_count())]
    if len(visible) != args.devices or len(set(visible)) != args.devices:
        raise ValueError(f"Expected {args.devices} allocated devices, found {visible}")
    trials = [{"arm": arm, "seed": seed} for seed in seeds for arm in modes]
    extra = design.get("extra_trials", [])
    if any(set(trial) != {"arm", "seed"} or trial["arm"] not in modes
           or type(trial["seed"]) is not int for trial in extra):
        raise ValueError("Additional trials must declare an existing arm and an integer seed")
    trials.extend(extra)
    if len({(trial["arm"], trial["seed"]) for trial in trials}) != len(trials):
        raise ValueError("Duplicate trial identity in the clean grid")
    grid = {"bundle": bundle, "config": ref(args.config), "config_values": design,
            "entrypoint": ref(SCRIPT), "devices": args.devices}
    proof_path = args.output / "grid.json"
    if proof_path.exists():
        if read_json(proof_path) != grid:
            raise ValueError("Cannot resume a different clean trial grid")
    else:
        write_json(proof_path, grid)
    log_dir = args.output / "logs"
    log_dir.mkdir(exist_ok=True)

    def run_device(rank):
        outputs = []
        for trial in trials[rank::len(visible)]:
            name = f'{trial["arm"]}-{trial["seed"]}'
            folder = args.output / name
            if (folder / "complete.json").exists():
                outputs.append(accept(folder, trial, bundle))
                continue
            if folder.exists():
                folder.rename(folder.with_name(f".failed-{name}-{uuid.uuid4().hex[:8]}"))
            cmd = [sys.executable, "-u", "-B", str(SCRIPT), "train", "--bundle", str(args.bundle),
                   "--output", str(folder)]
            for key, value in {**common, **trial}.items():
                if value is not False:
                    cmd.append("--" + key.replace("_", "-"))
                if value is not True and value is not False:
                    cmd.append(str(value))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible[rank], OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            with (log_dir / f"{name}-{uuid.uuid4().hex[:8]}.log").open("x") as log:
                subprocess.run(cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
            outputs.append(accept(folder, trial, bundle))
            print(f"Finished {name} on device {visible[rank]}", flush=True)
        return outputs

    began = monotonic()
    actual = []
    with ThreadPoolExecutor(max_workers=len(visible)) as pool:
        futures = [pool.submit(run_device, rank) for rank in range(min(len(visible), len(trials)))]
        for future in as_completed(futures):
            actual.extend(future.result())
    if (len(actual) != len(trials) or len({row["exposure_sha256"] for row in actual}) != 1
            or len({row["scene_exposures"] for row in actual}) != 1 or len({row["spec"]["input_width"] for row in actual}) != 1):
        raise ValueError("Matched trial grid violated the common exposure or architecture contract")
    output = args.output / "complete.json"
    result = {**grid, "status": "complete", "input_width": actual[0]["spec"]["input_width"],
              "exposure_sha256": actual[0]["exposure_sha256"], "scene_exposures_per_trial": actual[0]["scene_exposures"],
              "elapsed_this_launch_s": monotonic() - began,
              "completed_trials": sorted(actual, key=lambda row: (row["seed"], row["arm"]))}
    if not output.exists():
        write_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", type=int, choices=(1, 16), default=16)
    args = parser.parse_args()
    args.config = args.config.resolve()
    args.bundle = runtime_path(args.bundle)
    args.output = runtime_path(args.output)
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / ".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)


if __name__ == "__main__":
    main()
