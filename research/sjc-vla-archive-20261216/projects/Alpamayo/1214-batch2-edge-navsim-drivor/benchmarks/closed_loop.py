"""Run a selected checkpoint in one frozen closed-loop benchmark."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import time

from poollib.common import atomic, read
from poollib.monitor import progress
from select_checkpoint import ROOT, SEED


HERE = Path(__file__).resolve().parent
from assets import CHECKPOINT as BACKBONE


HUGSIM = Path("/mnt/data/hugsim/eval-ppu22")
TEAM = Path("/mnt/data/alpasim/0.197.0-ppu22")
NSMOKE = "kitti360/scene-10320_10520-easy-00"


def hugsim(checkpoint, output, smoke):
    command = [HUGSIM / "fast4", "--output", output, "--seed", SEED, "--checkpoint", checkpoint,
               "--driver", HERE / "hugsim_actor.py", "--driver-python", HERE / "hugsim_actor.sh"]
    if smoke:
        command.extend(("--scenario", NSMOKE))
    count = 1 if smoke else 436
    with (output.parent / "launcher.log").open("ab") as log:
        with subprocess.Popen(list(map(str, command)), stdout=log, stderr=subprocess.STDOUT) as worker:
            try:
                while worker.poll() is None:
                    done = sum(1 for _ in (output / "episodes").rglob("COMPLETE.json"))
                    if not smoke:
                        progress(min(done, count), count, "HUGSIM fast4")
                    time.sleep(10)
            finally:
                if worker.poll() is None:
                    worker.terminate()
            if worker.returncode:
                raise subprocess.CalledProcessError(worker.returncode, worker.args)
    cfg = read(output / "run.json")
    result = read(output / "summary.json")
    assert (cfg["controller"], cfg["seed"], cfg["checkpoint"], cfg["lanes_per_card"]) == (
        "corrected_heading_v1", SEED, str(checkpoint), 4)
    assert result["mode"] == "fast4" and result["count"] == count and set(result["scores"]) == set(cfg["scenes"])
    metadata = read(HUGSIM.parent / "metadata/scenarios.json")
    expected = {NSMOKE} if smoke else {row["scenario"].removesuffix(".yaml") for row in metadata}
    assert set(result["scores"]) == expected and len(expected) == count
    if not smoke:
        progress(count, count, "HUGSIM fast4")
    return dict(coverage=count, protocol="team_fast4_corrected_heading_v1", scores=result["mean"],
                team_receipt=str(output / "summary.json"))


def alpasim(checkpoint, output, smoke):
    view = output.parent / "model"
    view.mkdir(exist_ok=True)
    sources = {"state.pt": checkpoint / "state.pt", "accepted.json": checkpoint / "accepted.json",
               "config.json": BACKBONE / "config.json"}
    for name, source in sources.items():
        link = view / name
        if not link.is_symlink():
            link.symlink_to(source)
        assert link.resolve(strict=True) == source.resolve(strict=True)
    command = [TEAM / "single-eval/run", "--output", output, "--checkpoint", view, "--seed", SEED,
               "--driver-factory", HERE / "alpasim_factory.py", "--layout", "6/2/3"]
    if smoke:
        command.extend(("--limit", 1, "--steps", 32))
    with (output.parent / "launcher.log").open("ab") as log:
        subprocess.run(list(map(str, command)), check=True, stdout=log, stderr=subprocess.STDOUT)
    result = read(output / "result.json")
    proof = read(output / "checks/p00/verified.json")
    assert result["phase"] == "verified" and (proof["status"], proof["seed"], proof["candidates"],
             proof["model"]["checkpoint"], proof["navigation"]) == ("PASS", SEED, 1, str(view), "recorded")
    with (TEAM / "public/manifests/nurec-26.01-eval875.csv").open(newline="") as stream:
        roster = [row["clip_id"] for row in csv.DictReader(stream)]
    expected = set(roster[:1] if smoke else roster)
    assert len(proof["cases"]) == len(expected) == (1 if smoke else 875)
    assert {case["clip"] for case in proof["cases"]} == expected
    return dict(coverage=len(expected), protocol="team_single_eval_6_2_3", scores=result["metrics"],
                evaluator=proof["evaluator"], checkpoint_view=str(view), team_receipt=str(output / "result.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("hugsim", "alpasim", "navsafe"))
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    choice = read(args.selection)
    checkpoint = Path(choice["checkpoint"])
    proof = read(checkpoint / "accepted.json")
    assert (choice["status"], choice["seed"], choice["group"], choice["epoch"], choice["checkpoint_sha256"]) == (
        "PASS", SEED, proof["group"], proof["epoch"], proof["state_sha256"])
    if not args.smoke:
        slots = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        node = os.environ["COMPUTE_POOL_NODE"]
        assert len(slots) == len(set(slots)) == 16 and all(slots)
        assert node in read(ROOT / "records/admission.json")["navtest_allowed_nodes"]
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    simulation = args.output / "simulation"
    if args.kind == "navsafe":
        from navsafe_run import navsafe
        result = navsafe(checkpoint, simulation, args.smoke)
    else:
        result = {"hugsim": hugsim, "alpasim": alpasim}[args.kind](checkpoint, simulation, args.smoke)
    atomic(args.output / "accepted.json", dict(status="PASS", kind=args.kind, seed=SEED, checkpoint=str(checkpoint),
           group=choice["group"], epoch=choice["epoch"], checkpoint_sha256=choice["checkpoint_sha256"],
           proposal_count=64, evaluated_trajectories=1, seconds=time.monotonic() - start, **result))
    print(args.output / "accepted.json", flush=True)


if __name__ == "__main__":
    main()
