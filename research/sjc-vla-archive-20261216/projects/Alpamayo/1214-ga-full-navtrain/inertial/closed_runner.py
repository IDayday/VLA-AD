"""Run a selected inertial policy in a closed-loop simulator."""

import argparse
import os
from pathlib import Path
import sys
import time

from common import ROOT, SEED, atomic, read


HERE = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "benchmarks"))
import closed_loop
from navsafe_proxy import navsafe


def run(kind, selection, output, smoke):
    choice = read(selection)
    checkpoint = Path(choice["checkpoint"])
    proof = read(checkpoint / "accepted.json")
    assert (choice["status"], choice["seed"], choice["group"], choice["epoch"], choice["checkpoint_sha256"]) == (
        "PASS", SEED, proof["group"], proof["epoch"], proof["state_sha256"])
    if not smoke:
        mask = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        assert len(mask) == len(set(mask)) == 16 and all(mask)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    closed_loop.HERE = HERE
    simulator = {"hugsim": closed_loop.hugsim, "navsafe": navsafe, "alpasim": closed_loop.alpasim}[kind]
    score = simulator(checkpoint, output / "simulation", smoke)
    atomic(output / "accepted.json", dict(status="PASS", kind=kind, seed=SEED, checkpoint=str(checkpoint),
           group=choice["group"], epoch=choice["epoch"], checkpoint_sha256=choice["checkpoint_sha256"],
           policy="causal-inertial-lambda1", seconds=time.monotonic() - started, **score))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("hugsim", "navsafe", "alpasim"))
    p.add_argument("selection", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.kind, a.selection.resolve(strict=True), a.output.resolve(), a.smoke)
