"""Run either a one-card evaluator smoke or the complete NAVTEST protocol."""

import argparse
import os
from pathlib import Path

import run_evaluation


def evaluate(checkpoint, epoch, output, smoke=False):
    task = Path(__file__).resolve().parents[1]
    batch4 = Path(os.environ["BATCH4"])
    root = task / "work/evaluation"
    (root / "runtime/mpl").mkdir(parents=True, exist_ok=True)
    for name, source in {"index": batch4 / "selection/index", "code": task / "code"}.items():
        link = root / name
        if not link.is_symlink():
            link.symlink_to(source, target_is_directory=True)
        if link.resolve() != source:
            raise RuntimeError(f"Unexpected evaluation input: {link}")
    run_evaluation.SEL = root
    return run_evaluation.run("edge-frozen-vision", epoch, checkpoint, "TEST", output,
                             workers_per_card=1 if smoke else 4, smoke=smoke, seed=20261121)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true", required=True)
    args = parser.parse_args()
    print(evaluate(args.checkpoint, 0, args.output, smoke=True), flush=True)
