"""Evaluate the mixed-data checkpoint with the established NAVHARD pipeline."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from benchmark_inputs import SEEDS
from early_bench import paths, smoke
from native_agent import EARLY, load_module
from screen import read, write
from source_data import ROOT
from stage5_state import checkpoint_files, checkpoint_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("epoch", type=int)
    parser.add_argument("--smoke-checkpoint", type=Path)
    args = parser.parse_args()
    seed = SEEDS[0]
    epoch_dir = f"epoch-{args.epoch:02}"
    smoke_output = args.run / "smoke-navhard" / epoch_dir / str(seed)

    runner = load_module("batch4_navhard_runner", EARLY / "run.py")
    runner.ROOT = ROOT / "work/navhard-runtime-v2"
    runner.ROOT.mkdir(parents=True,exist_ok=True)
    upstream=paths()
    for leaf in ("navhard_predict.py","navhard_score.py"):
        link=runner.ROOT/leaf
        source = ROOT / "code/navhard_score_v2.py" if leaf == "navhard_score.py" else upstream / leaf
        if not link.exists(): link.symlink_to(source.resolve())
        assert link.resolve() == source.resolve()
    if args.smoke_checkpoint:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        result = smoke("navhard", args.smoke_checkpoint, "plain", seed, runner.ROOT,
                       smoke_output, None, runner.DRIVER)
        write(smoke_output / "accepted.json", {**result, "status": "PASS", "checkpoint": str(args.smoke_checkpoint)})
        return

    accepted = read(args.run / f"train/{epoch_dir}.json")
    checkpoint = Path(accepted["checkpoint"])
    steps = read(args.run / "roster-accepted.json")["optimizer_steps_per_epoch"]
    expected_step = args.epoch * steps
    files = checkpoint_receipt(checkpoint, 48)
    if ((accepted["status"], accepted["epoch"], accepted["step"], accepted["world_size"])
            != ("PASS", args.epoch, expected_step, 48) or files != accepted["files"]
            or set(files) != set(checkpoint_files(48))):
        raise ValueError(f"NAVHARD requires the accepted stage-six {epoch_dir} checkpoint")

    smoke_receipt = smoke_output / "accepted.json"
    if not smoke_receipt.is_file():
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(args.run), str(args.epoch),
                        "--smoke-checkpoint", str(checkpoint)], check=True)
    verified = read(smoke_receipt)
    if (verified["status"], verified["checkpoint"], verified["pairs"]) != ("PASS", str(checkpoint), 1):
        raise ValueError("NAVHARD same-checkpoint smoke is required")

    output = args.run / "navhard" / epoch_dir / str(seed)
    runner.output = lambda *positional, **keywords: output
    runner.run(SimpleNamespace(kind="navhard", group="plain", epoch=args.epoch, seed=seed,
                               checkpoint=checkpoint, controller=None))
    result = read(output / "accepted.json")
    if (result["coverage"], result["pairs"], result["seed"]) != (5912, 225, seed):
        raise ValueError("Incomplete NAVHARD coverage")
    write(args.run / f"navhard-{epoch_dir}-{seed}.json",
          {**result, "status": "PASS", "epoch": args.epoch, "step": expected_step,
           "checkpoint": str(checkpoint), "output": str(output)})


if __name__ == "__main__":
    main()
