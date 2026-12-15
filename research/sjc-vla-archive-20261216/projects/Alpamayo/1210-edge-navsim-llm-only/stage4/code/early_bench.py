"""Run NAVHARD and corrected-heading HUGSIM with accepted epoch-4 weights."""

import argparse
import json
import os
import subprocess
import sys
from types import SimpleNamespace

from benchmark_inputs import EPOCH, RECORDS, ROOT, SEEDS, VARIANTS, require_worker, weights
from native_agent import EARLY, load_module
from stage2_job import read, stamp, write


def paths():
    home = ROOT / "runtime/early"
    home.mkdir(parents=True, exist_ok=True)
    for leaf in ("navhard_predict.py", "navhard_score.py", "hugsim_run.py"):
        target = (EARLY if leaf == "navhard_score.py" else ROOT / "code") / leaf
        link = home / leaf
        try:
            link.symlink_to(target)
        except FileExistsError:
            if not link.is_symlink() or link.resolve() != target.resolve():
                raise RuntimeError(f"Unexpected benchmark runtime path: {link}")
    return home


def smoke(kind, checkpoint, variant, seed, home, output, controller, driver):
    output.mkdir(parents=True, exist_ok=True)
    if kind == "navhard":
        prediction = [driver, "-B", home / "navhard_predict.py", checkpoint, output, variant, str(seed), "--smoke"]
        scoring = [sys.executable, "-B", home / "navhard_score.py", output, str(seed), "--workers", "1", "--smoke"]
        for command in (prediction, scoring):
            subprocess.run(list(map(str, command)), check=True)
        result = read(output / "v2/accepted.json")
        if result["pairs"] != 1 or result["coverage"] < 2:
            raise RuntimeError("The NAVHARD smoke requires a complete two-stage pair")
    else:
        for action in ("rank", "aggregate"):
            command = [sys.executable, "-B", home / "hugsim_run.py", action, checkpoint, output, str(seed), controller, "--smoke"]
            subprocess.run(list(map(str, command)), check=True)
        result = read(output / "episode-acceptance.json")
        if result["coverage"] != 1 or result["controller"] != controller:
            raise RuntimeError("The HUGSIM corrected-heading smoke requires a complete episode")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("navhard", "hugsim"))
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("seed", choices=SEEDS, type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    host = require_worker(args.smoke)
    os.environ["SFT_BENCHMARK_VARIANT"] = args.variant
    home = paths()
    checkpoint = weights(args.variant)
    controller = "corrected_heading_v1" if args.kind == "hugsim" else None
    paths_module = load_module("batch4_early_benchmark", EARLY / "run.py")
    paths_module.ROOT = home
    prefix = f"dsw-{args.kind}" if args.smoke else args.kind
    output = ROOT / "runs" / prefix / args.variant / str(args.seed)
    if args.smoke:
        result = smoke(args.kind, checkpoint, args.variant, args.seed, home, output, controller, paths_module.DRIVER)
    else:
        paths_module.output = lambda *arg, **kwargs: output
        context = SimpleNamespace(kind=args.kind, group=args.variant, epoch=EPOCH, seed=args.seed,
                                  checkpoint=checkpoint, controller=controller)
        paths_module.run(context)
        result = read(output / "accepted.json")
        expected = 5912 if args.kind == "navhard" else 436
        if result["coverage"] != expected:
            raise RuntimeError(f"Incomplete {args.kind} coverage")
        if args.kind == "navhard" and result["pairs"] != 225:
            raise RuntimeError("NAVHARD must use all 225 official pairs")

    row = {**result, "status": "PASS", "variant": args.variant, "epoch": EPOCH, "node": host,
           "checkpoint": str(checkpoint), "accepted_at": stamp(), "output": str(output)}
    write(RECORDS / f"{prefix}-{args.variant}-{args.seed}.json", row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
