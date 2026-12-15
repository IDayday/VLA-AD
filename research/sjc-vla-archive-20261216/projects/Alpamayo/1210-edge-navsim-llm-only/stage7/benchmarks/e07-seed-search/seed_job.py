"""Evaluate a seed using the accepted epoch-seven protocol."""
import argparse
import os
from pathlib import Path

from panel import CHECKPOINT, EPOCH, check_checkpoint, navhard, navtest, require_node
from poollib.common import atomic

ROOT = Path(__file__).resolve().parent
EVALUATORS = {"navtest": navtest, "navhard": navhard}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "run"))
    parser.add_argument("benchmark", choices=EVALUATORS)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    check_checkpoint()
    smoke = args.action == "smoke"
    if smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        require_node()
    name = f"{args.benchmark}-s{args.seed}"
    out = ROOT / ("dsw" if smoke else "runs") / name
    result = EVALUATORS[args.benchmark](args.seed, out, smoke)
    receipt = dict(result, status="PASS", epoch=EPOCH, seed=args.seed, checkpoint=str(CHECKPOINT),
                   output=str(out))
    atomic(ROOT / "records" / f"{'dsw-' if smoke else ''}{name}.json", receipt)
    print(name, "PASS", receipt["coverage"], flush=True)


if __name__ == "__main__":
    main()
