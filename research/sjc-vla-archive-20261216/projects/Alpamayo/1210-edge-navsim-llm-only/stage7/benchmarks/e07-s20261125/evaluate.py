"""Run the frozen epoch-seven benchmark protocol with seed 20261125."""
import argparse
import os
from pathlib import Path

from panel import CHECKPOINT, EPOCH, check_checkpoint, navhard, navtest, require_node
from poollib.common import atomic

ROOT = Path(__file__).resolve().parent
SEED = 20261125
EVALUATORS = {"navtest": navtest, "navhard": navhard}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "run"))
    parser.add_argument("benchmark", choices=EVALUATORS)
    args = parser.parse_args()
    check_checkpoint()
    smoke = args.action == "smoke"
    if smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        require_node()
    out = ROOT / ("dsw" if smoke else "runs") / args.benchmark
    result = EVALUATORS[args.benchmark](SEED, out, smoke)
    receipt = dict(result, status="PASS", epoch=EPOCH, seed=SEED, checkpoint=str(CHECKPOINT),
                   output=str(out))
    name = f"dsw-{args.benchmark}" if smoke else args.benchmark
    atomic(ROOT / "records" / f"{name}.json", receipt)
    print(name, SEED, "PASS", receipt["coverage"], flush=True)


if __name__ == "__main__":
    main()
