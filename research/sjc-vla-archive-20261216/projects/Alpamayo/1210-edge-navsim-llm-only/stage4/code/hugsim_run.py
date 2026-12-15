"""Use the historical corrected-heading simulator and this task's actor."""

import argparse
from pathlib import Path

from native_agent import EARLY, load_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rank", "aggregate"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("controller", choices=("corrected_heading_v1",))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    legacy = load_module("batch4_hugsim_run", EARLY / "hugsim_run.py")
    legacy.ROOT = Path(__file__).resolve().parent
    args.out.mkdir(parents=True, exist_ok=True)
    cases = legacy.cases_for(args.checkpoint, args.seed, args.controller, args.smoke)
    (legacy.run_rank if args.action == "rank" else legacy.aggregate)(args, cases)


if __name__ == "__main__":
    main()
