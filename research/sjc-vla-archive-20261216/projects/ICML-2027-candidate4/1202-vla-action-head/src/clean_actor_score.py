"""Read a frozen continuous TUNE prediction file with the pinned official scorer."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import score_navsim

from clean_actor_data import runtime_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=("v1", "v2"))
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = runtime_path(args.scratch)
    root.mkdir(parents=True, exist_ok=True)
    score_navsim.TASK = root
    score_navsim.evaluate(SimpleNamespace(
        protocol=args.protocol, split="TUNE", predictions=runtime_path(args.predictions),
        output=root / args.protocol, workers=args.workers, smoke=True,
    ))


if __name__ == "__main__":
    main()
