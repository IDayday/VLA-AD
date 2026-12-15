"""Reuse the frozen team NavSafe runner with the selected-plan memory policy."""

import argparse
from pathlib import Path
from runpy import run_path
import signal
import sys

from common import ROOT


HERE = Path(__file__).resolve().parent
BENCH = ROOT / "benchmarks"
sys.path.append(str(BENCH))
legacy = run_path(str(BENCH / "navsafe_run.py"), run_name="edge_inertial_navsafe_core")

# The legacy rank launcher invokes this proxy on each GPU to preserve its driver module.
legacy["navsafe"].__globals__.update(HERE=HERE, __file__=str(Path(__file__).resolve()))


def navsafe(checkpoint, output, smoke):
    return legacy["navsafe"](checkpoint, output, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("rank", type=int)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, legacy["stop_rank"])
    legacy["run_rank"](args.checkpoint, args.output, args.rank)
