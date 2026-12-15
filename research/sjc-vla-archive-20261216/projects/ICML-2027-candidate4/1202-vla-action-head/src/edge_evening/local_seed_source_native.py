"""Send the already locked common source C panel to the native scoring library."""

import argparse
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import local_seed_robustness as study


def native():
    sys.path.insert(0, str(study.TASK / "src"))
    import score_policies

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", required=True, choices=("TRAIN",))
    ap.add_argument("--protocol", required=True, choices=("v1", "v2"))
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--verify-scenes", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--predictions", action="append", required=True)
    args = ap.parse_args()
    folder = study.home("confirm")
    if args.panel.resolve() != folder / "tokens.npz" or not args.output.resolve().is_relative_to(folder):
        raise ValueError("Only the previously registered C panel and isolated destination are allowed")
    for item in args.predictions:
        key, p = item.split("=", 1)
        if Path(p).resolve() != folder / (key+".json"):
            raise ValueError("The source C predictions must come from the registered common panel")
    score_policies.evaluate(SimpleNamespace(**vars(args), smoke=False))


def source(protocol):
    execute = subprocess.run

    def launch(argv, **kwargs):
        command = list(argv)
        if len(command) > 2 and Path(command[2]).name == "score_policies.py":
            command[2:3] = [str(Path(__file__).resolve()), "train-native"]
        return execute(command, **kwargs)

    with patch.object(subprocess, "run", launch):
        study.score("confirm", protocol)


if __name__ == "__main__":
    if sys.argv[1] == "train-native":
        del sys.argv[1]
        native()
    else:
        source(sys.argv[1])
