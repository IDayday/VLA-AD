"""Use only the current 2048 training rows to fit entropy-matched temperatures."""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import temperatures
from train_pairs import inputs


def observed(epoch):
    assert epoch == 100
    ids, pi = inputs(epoch)
    assert len(ids) == len(set(ids)) == 2048 and pi.shape == (2048, 8)
    pi = np.ascontiguousarray(pi, dtype=float)
    return pi, hashlib.sha256(pi.tobytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("bank", type=Path)
    args = p.parse_args()
    assert (
        Path(__import__("train_pairs").__file__).resolve().parent
        == args.study.parent.resolve() / "drivers" / args.study.name
    )
    with patch.object(temperatures, "observations", side_effect=observed):
        temperatures.analyze(args.study, args.bank, 1600, 100)
