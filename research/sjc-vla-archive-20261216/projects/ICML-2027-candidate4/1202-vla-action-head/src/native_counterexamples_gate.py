"""Real native replay of the full 256 TRAIN-bank actions for two fixed scenes."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from features_data import TASK
from native_counterexamples_data import CLEAN, COHORT
import score_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--protocol", choices=("v1", "v2"), required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(TASK / "runtime") or not root.name.startswith("native_counterexamples"):
        raise ValueError("Use an isolated runtime/native_counterexamples* path")
    root.mkdir(exist_ok=True, parents=True)
    query = root / "vocabulary-queries.npz"
    with np.load(COHORT / "vocabulary-queries.npz", allow_pickle=False) as src:
        frozen = {key: src[key][[0, -1]] for key in ("tokens", "candidate_ids")}
    if query.exists():
        with np.load(query, allow_pickle=False) as existing:
            if any(not np.array_equal(existing[key], value) for key, value in frozen.items()):
                raise ValueError("Existing gate query changed")
    else:
        np.savez(query, **frozen)
    score_candidates.native.TASK = root
    cmd = [__file__, "--split", "TRAIN", "--protocol", args.protocol, "--input", str(query),
           "--bank", str(CLEAN / "BANK.npz"), "--output", str(root / args.protocol),
           "--workers", "1", "--verify-per-scene", "3"]
    with patch.object(sys, "argv", cmd):
        score_candidates.main()


if __name__ == "__main__":
    main()
