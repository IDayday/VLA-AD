"""Replay a fixed recorded TRAIN action bank with isolated native reactive imports."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np

from navhard_six_drivor_source_native import atomic_file, source_one


def replay(pack, output, workers):
    import score_policies as evaluator
    from score_navsim import BINDING, load_cohort

    with np.load(pack, allow_pickle=False) as source:
        tokens = source["tokens"].tolist()
        poses = source["poses"]
    evaluator.initialize(output.parent, "navhard")
    world = load_cohort(BINDING.read_bytes(), "TRAIN")
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        result = list(pool.map(source_one, [(t, world[t], p) for t, p in zip(tokens, poses, strict=True)]))
    index = evaluator.V2_METRICS.index("score_no_ec")
    metric = np.stack([r[0] for r in result])[:, :, index] * 100
    atomic_file(output, lambda f: np.savez(f, tokens=tokens, score=metric, distinct=[r[2] for r in result]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    replay(args.pack, args.output, args.workers)
