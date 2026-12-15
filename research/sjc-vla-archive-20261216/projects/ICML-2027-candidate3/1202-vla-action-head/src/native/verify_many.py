"""Audit the shared-cache evaluator against independent native scoring calls."""

import argparse
from pathlib import Path
from statistics import median
from time import monotonic

import score
import score_many
import numpy as np


def compare(got, expected):
    if got.keys() != expected.keys():
        raise ValueError("Unexpected row fields")
    for name in got:
        if isinstance(got[name], (np.ndarray, float, np.floating)):
            np.testing.assert_array_equal(got[name], expected[name], err_msg=name)
        elif got[name] != expected[name]:
            raise ValueError(f"Mismatched {name}")


def audit(args, jobs, mapping, repetitions):
    runtime = score.TASK / "cache/native/runtime"
    score_many.initialize(args.version, args.split, runtime)

    def run_separate():
        separate = []
        for policy in range(len(jobs[0][2])):
            rows = []
            for token, case, plans in jobs:
                step, poses, _ = plans[policy]
                score.trajectory_sampling = score_many.grids[step]
                rows.append(score.score_token((token, case, poses[None], args.version, args.split, False, 0))[0])
            separate.append(rows)
        return separate

    # Warm imports, first map loads and both scoring paths before timing.
    score_many.evaluate_block(jobs[:1], args.version, args.split)
    batches, singles = [], []
    shared = separate = stats = None
    for i in range(repetitions):
        for name in (("shared", "separate") if i % 2 == 0 else ("separate", "shared")):
            begin = monotonic()
            if name == "shared":
                shared, stats = score_many.evaluate_block(jobs, args.version, args.split)
                batches.append(monotonic() - begin)
            else:
                separate = run_separate()
                singles.append(monotonic() - begin)
    for policy in range(len(separate)):
        rows = []
        for (_, unique, assignment), row in zip(shared, separate[policy], strict=True):
            actual = dict(unique[assignment[policy][0]], candidate_id=0)
            compare(actual, row)
            rows.append(actual)
        left, aggregate = score.summary_frame(rows, args.version, args.split, mapping, False, False, fast_ec=True)
        right, other = score.summary_frame(separate[policy], args.version, args.split, mapping, False, False)
        if aggregate != other or not left.equals(right):
            raise ValueError("Official aggregate disagrees with separately decoded scenes")
    # Bench results contain no policy scores, including for NAVHARD engineering inputs.
    return {"split": args.split, "version": args.version, "policies": len(separate), "tokens": len(jobs),
            "raw_rows_equal": stats["policy_rows"], "official_aggregates_equal": len(separate),
            "shared_cache_loads": stats["cache_loads"], "otherwise_cache_loads": stats["policy_rows"],
            "shared_native_calls": stats["native_calls"], "otherwise_native_calls": stats["policy_rows"],
            "shared_seconds": batches, "separate_seconds": singles,
            "median_speedup": median(singles) / median(batches), "mapping_groups": len(mapping) if mapping is not None else None,
            "adjacent_pairs_per_policy": aggregate.get("adjacent_pairs"),
            "source_sha256": {"score": score.digest(Path(score.__file__)), "score_many": score.digest(Path(score_many.__file__)),
                              "verifier": score.digest(Path(__file__))}}


def main(args):
    if args.repeat < 1 or not args.output.resolve().is_relative_to(score.TASK / "evidence/native"):
        raise ValueError("Invalid verification destination or repetitions")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.split == "NAVHARD":
        cases, mapping, manifest = score.population(args.split, args.version)
        group, pairs = min(mapping.items(), key=lambda item: (len(item[1]), item[0]))
        mapping = {group: pairs}
        tokens = [*group, *[token for pair in pairs for token in pair]]
        # Deliberately fixed and non-model commands, testing path grouping and distinct speed/heading endpoints.
        longitudinal = np.arange(1, 41) / 10
        plan40 = np.stack((4 * longitudinal, 0.1 * longitudinal**2, 0.03 * longitudinal), axis=-1)
        plan8 = np.stack((3 * longitudinal, -0.2 * longitudinal**2, -0.07 * longitudinal), axis=-1)[4::5]
        plans = [(0.1, plan40, 1), (0.5, plan8, 2), (0.1, plan40, 1)]
        jobs = [(token, cases[token], plans) for token in tokens]
    else:
        args.cache_root = None
        cases, tokens, mapping, _ = score_many.select(args)
        _, arrays = score_many.predictions(args.predictions, cases, tokens)
        jobs = [(token, cases[token], [(step, plans[i], int(ids[i]) if ids is not None else None) for step, plans, ids in arrays])
                for i, token in enumerate(tokens)]
    summary = audit(args, jobs, mapping, args.repeat)
    score.dump(args.output / "parity.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1.1", "v2.2"), required=True)
    parser.add_argument("--split", choices=("TRAIN", "TUNE", "NAVHARD"), required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
