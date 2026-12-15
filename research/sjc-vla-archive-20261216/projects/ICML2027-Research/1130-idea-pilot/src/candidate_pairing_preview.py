"""Measure TRAIN conditional variance for score-free permutations of a fixed candidate pool."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from build_candidate_bank import AXES, OUTPUT, PILOT, chosen_shards, require, write_json


NAMES = ("same_seed", "matched_xy", "sorted_terminal_distance", "independent")
POOL_SIZE = len(AXES["seeds"])


def choose_permutations(trajectories):
    """Return IL and RL indices, with each candidate appearing exactly once."""
    il_xy, rl_xy = trajectories.astype(np.float64).transpose(1, 0, 2, 3, 4)[..., :2]
    cost = np.linalg.norm(il_xy[:, :, None] - rl_xy[:, None, :], axis=-1).mean(axis=-1)
    rows = np.broadcast_to(np.arange(POOL_SIZE), cost.shape[:2])
    cols = np.stack([linear_sum_assignment(scene_cost)[1] for scene_cost in cost])
    il_order = np.argsort(np.linalg.norm(il_xy[:, :, -1], axis=-1), axis=1, kind="stable")
    rl_order = np.argsort(np.linalg.norm(rl_xy[:, :, -1], axis=-1), axis=1, kind="stable")
    return {
        "same_seed": (rows, rows),
        "matched_xy": (rows, cols),
        "sorted_terminal_distance": (il_order, rl_order),
    }, cost


def evaluate(bank, shards):
    candidate_root = bank / "candidates/TRAIN"
    score_root = bank / "scores/TRAIN"
    shards = chosen_shards(candidate_root, shards)
    sum_sample_variance = Counter()
    sum_distance = Counter()
    varied = Counter()
    scene_count = 0
    utility_sum = np.zeros(2)
    sum_full_gain = 0.0
    beat_same_seed = Counter()
    worse_same_seed = Counter()
    for shard in shards:
        with np.load(candidate_root / f"{shard}.npz", allow_pickle=False) as candidate:
            tokens = candidate["token"]
            permutations, cost = choose_permutations(candidate["trajectory"])
        # Decide every pair on trajectory geometry before opening the frozen outcome array.
        with np.load(score_root / f"{shard}.npz", allow_pickle=False) as score_file:
            require(np.array_equal(tokens, score_file["token"]) and
                    all(np.array_equal(score_file[key], value) for key, value in AXES.items()),
                    f"Score key mismatch in {shard}")
            il, rl = (score_file["score"] * 100).transpose(1, 0, 2)
        scene_count += len(tokens)
        utility_sum += np.asarray([il.sum(), rl.sum()]) / POOL_SIZE
        full_gain = rl.mean(axis=1) - il.mean(axis=1)
        sum_full_gain += full_gain.sum()
        slice_variances = {"independent": il.var(axis=1, ddof=1) + rl.var(axis=1, ddof=1)}
        sum_distance["independent"] += cost.mean(axis=(1, 2)).sum()
        row = np.arange(len(tokens))[:, None]
        for name, (il_index, rl_index) in permutations.items():
            delta = rl[row, rl_index] - il[row, il_index]
            require(np.allclose(delta.mean(axis=1), full_gain, rtol=0, atol=1e-13),
                    f"Marginal mean changed in {shard} for {name}")
            slice_variances[name] = delta.var(axis=1, ddof=1)
            sum_distance[name] += cost[row, il_index, rl_index].mean(axis=1).sum()
            varied[name] += np.count_nonzero(np.any(rl_index != il_index, axis=1))
        for name, values in slice_variances.items():
            sum_sample_variance[name] += values.sum()
            difference = values - slice_variances["same_seed"]
            beat_same_seed[name] += np.count_nonzero(difference < -1e-10)
            worse_same_seed[name] += np.count_nonzero(difference > 1e-10)
    require(scene_count > 0, "No scored TRAIN scenes loaded")
    result = {}
    for name in NAMES:
        sample_variance = sum_sample_variance[name] / scene_count
        result[name] = {
            "mean_paired_distance_m": sum_distance[name] / scene_count,
            "scenes_with_pairing_changed_from_same_seed": None if name == "independent" else int(varied[name]),
            "scenes_lower_variance_than_same_seed": int(beat_same_seed[name]),
            "scenes_higher_variance_than_same_seed": int(worse_same_seed[name]),
            "conditional_variance_pp2": {
                str(k): (1 - k / POOL_SIZE) * sample_variance / k for k in range(1, POOL_SIZE + 1)
            },
        }
    return {
        "split": "TRAIN", "scenes": scene_count, "shards": shards, "pool_size_per_head": POOL_SIZE,
        "mean_pdms_pp": dict(zip(("il", "rl"), (utility_sum / scene_count).tolist())),
        "mean_full_pool_rl_minus_il_pp": sum_full_gain / scene_count,
        "methods": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=OUTPUT)
    parser.add_argument("--shards", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    require(PILOT in output.parents, f"Output must be within {PILOT}")
    result = evaluate(args.bank, args.shards)
    write_json(output, result)
    print(f"TRAIN: {result['scenes']} scenes, results at {output}", flush=True)


if __name__ == "__main__":
    main()
