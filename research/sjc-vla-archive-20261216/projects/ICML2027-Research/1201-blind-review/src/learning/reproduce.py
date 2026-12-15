"""Recompute the anonymous board, acquisition masks, choices, and endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from endpoints import endpoint_arrays
from model import BUDGETS, METHODS, SEEDS, labels_at, predict_student, prepared_test, prepared_train, progress_sets, randomized_orders, rank_slots, scene_order, standardization


def packet(a, split, i):
    return {"local_paths": a[f"{split}_paths"][i], "displacement": a[f"{split}_disp"][i], "eligible": a[f"{split}_eligible"][i],
            "aliases": a[f"{split}_aliases"][i], "canonical_slots": np.flatnonzero(a[f"{split}_canonical"][i]).tolist()}


def equal(actual, expected, key, atol=None):
    agree = np.array_equal(actual, expected) if atol is None else np.allclose(actual, expected, rtol=0, atol=atol)
    if not agree:
        raise ValueError(f"Did not reproduce {key}")


def main(folder, workers):
    with np.load(folder / "board.npz", allow_pickle=False) as stream:
        a = {k: stream[k] for k in stream.files}
    y = a["train_truth"]
    test_truth = a["test_truth"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train = list(pool.map(prepared_train, [(packet(a, "train", i), bit) for i, bit in enumerate(y)]))
        test = list(pool.map(prepared_test, [packet(a, "test", i) for i in range(len(test_truth))]))
    train_feat = np.stack([r["feat"] for r in train])
    train_mask = np.stack([r["mask"] for r in train])
    test_feat, initial, progress, canon = map(np.stack, zip(*test))
    feasible, allowed = progress_sets(progress, canon)
    for k, got in [("train_features", train_feat), ("train_canonical", train_mask), ("test_features", test_feat),
                   ("test_initial", initial), ("test_progress", progress), ("test_canonical", canon), ("test_feasible", feasible)]:
        equal(got, a[k], k, 1e-12 if k.endswith("features") else None)
    center, scale = standardization(train_feat, train_mask)
    x, held = (train_feat - center) / scale, (test_feat - center) / scale
    checked = 0

    def verify(name, j, labels, origins):
        nonlocal checked
        equal(labels, a[f"labels__{name}"][j], f"{name}[{j}] labels")
        equal(origins, a[f"origins__{name}"][j], f"{name}[{j}] provenance")
        pick, risk = predict_student(x, labels, held, initial, progress, canon)
        equal(pick, a[f"picks__{name}"][j], f"{name}[{j}] original")
        equal(rank_slots(risk, progress, allowed), a[f"restricted__{name}"][j], f"{name}[{j}] restricted")
        checked += 1

    for j, seed in enumerate(SEEDS):
        order = scene_order(a["train_recordings"], seed)
        equal(order, a["orders"][j], "recording-balanced order")
        spread = randomized_orders(train, seed)
        for budget in BUDGETS:
            for method in METHODS:
                key = f"{method}_{budget}"
                verify(key, j, *labels_at(train, y, order, method, budget, spread))
    for method in ["zero_paid", "full_supervision"]:
        verify(method, 0, *labels_at(train, y, a["orders"][0], method, 0))
    fixed = np.lexsort((np.arange(10), -a["train_progress"].mean(axis=0), y.mean(axis=(0, 1))))
    equal(fixed, a["fixed_order"], "source-only fixed order")
    equal(np.full((1, len(test_truth)), fixed[0]), a["picks__best_fixed"], "fixed original")
    equal(fixed[allowed[:, fixed].argmax(axis=1)][None, :], a["restricted__best_fixed"], "fixed restricted")
    modes = [f"{name}_{budget}" for budget in BUDGETS for name in METHODS] + ["zero_paid", "full_supervision", "best_fixed"]
    recomputed = endpoint_arrays(a, test_truth, modes)
    if recomputed != json.loads((folder / "endpoints.json").read_text()):
        raise ValueError("Dataset endpoint reproduction differed")
    print(json.dumps({"status": "accepted", "student_refits": checked, "worlds": 6, "confirmation_anchors": len(test_truth),
                      "training_anchors": len(y), "matches": ["public_features", "all_acquisition_labels_and_masks", "all_frozen_actions", "all_endpoints"]}, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    main(args.folder, args.workers)
