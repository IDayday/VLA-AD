"""Author-side follow-up. Runs from an extracted original anonymous reproduction bundle."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

METHODS = ("joint_gbs_768", "spread_paid_768")
OUTCOMES = ("unrestricted", "progress_restricted")
NEW = "spread_with_joint_closure_768"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        require(path.read_text() == data, f"Completed artifact differs: {path.name}")
        return
    with path.open("x") as stream:
        stream.write(data)


def packet(board, split, i):
    return {**{k: board[f"{split}_{part}"][i] for k, part in [("local_paths", "paths"), ("displacement", "disp"),
                                                            ("eligible", "eligible"), ("aliases", "aliases")]},
            "canonical_slots": np.flatnonzero(board[f"{split}_canonical"][i]).tolist()}


def exact_closure(models, purchased, bits, canonical, initial):
    """Condition on the fixed purchased bits even when another purchase already entailed them."""
    origins = np.where((initial >= 0) & canonical[:, None, :], 3, 0).astype(np.int8)
    labels = np.where(origins > 0, initial, -1).astype(np.int8)
    redundant = 0
    for i, model in enumerate(models):
        slots = np.flatnonzero(canonical[i])
        state = model.start()
        for a, w in np.argwhere(purchased[i][:, slots].T):
            s = slots[a]
            if not state.unknown[a, w]:
                redundant += 1
                require(state.can1[a, w] == bits[i, w, s], "A paid bit conflicts with the public closure")
            state, _ = state.observe(int(w), int(a), bool(bits[i, w, s]))
            require(state is not None, "Fixed paid labels exhausted the public support")
        forced = ~state.unknown.T
        for a, s in enumerate(slots):
            newly = forced[:, a] & (origins[i, :, s] == 0)
            labels[i, newly, s] = state.can1[a, newly]
            origins[i, newly, s] = 2
    require(np.array_equal(labels[purchased], bits[purchased]), "Closure disagrees with an observed bit")
    origins[purchased] = 1
    return labels, origins, redundant


def outcomes(board, picks, allowed, truth):
    from endpoints import bootstrap

    progress = board["test_progress"]
    row = np.arange(len(progress))
    summarize = bootstrap(board["test_recordings"])
    decisions = {kind: {k: p for k, p in policies.items()} for kind, policies in picks.items()}
    real = truth.mean(axis=1)
    def progress_first(mask, slow=False):
        rank = progress if slow else -progress
        return np.lexsort((np.broadcast_to(np.arange(10), progress.shape), np.where(mask, rank, np.inf)), axis=1)[:, 0][None, :]

    for kind, mask in allowed.items():
        decisions[kind]["fastest"] = progress_first(mask)
        decisions[kind]["slowest"] = progress_first(mask, slow=True)
        decisions[kind]["oracle"] = np.lexsort((np.broadcast_to(np.arange(10), progress.shape), -progress,
                                                  np.where(mask, real, np.inf)), axis=1)[:, 0][None, :]
    stats, diffs = {}, {}
    for kind, policies in decisions.items():
        vals, stats[kind] = {}, {}
        for method, choices in policies.items():
            aliased = board["test_aliases"][row, choices]
            require(choices.shape[1] == len(row) and allowed[kind][row, aliased].all(), f"Ineligible choice {method}/{kind}")
            fail = real[row, choices]
            vals[method] = fail.mean(axis=0)
            stats[kind][method] = {"failure": summarize(vals[method]), "forward_x_m": summarize(progress[row, choices].mean(axis=0)),
                                   "meets_floor": summarize(board["test_feasible"][row, aliased].mean(axis=0)),
                                   "failures_across_streams": int(round(6 * fail.sum())),
                                   "worlds_across_streams": int(6 * choices.size), "training_streams": len(choices)}
        diffs[kind] = {f"{method}_minus_{base}": summarize(value - vals[base]) for method, value in vals.items()
                       for base in METHODS if method != base}
    return stats, diffs, decisions


def analyze(bundle, output, workers):
    sys.path.insert(0, str(bundle))
    from model import predict_student, progress_sets, public_features, rank_slots, standardization

    data_path = bundle / "board.npz"
    with np.load(data_path, allow_pickle=False) as source:
        # The frozen purchase mask and recorded purchases are the only supervision used in the refit.
        a = {k: source[k] for k in source.files if k not in {"test_truth", "train_truth"}}
    train = a["train_features"]
    test = a["test_features"]
    recordings = a["test_recordings"]
    train_masks, test_public = a["train_canonical"], a["test_canonical"]
    require(train.shape == (90, 6, 10, 53) and test.shape == (67, 6, 10, 53) and len(np.unique(recordings)) == 33,
            "Unexpected frozen cohort or features")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        public = [packet(a, split, i) for split, shape in [("train", train), ("test", test)] for i in range(len(shape))]
        state = list(pool.map(public_features, public, chunksize=2))
    source_geometry, target_geometry = state[:len(train)], state[len(train):]
    require(np.allclose(np.stack([x[0] for x in source_geometry]), train, rtol=0, atol=1e-12)
            and np.allclose(np.stack([x[0] for x in target_geometry]), test, rtol=0, atol=1e-12), "Public feature recomputation mismatch")
    training_initial = np.stack([q[1] for q in source_geometry])
    models = [q[-1] for q in source_geometry]
    stored_origin = a["origins__spread_paid_768"]
    paid = stored_origin == 1
    recorded = a["labels__spread_paid_768"]
    require(paid.shape == (16, 90, 6, 10) and np.all(paid.sum(axis=(1, 2, 3)) == 768)
            and np.all(paid.any(axis=(2, 3))) and np.isin(recorded[paid], [0, 1]).all()
            and np.isin(stored_origin, [0, 1, 3]).all(), "The original 16 purchase masks must charge exactly 768 cells across all 90 anchors")
    feasible, effective = progress_sets(a["test_progress"], test_public)
    require(np.array_equal(feasible, a["test_feasible"]), "Progress eligibility differs from the original lock")
    permitted = dict(zip(OUTCOMES, (test_public, effective)))
    center, scales = standardization(train, train_masks)
    x, held = (train - center) / scales, (test - center) / scales
    labels, origins, audit_redundant = [], [], []
    predictions = {kind: {k: a[f"{name}__{k}"] for k in METHODS} for kind, name in zip(OUTCOMES, ("picks", "restricted"))}
    folded = []
    for mask, bits in zip(paid, recorded):
        y, provenance, redundant = exact_closure(models, mask, bits, train_masks, training_initial)
        require(np.array_equal(provenance == 1, mask), "Source purchase mask changed")
        _, p = predict_student(x, y, held, a["test_initial"], a["test_progress"], test_public)
        labels.append(y)
        origins.append(provenance)
        audit_redundant.append(redundant)
        folded.append(p)
    score_arrays = np.stack(folded)
    for kind, mask in permitted.items():
        predictions[kind][NEW] = np.stack([rank_slots(p, a["test_progress"], mask) for p in score_arrays])
        predictions[kind]["geometry_marginal"] = rank_slots(test[..., -1], a["test_progress"], mask)[None, :]
    output.mkdir(parents=True, exist_ok=True)
    write(output / "posthoc-choices.json", {"source_board_sha256": digest(data_path), "modes":
          {arm: {mode: pick.tolist() for mode, pick in rows.items()} for arm, rows in predictions.items()}})

    # Confirmation truth is read only after the new predictions are materialized. This is an already-known holdout.
    with np.load(data_path, allow_pickle=False) as source:
        y_train, y_test = source["train_truth"], source["test_truth"]
    audits = []
    for seed, y, provenance, redundant in zip(a["seeds"], labels, origins, audit_redundant):
        errors = (provenance > 0) & (y != y_train)
        closed = (provenance > 0).sum(axis=(1, 2)) == 6 * train_masks.sum(axis=1)
        audits.append({"seed": int(seed), "paid": int((provenance == 1).sum()), "new_inferred": int((provenance == 2).sum()),
                       "initial_free": int((provenance == 3).sum()), "known": int((provenance > 0).sum()),
                       "anchors_fully_closed": int(closed.sum()), "anchors_with_new_inferences": int((provenance == 2).any(axis=(1, 2)).sum()),
                       "paid_already_implied_in_slot_major_check": int(redundant), "errors": int(errors.sum()),
                       "certified_errors": int((errors & (provenance > 1)).sum()), "false_safe": int((errors & (y == 0)).sum())})
    estimates, diffs, choices = outcomes(a, predictions, permitted, y_test)
    original = json.loads((bundle / "endpoints.json").read_text())["modes"]
    for method in METHODS:
        for kind in OUTCOMES:
            require(estimates[kind][method]["failure"] == original[method][kind]["failure"], "Locked baseline failed exact endpoint replay")
    require(all(e["errors"] == 0 and e["paid"] == 768 for e in audits), "A fixed-budget hard label fails the native audit")
    with (output / "posthoc-numerical.npz").open("wb") as stream:
        np.savez_compressed(stream, purchased=paid, labels=np.stack(labels), origins=np.stack(origins),
                            geometry_risk=test[..., -1], new_risk=score_arrays, **{f"{k}__{m}": ps for k, choices_k in choices.items() for m, ps in choices_k.items()})
    source_cells = int(6 * train_masks.sum())
    means = {k: float(np.mean([r[k] for r in audits])) for k in audits[0] if k != "seed"}
    result = {"status": "accepted", "setting": "author-only post-hoc reuse of a previously evaluated confirmation board",
              "board_sha256": digest(data_path), "source_anchors": 90, "source_cells": source_cells, "train_recordings": 13,
              "confirmation_anchors": 67, "confirmation_recordings": 33, "worlds_per_anchor": 6, "chosen_worlds_per_stream": 402,
              "new_native_queries": 0, "feature_dimensions": 53, "n_training_streams": 16, "progress_floor": .8,
              "mean_source_audit": means, "hard_coverage": means["known"] / source_cells,
              "paid_only_hard_coverage": 768 / source_cells, "per_stream_source_audit": audits,
              "estimates": estimates, "paired_recording_differences": diffs,
              "frozen_baselines_exactly_reproduced": list(METHODS),
              "outputs_sha256": {name: digest(output / name) for name in ["posthoc-choices.json", "posthoc-numerical.npz"]}}
    write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True, type=Path, help="extracted original anonymous numerical bundle")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", default=4, type=int)
    args = p.parse_args()
    result = analyze(args.bundle.resolve(), args.output.resolve(), args.workers)
    print(json.dumps({"status": result["status"], "board_sha256": result["board_sha256"], "confirmation_anchors": 67}))
