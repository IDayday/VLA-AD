"""Compare feedback residual transfer against the same geometry, prior and paid labels."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from time import monotonic

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from archive_audit import BASELINE, PILOT, QWEN_COLUMNS, ROOT, archive, fingerprint, read_json, write_json


FEATURE_SOURCE = PILOT / "results/features/scene_features.sqlite3"
SALT = "icml27-native-label-transfer-v1"
SCORE_SCALE = 100
RADIUS = (.05, .10, .20, .30, .50, .75, 1.0)
AGREEMENT_ERROR = 1.0
PSEUDO_WEIGHT = .50
TRAIN_BOOTSTRAP_SEED = 20261201


def stable(kind, value):
    return hashlib.sha256(f"{SALT}/{kind}/{value}".encode()).hexdigest()


def history_features():
    history = {}
    dsn = f"{FEATURE_SOURCE.as_uri()}?mode=ro&immutable=1"
    with closing(sqlite3.connect(dsn, uri=True)) as db:
        it = db.execute("SELECT token,feature_json,audit_json FROM features")
        for token, raw, audit in it:
            signature = json.loads(audit)
            if not signature["camera_and_history_at_or_before_t0"] or not signature["complete_six"]:
                raise ValueError(f"Unverified time or menu for {token}")
            observation = json.loads(raw)
            clock = observation["history_2hz"]
            if len(clock) != 4 or clock[-1]["seconds_before"] != 0:
                raise ValueError(f"Invalid ego history for {token}")
            properties = ("x_forward", "y_left", "yaw_relative", "velocity_x", "velocity_y",
                          "acceleration_x", "acceleration_y")
            history[token] = observation["navigation_onehot"] + [row[k] for row in clock for k in properties]
    return history


def inputs(panel, history, offset):
    traces = panel["trajectory"]
    n, k = traces.shape[:2]
    base = traces[:, offset:offset+1]
    diff = traces - base
    diff[:, :, :, 2] = np.arctan2(np.sin(diff[:, :, :, 2]), np.cos(diff[:, :, :, 2]))
    disp = np.diff(traces[:, :, :, :2], axis=2, prepend=np.zeros((n, k, 1, 2)))
    speed = np.linalg.norm(disp, axis=-1) * 2
    circ = np.column_stack([np.asarray([history[t] for t in panel["token"]], dtype=np.float32)])
    if len(circ) != n:
        raise ValueError("Missing pre-action features for archived trajectory")
    distance = np.linalg.norm(traces[:, :, None, :, :2] - traces[:, None, :, :, :2], axis=-1).mean(-1)
    path = np.stack((traces[..., 0], traces[..., 1], np.sin(traces[..., 2]),
                     np.cos(traces[..., 2]), speed), axis=-1)
    endpoint = np.linalg.norm(traces[:, :, -1, :2], axis=-1)
    # No model ID input. Compared with a frozen model-identity selector explicitly.
    geom = np.concatenate((path.reshape(n, k, -1), diff.reshape(n, k, -1), distance.mean(2)[..., None],
                           endpoint[..., None], np.repeat(circ[:, None], k, axis=1)), axis=-1)
    return geom.astype(np.float32), distance, endpoint


def model():
    return HistGradientBoostingRegressor(max_iter=72, max_leaf_nodes=23, l2_regularization=1,
                                        min_samples_leaf=35, learning_rate=.09,
                                        early_stopping=False, random_state=TRAIN_BOOTSTRAP_SEED)


def fit_predict(x, y, weights, test):
    estimator = model()
    n, k, feature_count = x.shape
    mask = weights.ravel() > 0
    estimator.fit(x.reshape(n * k, feature_count)[mask], y.ravel()[mask], sample_weight=weights.ravel()[mask])
    return estimator, estimator.predict(test.reshape(-1, feature_count)).reshape(test.shape[:2])


def geometric_paid(distance, budget):
    n, k = distance.shape[:2]
    paid = np.zeros((n, k), dtype=bool)
    rows = np.arange(n)
    # Source-first query guarantees directly comparable paid anchors in both heads at B=2.
    paid[:, BASELINE] = True
    if budget == 2:
        other_head = distance[:, BASELINE, :3].argmax(1)
        paid[rows, other_head] = True
    return paid


def closest_paid(distance, paid):
    alt = np.where(paid[:, None], distance, np.inf)
    return alt.min(2), alt.argmin(2)


def transfer(prior, y, paid, peer):
    residual = np.where(paid, y - prior, 0.0)
    return np.clip(prior + np.take_along_axis(residual, peer, axis=1), 0, 100)


def learning_feature_source(panel):
    return {key: {str(t) for t in values} for key, values in panel.items()}


def interval(diff, drive):
    keys, group = np.unique(drive, return_inverse=True)
    totals = np.bincount(group, weights=diff)
    counts = np.bincount(group)
    random = np.random.default_rng(TRAIN_BOOTSTRAP_SEED)
    chosen = random.integers(len(keys), size=(4_000, len(keys)))
    boot = totals[chosen].sum(1) / counts[chosen].sum(1)
    return np.quantile(boot, [.025, .975]).tolist()


def summary(test, selectors, compare):
    scores = test["metrics"][..., 0] * SCORE_SCALE
    legal = test["metrics"][..., 1] == 1
    drives = test["drive"]
    chosen = {key: scores[np.arange(len(scores)), col] for key, col in selectors.items()}
    base = chosen[compare]
    fixed = selectors["strongest_fixed"]
    table = {}
    for key, col in selectors.items():
        score, delta = chosen[key], chosen[key] - base
        safe = legal[np.arange(len(scores)), col]
        ref_safe = legal[np.arange(len(scores)), fixed]
        table[key] = {"pdms": float(score.mean()), "delta_vs_strongest": float(delta.mean()),
                      "interval_vs_strongest_by_drive": interval(delta, drives),
                      "scenes_improve_1pp": int((delta >= 1).sum()), "scenes_harm_1pp": int((delta <= -1).sum()),
                      "less_than_one_nc": int((~safe).sum()), "collision_avoided_vs_strongest": int((safe & ~ref_safe).sum()),
                      "collision_introduced_vs_strongest": int((~safe & ref_safe).sum()),
                      "selection": {QWEN_COLUMNS[i]: int(n) for i, n in Counter(col).items()}}
    return table, chosen


def route_split(train):
    drives = sorted(set(train["drive"]), key=lambda d: stable("recording", d))
    counts = (int(round(len(drives) * .20)), int(round(len(drives) * .20)))
    split = {"prior": drives[:counts[0]], "calibration": drives[counts[0]:sum(counts)], "train": drives[sum(counts):]}
    return split, {role: np.isin(train["drive"], members) for role, members in split.items()}


def run(output, workers, budgets):
    train, test = archive("TRAIN"), archive("TUNE")
    assert not set(train["drive"]) & set(test["drive"]) and not set(train["token"]) & set(test["token"])
    history = history_features()
    math_receipt_start = monotonic()
    x, distance, endpoints = inputs(train, history, BASELINE)
    test_x, test_distance, test_endpoints = inputs(test, history, BASELINE)
    regions, masks = route_split(train)
    y = train["metrics"][..., 0] * SCORE_SCALE
    strongest = int(y[masks["prior"]].mean(0).argmax())
    geometry = {"strongest_fixed": np.full(len(test_x), strongest), "original_first_rl": np.full(len(test_x), BASELINE),
                "geometric_medoid": test_distance.mean(2).argmin(1), "longest_endpoint": test_endpoints.argmax(1)}
    recipe = {"objectives": "official v1.1 PDMS, official NC safety secondary", "seed": TRAIN_BOOTSTRAP_SEED,
              "radius_candidates_m": RADIUS, "max_transfer_absolute_error_score": AGREEMENT_ERROR,
              "pseudo_weight": PSEUDO_WEIGHT, "prior_recordings": regions["prior"],
              "calibration_recordings": regions["calibration"], "train_recordings": regions["train"],
              "evaluation_recordings": sorted(set(test["drive"])),
              "source": train["source"] + test["source"] + [fingerprint(FEATURE_SOURCE), fingerprint(Path(__file__))],
              "strongest_fixed_chosen_from_prior_only": QWEN_COLUMNS[strongest]}
    write_json(output / "binding.json", recipe)
    print(f"read history and grammar, matrices {x.shape} {test_x.shape}, elapsed feature {monotonic()-math_receipt_start:.1f}", flush=True)
    with threadpool_limits(limits=workers):
        prior_model, prior_all = fit_predict(x[masks["prior"]], y[masks["prior"]],
            np.ones_like(y[masks["prior"]]), np.concatenate((x, test_x)))
        train_prior, test_prior = prior_all[:len(x)], prior_all[len(x):]
        full_x, full_y, full_prior = x[masks["train"]], y[masks["train"]], train_prior[masks["train"]]
        full_model, full_prediction = fit_predict(full_x, full_y, np.ones_like(full_y), test_x)
        shelves = {"prior": prior_model, "full_supervision": full_model}
        for budget in budgets:
            print(f"preparing feedback B={budget}", flush=True)
            paid = geometric_paid(distance, budget)
            close, peer = closest_paid(distance, paid)
            inferred = transfer(train_prior, y, paid, peer)
            calibration = []
            for radius in RADIUS:
                keep = masks["calibration"][:, None] & ~paid & (close <= radius)
                prior_error = np.abs(train_prior[keep] - y[keep])
                transfer_error = np.abs(inferred[keep] - y[keep])
                calibration.append({"radius": radius, "labels": int(keep.sum()),
                    "prior_1pp_agreement": float((prior_error <= AGREEMENT_ERROR).mean()),
                    "transfer_1pp_agreement": float((transfer_error <= AGREEMENT_ERROR).mean()),
                    "prior_mae": float(prior_error.mean()), "transfer_mae": float(transfer_error.mean())})
            eligible = [row["radius"] for row in calibration if row["labels"] >= 250
                and row["transfer_1pp_agreement"] >= .95 and row["transfer_mae"] < row["prior_mae"]]
            radius = max(eligible, default=0.0)
            filtered = (~paid & (close <= radius))[masks["train"]]
            p = paid[masks["train"]]
            weight = p.astype(float) + PSEUDO_WEIGHT * filtered
            anchor_peer = peer[masks["train"]]
            inferred_fit = inferred[masks["train"]]
            rand = np.random.default_rng(TRAIN_BOOTSTRAP_SEED + budget)
            same_budget_random = rand.random(full_y.shape).argsort(1)[:, :budget]
            random_mask = np.zeros_like(p)
            np.put_along_axis(random_mask, same_budget_random, True, 1)
            perm = rand.permutation(len(full_y))
            seen_y = np.where(p, full_y, full_prior)
            learned = {
                "paid_only": (seen_y, p.astype(float)),
                "random_paid": (np.where(random_mask, full_y, full_prior), random_mask.astype(float)),
                "same_prior_and_paid": (seen_y, weight),
                "same_context_residual": (np.where(p, full_y, inferred_fit), weight),
                "shuffled_context_residual": (np.where(p, full_y, np.clip(full_prior + np.take_along_axis(
                    (seen_y - full_prior)[perm], anchor_peer, axis=1), 0, 100)), weight),
            }
            predictions = {"prior": test_prior, "full_supervision": full_prediction}
            for label, (values, weights) in learned.items():
                estimator, predictions[label] = fit_predict(full_x, values, weights, test_x)
                shelves[f"budget{budget}/{label}"] = estimator
                print(f"B={budget} fitted {label}", flush=True)
            selectors = {**geometry, **{name: value.argmax(1) for name, value in predictions.items()},
                         "oracle": test["metrics"][..., 0].argmax(1)}
            table, selected_scores = summary(test, selectors, "strongest_fixed")
            delta = selected_scores["same_context_residual"] - selected_scores["same_prior_and_paid"]
            hidden_target = full_y[filtered]
            prior_error = np.abs(full_prior[filtered] - hidden_target)
            infer_error = np.abs(inferred_fit[filtered] - hidden_target)
            support = {"extra_training_targets": int(filtered.sum()), "prior_error_mean": float(prior_error.mean()) if len(prior_error) else None,
                       "transfer_error_mean": float(infer_error.mean()) if len(infer_error) else None,
                       "prior_1pp": float((prior_error <= 1).mean()) if len(prior_error) else None,
                       "transfer_1pp": float((infer_error <= 1).mean()) if len(infer_error) else None}
            result = {"exploratory_archived_data": True, "evaluation_cases": len(test_x),
                      "evaluation_drives": len(set(test["drive"])), "main_fit_cases": len(full_x),
                      "total_paid_shared_prior": int(masks["prior"].sum() * y.shape[1]),
                      "total_paid_shared_calibration": int(masks["calibration"].sum() * y.shape[1]),
                      "total_paid_primary_fit": int(p.sum()), "budget": budget,
                      "same_prior_trainable_coverage": int((weight > 0).sum()),
                      "calibration": calibration, "chosen_max_ade_m": radius, "support": support,
                      "incremental_policy_pdms_pp": float(delta.mean()),
                      "incremental_policy_pdms_95_by_drive": interval(delta, test["drive"]),
                      "incremental_scenes_improve_1pp": int((delta >= 1).sum()),
                      "incremental_scenes_harm_1pp": int((delta <= -1).sum()), "methods": table}
            write_json(output / f"budget{budget}.json", result)
            choices = output / f"budget{budget}-choices.npz"
            np.savez_compressed(choices, token=test["token"], drive=test["drive"], **selectors)
        joblib.dump(shelves, output / "models.joblib", compress=3)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "results/native/sparse-dev")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--budgets", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    args = cli.parse_args()
    run(args.output, args.workers, args.budgets)
