"""Fit fixed TRAIN routers and assess their head choices on held-out TUNE sessions."""

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from build_candidate_bank import PILOT, fingerprint, matching_artifact, require, write_json, write_npz


FEEDBACK = PILOT / "results/feedback"
OUTPUT = PILOT / "results/routing-pilot"
DRAW_KEYS = (
    "draw_joint", "draw_independent", "draw_independent_cv", "draw_marginal_is",
    "draw_geom_cv", "draw_risk_rank", "draw_same_seed",
)
OPTIONAL_DRAW_KEYS = ("draw_covariance_ot", "draw_geom_active")
N_PANELS = 8
MODEL = {
    "loss": "squared_error", "learning_rate": 0.10, "max_iter": 75,
    "max_leaf_nodes": 15, "min_samples_leaf": 80, "l2_regularization": 1.0,
    "early_stopping": False, "random_state": 20261121,
}
BOOTSTRAP_SEED = 20261122
BOOTSTRAP_REPEATS = 4000
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Scenes:
    token: np.ndarray
    session: np.ndarray
    features: np.ndarray


def read_scenes(path):
    with np.load(path, allow_pickle=False) as inputs:
        scenes = Scenes(inputs["token"], inputs["session"], inputs["features"])
    token, session, features = scenes.token, scenes.session, scenes.features
    require(token.ndim == session.ndim == 1 and token.size == session.size > 0
            and token.dtype.kind == session.dtype.kind == "S", f"Invalid scene identifiers: {path}")
    require(np.all(np.char.str_len(token) == 16) and np.all(np.char.str_len(session) > 0)
            and np.unique(token).size == token.size, f"Empty or repeated identifiers: {path}")
    require(features.ndim == 2 and features.shape[0] == token.size and features.shape[1] > 0
            and features.dtype == np.float32 and not np.isinf(features).any(),
            f"Invalid float32 validation features: {path}")
    return scenes


def read_outcomes(path, scenes):
    with np.load(path, allow_pickle=False) as inputs:
        require(np.array_equal(inputs["token"], scenes.token) and np.array_equal(inputs["session"], scenes.session),
                f"Identifiers changed during the run: {path}")
        arms = inputs["arms"]
        delta = inputs["delta"]
    n_scenes = len(scenes.token)
    require(arms.shape == (n_scenes, 2) and np.isfinite(arms).all()
            and ((arms >= 0) & (arms <= 100)).all(), f"Invalid complete PDMS panel: {path}")
    require(delta.shape == (n_scenes,) and np.allclose(delta, arms[:, 0] - arms[:, 1], rtol=0, atol=1e-5),
            f"Delta does not match IL minus RL: {path}")
    return arms.astype(np.float64), delta


def feature_width(scenes):
    return scenes.features.shape[1]


def scene_fingerprint(scenes):
    digest = hashlib.sha256()
    for values in (scenes.token, scenes.session, scenes.features):
        digest.update(f"{values.shape} {values.dtype}".encode())
        digest.update(np.ascontiguousarray(values).data)
    return digest.hexdigest()


def validate_splits(splits):
    widths = {feature_width(scenes) for scenes in splits.values()}
    require(len(widths) == 1, "Calibration, acquisition and validation features must share a schema")
    seen_tokens, seen_sessions = set(), set()
    for name, scenes in splits.items():
        tokens = set(scenes.token.tolist())
        sessions = set(scenes.session.tolist())
        require(seen_tokens.isdisjoint(tokens) and seen_sessions.isdisjoint(sessions),
                f"Token or session overlap with a previous split: {name}")
        seen_tokens.update(tokens)
        seen_sessions.update(sessions)


def predict_cached(output, method, panel, identity, train_x, train_y, validation):
    path = output / "predictions" / f"{method}-{panel:02}.npz"
    expected = {**identity, "method": method, "panel": panel, "training_rows": len(train_y)}
    if matching_artifact(path, expected):
        with np.load(path, allow_pickle=False) as inputs:
            require(np.array_equal(inputs["token"], validation.token), f"Cached token mismatch: {path}")
            cached = inputs["predicted_delta"]
        require(cached.shape == validation.token.shape and np.isfinite(cached).all(),
                f"Invalid cached model predictions: {path}")
        return cached
    model = HistGradientBoostingRegressor(**MODEL)
    model.fit(train_x, train_y)
    predicted_delta = model.predict(validation.features)
    require(np.isfinite(predicted_delta).all(), f"Non-finite {method} predictions, panel {panel}")
    digest = write_npz(path, token=validation.token, predicted_delta=predicted_delta)
    write_json(path.with_suffix(".json"), {**expected, "sha256": digest})
    print(f"Fit {method} panel={panel + 1} training_rows={len(train_y)}", flush=True)
    return predicted_delta


def load_optional_proxy(path, n_scenes):
    with np.load(path, allow_pickle=False) as inputs:
        if "proxy_delta" not in inputs.files:
            return None
        proxy = inputs["proxy_delta"]
    require(proxy.shape == (n_scenes,) and np.isfinite(proxy).all(), f"Invalid fixed proxy delta: {path}")
    return proxy


def fit_choices(outputs, paths, identity, splits, required_keys, independent_key):
    cal, acq, val = (splits[name] for name in ("calibration", "acquisition", "validation"))
    _, calibration_labels = read_outcomes(paths["calibration"], cal)
    _, acquisition_labels = read_outcomes(paths["acquisition"], acq)
    train_features = np.concatenate((cal.features, acq.features))
    predictions = {
        "source_router": predict_cached(
            outputs, "source_router", 0, identity, cal.features, calibration_labels, val
        )[None, :],
        "oracle_full_train": predict_cached(
            outputs, "oracle_full_train", 0, identity, train_features,
            np.concatenate((calibration_labels, acquisition_labels)), val,
        )[None, :],
    }
    with np.load(paths["acquisition"], allow_pickle=False) as sparse:
        keys = [*required_keys, *(key for key in OPTIONAL_DRAW_KEYS
                 if key in sparse.files and key not in required_keys)]
        require(independent_key in keys, "The registered independent baseline must be among the sparse methods")
        require(not (set(keys) - set(sparse.files)), f"Missing sparse methods: {sorted(set(keys) - set(sparse.files))}")
        for key in keys:
            labels = sparse[key]
            require(labels.shape == (N_PANELS, len(acq.token)) and np.isfinite(labels).all(),
                    f"Expected exactly {N_PANELS} complete, finite acquisition draw panels: {key}")
            name = key.removeprefix("draw_")
            predictions[name] = np.stack([
                predict_cached(outputs, name, panel, identity, train_features,
                               np.concatenate((calibration_labels, labels[panel])), val)
                for panel in range(N_PANELS)
            ])
    proxy = load_optional_proxy(paths["validation"], len(val.token))
    if proxy is not None:
        predictions["direct_proxy"] = proxy[None, :]
    choices = {name: (predicted < 0.0).astype(np.uint8) for name, predicted in predictions.items()}
    choices["always_il"] = np.zeros((1, len(val.token)), dtype=np.uint8)
    choices["always_rl"] = np.ones((1, len(val.token)), dtype=np.uint8)
    return choices, [key.removeprefix("draw_") for key in keys]


def summarize_routing(choices, validation, arms, independent):
    sessions, cluster = np.unique(validation.session, return_inverse=True)
    session_sizes = np.bincount(cluster)
    n_sessions = len(sessions)
    require(n_sessions >= 2, "Validation uncertainty requires at least two independent sessions")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(n_sessions, np.full(n_sessions, 1.0 / n_sessions), size=BOOTSTRAP_REPEATS)
    bootstrap_sizes = weights @ session_sizes

    values, replicates, point = {}, {}, {}
    for name, decisions in choices.items():
        realized = arms[np.arange(len(arms)), decisions]
        values[name] = realized.mean(axis=1)
        per_scene_mean = realized.mean(axis=0)
        point[name] = float(per_scene_mean.mean())
        cluster_sum = np.bincount(cluster, weights=per_scene_mean)
        replicates[name] = (weights @ cluster_sum) / bootstrap_sizes

    fixed_winner = max(("always_il", "always_rl"), key=point.get)
    best_fixed_draw = np.maximum(replicates["always_il"], replicates["always_rl"])
    independent_draw = replicates[independent]
    source_draw = replicates["source_router"]

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    summary = {}
    for name, panel_values in values.items():
        decision = choices[name]
        data = {
            "pdms_pp": point[name],
            "pdms_cluster_ci95_pp": interval(replicates[name]),
            "gain_vs_best_fixed_pp": point[name] - point[fixed_winner],
            "gain_vs_best_fixed_cluster_ci95_pp": interval(replicates[name] - best_fixed_draw),
            "gain_vs_independent_pp": point[name] - point[independent],
            "gain_vs_independent_cluster_ci95_pp": interval(replicates[name] - independent_draw),
            "gain_vs_source_router_pp": point[name] - point["source_router"],
            "gain_vs_source_router_cluster_ci95_pp": interval(replicates[name] - source_draw),
            "panel_pdms_pp": panel_values.tolist(),
            "fraction_choose_il": float((decision == 0).mean()),
            "fraction_choose_il_by_panel": (decision == 0).mean(axis=1).tolist(),
        }
        if len(panel_values) == N_PANELS:
            data["panel_pdms_sd_pp"] = float(panel_values.std(ddof=1))
            data["panel_gains_vs_independent_pp"] = (panel_values - values[independent]).tolist()
        summary[name] = data
    if "joint" in point:
        summary["joint"]["matched_budget_contrasts"] = {
            baseline: {
                "gain_pp": point["joint"] - point[baseline],
                "cluster_ci95_pp": interval(replicates["joint"] - replicates[baseline]),
                "panel_gains_pp": (values["joint"] - baseline_panels).tolist(),
            }
            for baseline, baseline_panels in values.items()
            if baseline != "joint" and len(baseline_panels) == N_PANELS
        }
    return {
        "best_fixed_head": fixed_winner.removeprefix("always_"),
        "best_fixed_pdms_pp": point[fixed_winner],
        "independent_baseline": independent,
        "validation_sessions": n_sessions,
        "validation_scenes": len(arms),
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "routes": summary,
    }


def run(feedback, outputs, keys, independent_key):
    paths = {group: feedback / group / "labels.npz" for group in ("calibration", "acquisition", "validation")}
    splits = {name: read_scenes(path) for name, path in paths.items()}
    validate_splits(splits)
    identity = {
        "schema_version": SCHEMA_VERSION, "model": MODEL, "sklearn_version": sklearn.__version__,
        "training_inputs": {name: fingerprint(paths[name]) for name in ("calibration", "acquisition")},
        "validation_features_sha256": scene_fingerprint(splits["validation"]),
    }
    with threadpool_limits(limits=1):
        choices, sparse_methods = fit_choices(outputs, paths, identity, splits, keys, independent_key)
        validation = splits["validation"]
        decision_digest = write_npz(
            outputs / "decisions.npz", token=validation.token, session=validation.session, **choices
        )
        # Validation labels are opened only after all model choices have been materialized.
        print("All validation decisions committed, loading held-out PDMS", flush=True)
        arms, _ = read_outcomes(paths["validation"], validation)
        metrics = summarize_routing(choices, validation, arms, independent_key.removeprefix("draw_"))
    cal_scenes, acq_scenes = (len(splits[name].token) for name in ("calibration", "acquisition"))
    result = {
        **identity, **metrics, "decision_file_sha256": decision_digest, "sparse_methods": sparse_methods,
        "validation_input": fingerprint(paths["validation"]),
        "panels_per_sparse_method": N_PANELS, "input_features": feature_width(validation),
        "source_calibration_scenes": cal_scenes,
        "source_calibration_sessions": len(np.unique(splits["calibration"].session)),
        "acquisition_scenes": acq_scenes,
        "acquisition_sessions": len(np.unique(splits["acquisition"].session)),
        "source_calibration_scores_per_route": cal_scenes * 6,
        "acquisition_scores_per_sparse_route": acq_scenes * 2,
        "acquisition_scores_per_oracle_route": acq_scenes * 6,
        "total_scores_per_sparse_route": cal_scenes * 6 + acq_scenes * 2,
        "total_scores_per_oracle_route": (cal_scenes + acq_scenes) * 6,
    }
    write_json(outputs / "metrics.json", result)
    print(f"Validation complete: {metrics['validation_scenes']} scenes in {metrics['validation_sessions']} sessions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", type=Path, default=FEEDBACK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--draw-key", nargs="+", default=list(DRAW_KEYS))
    parser.add_argument("--independent-key", default="draw_independent")
    args = parser.parse_args()
    require(len(args.draw_key) == len(set(args.draw_key)) and
            set(args.draw_key) <= {*DRAW_KEYS, *OPTIONAL_DRAW_KEYS}, "Specify unique registered draw keys")
    outputs = args.output.resolve()
    require(PILOT in outputs.parents, f"Output must be within {PILOT}")
    outputs.mkdir(parents=True, exist_ok=True)
    with (outputs / ".routing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.feedback.resolve(), outputs, args.draw_key, args.independent_key)


if __name__ == "__main__":
    main()
