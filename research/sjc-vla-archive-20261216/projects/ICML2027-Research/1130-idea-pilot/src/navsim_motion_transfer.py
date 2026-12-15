"""Freeze HUGSIM-trained actions on NAVTEST and summarize new official scores."""

import argparse
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from feedback_data import save_arrays
from motion_observed import ROOT, RESULT, analytic_scores, ego_features, plan_summary, tracker_observation, vla_observation
from motion_price import choose_top, model, outcome, source_crossfit, subset
from navsim_motion_inputs import MANIFEST_SHA, OUTPUT, VARIANTS, cases, target
from navsim_motion_run import saved, stage_lock
from qwen_cohort import PILOT, digest, read, write_local

GATES = ("evidence_value", "moment_price", "direct_current", "action_conditional", "static_uncertainty")
QUOTA = 0.5


def source_snapshot():
    manifest = ROOT / "manifest.json"
    roster = [c for c in read(manifest)["cases"] if c["fold"] < 4]
    ready, missing = [], []
    for case in roster:
        name = case["id"]
        folder = ROOT / "rendered" / name
        label = RESULT / "qwen-menu-cases" / (name + ".json")
        paths = [label, folder / "ACTIONS.json", folder / "REPEATED_CURRENT.json", folder / "VLM.npz",
                 folder / "VLM_REPEATED_CURRENT.npz", PILOT / "results/world-ssdlite/motion" / (name + ".json")]
        incomplete = [str(p.relative_to(PILOT)) for p in paths if not p.is_file()]
        if incomplete:
            missing.append({"id": name, "fold": case["fold"], "files": incomplete})
        else:
            ready.append((case, paths))
    write_local(OUTPUT / "source-readiness.json", {"ready": len(ready), "expected": len(roster), "missing": missing})
    if missing:
        return None, None
    rows, receipt = [], []
    for case, paths in ready:
        labels = read(paths[0])
        if any(labels[k] != case[k] for k in ("id", "group", "fold")):
            raise ValueError("Source menu labels disagree with HUGSIM manifest")
        _, history = vla_observation(ROOT / "rendered" / case["id"])
        detector, _ = tracker_observation(case["id"], lightweight=True)
        ego = ego_features(case)
        xy = np.asarray(labels["local_candidate_xy_m"])
        static = np.r_[ego, xy[:, [4, 8, 12, 16], :].ravel(), detector]
        temporal = np.stack([np.r_[static, obs] for obs, _ in history])
        rewards = np.asarray(labels["h4"]["score"])
        if static.shape != (28,) or temporal.shape != (2, 66) or rewards.shape != (2, 2):
            raise ValueError("Source HUGSIM input shapes changed")
        rows.append((case["id"], case["group"], case["fold"], static, temporal, rewards))
        receipt.append({"id": case["id"], "fold": case["fold"], "group": case["group"],
                        "sha256": {str(p.relative_to(PILOT)): digest(p) for p in paths}})
    columns = zip(*rows, strict=True)
    dataset = {k: np.asarray(v) for k, v in zip(("id", "group", "fold", "static", "temporal", "r"), columns, strict=True)}
    return dataset, {"roster_sha256": digest(manifest), "fit_folds": [0, 1, 2], "calibration_fold": 3,
                     "pca_sha256": digest(PILOT / "results/visual-context/pca.npz"), "cases": receipt}


def fit(source, current, temporal):
    training = source["fold"] < 3
    tr, ca = subset(source, training), subset(source, ~training)
    if set(tr["group"]) & set(ca["group"]):
        raise ValueError("HUGSIM training and threshold groups overlap")
    delta = tr["r"][:, :, 1] - tr["r"][:, :, 0]
    mean = tr["r"].mean(1)
    out_of_fold_static, out_of_fold_history = source_crossfit(tr, "learned")
    realised = outcome(tr["r"], out_of_fold_history)
    rows = np.arange(len(mean))
    value = realised - mean.max(1)
    capability = ((2 * out_of_fold_history - 1) * delta).mean(1)
    if not np.allclose(value, (capability - np.abs(delta.mean(1))) / 2, atol=1e-9):
        raise ValueError("Source four-cell value identity failed")
    combined = np.concatenate([ca["static"], current], axis=0)
    cut = len(ca["id"])

    def predict(labels):
        return model(tr["static"], labels).predict(combined)

    d_static = predict(delta.mean(1))
    default = (d_static > 0).astype(int)
    reg = model(tr["temporal"].reshape(-1, 66), delta.ravel())
    d_history = reg.predict(temporal)
    values = {"evidence_value": predict(value),
              "moment_price": (predict(capability) - np.abs(d_static)) / 2,
              "direct_current": predict(realised - mean[rows, (out_of_fold_static > 0).astype(int)]),
              "action_conditional": predict(realised[:, None] - mean)[np.arange(len(default)), default],
              "static_uncertainty": -np.abs(d_static)}
    thresholds = {k: float(np.quantile(v[:cut], 1 - QUOTA)) for k, v in values.items()}
    return default[cut:], (d_history > 0).astype(int), {k: v[cut:] for k, v in values.items()}, thresholds, {
        "static_fitted_margin": d_static[cut:].tolist(), "temporal_fitted_margin": d_history.tolist(),
        "source_calibration_call_fraction": {k: float((v[:cut] > thresholds[k]).mean()) for k, v in values.items()}}


def rgb_ttc(menu, perception):
    if not perception["front_group"]:
        return 0, False, None
    track = perception["track"]
    path = np.asarray(menu["track_states"])[:, :, :2]
    gap = float(perception["current_detector"][1])
    velocity = np.clip(track["speed_last2_mps"], -12, 24)
    closing = float(perception["ego"][0] - velocity)
    ttc = float((gap - 3.75) / closing) if closing > 0 else None
    if ttc is None or ttc >= 4 or not np.any((np.abs(path[0, :, 1]) <= 1.75) & (path[0, :, 0] >= gap - 3.75)):
        return 0, True, ttc
    return int(analytic_scores(perception["ego"][0], gap, velocity, path).argmax()), True, ttc


def freeze(roster):
    menu = [saved("menu", c) for c in roster]
    complete = sum(m is not None for m in menu)
    if complete != len(roster):
        raise FileNotFoundError(f"Menu receipts {complete}/{len(roster)}")
    perception = [saved("perception", c) for c in roster]
    for c, row in zip(roster, menu, strict=True):
        if row["perception_sha256"] != digest(target("perception", c)) or row["inference_sha256"] != digest(target("inference", c)):
            raise ValueError("A transfer menu no longer matches its input receipts")
    source, provenance = source_snapshot()
    if source is None:
        stats = read(OUTPUT / "source-readiness.json")
        raise FileNotFoundError(f"Source HUGSIM receipts {stats['ready']}/{stats['expected']}")
    source_file = OUTPUT / "source-features.npz"
    save_arrays(source_file, **source)
    provenance["source_features_sha256"] = digest(source_file)
    provenance["fit_counts"] = {str(f): int((source["fold"] == f).sum()) for f in range(4)}
    write_local(OUTPUT / "source-binding.json", provenance)
    default, history, estimates, thresholds, diagnostics = fit(source, np.asarray([r["static"] for r in menu]),
                                                                np.asarray([r["temporal"] for r in menu]))
    tokens = np.asarray([c["query"]["token"] for c in roster])
    ttc = [rgb_ttc(a, b) for a, b in zip(menu, perception, strict=True)]
    choices = {"always_p": np.zeros(len(roster), dtype=int), "always_retimed": np.ones(len(roster), dtype=int),
               "single_frame_tree": default, "full_history_tree": history,
               "history_native_qwen": np.full(len(roster), 2, dtype=int),
               "rgb_ttc": np.asarray([r[0] for r in ttc])}
    calls = {k: np.full(len(roster), k in ("full_history_tree", "history_native_qwen"), dtype=bool) for k in choices}
    calls["rgb_ttc"] = np.asarray([r[1] for r in ttc])
    for name, v in estimates.items():
        calls[name] = v > thresholds[name]
        choices[name] = np.where(calls[name], history, default)
        k = name + "_exact_quota"
        calls[k] = choose_top(v, QUOTA, tokens)
        choices[k] = np.where(calls[k], history, default)
    return {"manifest_sha256": MANIFEST_SHA, "policy_code_sha256": digest(Path(__file__)),
            "source_binding_sha256": digest(OUTPUT / "source-binding.json"), "quota": QUOTA,
            "thresholds": thresholds, "fit_diagnostics": diagnostics,
            "rows": [{"token": str(token), "session": roster[i]["session"],
                      "menu_sha256": digest(target("menu", roster[i])),
                      "front_group": perception[i]["front_group"], "rgb_ttc_s": ttc[i][2],
                      "estimates": {k: float(v[i]) for k, v in estimates.items()},
                      "calls": {k: bool(v[i]) for k, v in calls.items()},
                      "choices": {k: VARIANTS[int(v[i])] for k, v in choices.items()}}
                     for i, token in enumerate(tokens)]}


def freeze_paired(roster):
    """Apply the predeclared one-world Reference head without touching score files."""
    model_tag = "deploy-native-reference"
    model_root = PILOT / "results/motion-within-pair"
    artifacts = [model_root / f"{model_tag}-{suffix}" for suffix in ("motion.npz", "current-values.joblib", "check.json")]
    if not all(path.is_file() for path in artifacts):
        raise FileNotFoundError("HUGSIM paired Reference artifacts are incomplete")
    from motion_within_pair_deploy import SingleWorldPolicy

    primary_file = OUTPUT / "choices.json"
    primary = read(primary_file)
    policy = SingleWorldPolicy(model_tag)
    rows = []
    for case, primary_row in zip(roster, primary["rows"], strict=True):
        menu = saved("menu", case)
        p = saved("inference", case)
        if primary_row["token"] != case["query"]["token"] or primary_row["menu_sha256"] != digest(target("menu", case)):
            raise ValueError("Paired transfer does not match primary evaluation inputs")
        current = np.asarray(menu["static"])[np.r_[0:6, 22:28, 6:22]]
        hidden = np.asarray(p["h_post_block_layer31_last_float32"])
        plan = plan_summary(p["actions"]["history_p"])
        variants = policy.current_tree.predict(current[None])[0]
        static = int(variants.mean() > 0)
        signed_fast, temporal = policy(current, hidden, plan)
        temporal = int(temporal)
        if temporal not in (0, 1):
            raise ValueError("Reference head did not select a menu action")
        call = primary_row["calls"]["evidence_value"]
        rows.append({"token": primary_row["token"], "signed_fast": float(signed_fast),
                     "current_action_differences": np.asarray(variants).tolist(),
                     "calls": {"paired_reference_static": False, "full_history_paired_reference": True,
                               "evidence_gate_paired_reference": call},
                     "choices": {"paired_reference_static": VARIANTS[static],
                                 "full_history_paired_reference": VARIANTS[temporal],
                                 "evidence_gate_paired_reference": VARIANTS[temporal if call else static]}})
    return {"manifest_sha256": MANIFEST_SHA, "primary_choices_sha256": digest(primary_file),
            "model_files_sha256": {str(p.relative_to(PILOT)): digest(p) for p in artifacts}, "rows": rows}


def cohort(rows, scores, chosen_rows):
    sessions = [r["session"] for r in rows]
    groups, inverse = np.unique(sessions, return_inverse=True)
    n_groups = len(groups)
    rng = np.random.default_rng(60325)
    w = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=4000)
    count = w @ np.bincount(inverse)

    def metric(v):
        v = np.asarray(v, dtype=float)
        b = w @ np.bincount(inverse, weights=v) / count
        return {"mean": float(v.mean()), "ci95": np.quantile(b, [0.025, 0.975]).tolist()}

    names = list(chosen_rows)
    no_history, full_history = scores[np.arange(len(rows)), chosen_rows["single_frame_tree"]], scores[
        np.arange(len(rows)), chosen_rows["full_history_tree"]]
    variants = {k: metric(scores[:, i]) for i, k in enumerate(VARIANTS)}
    oracle = metric(scores[:, :2].max(1))
    policies = {}
    for name in names:
        v = scores[np.arange(len(rows)), chosen_rows[name]]
        calls = np.asarray([r["calls"][name] for r in rows], dtype=bool)
        result = {"pdms": metric(v), "minus_always_p": metric(v - scores[:, 0]),
                  "minus_single_frame_tree": metric(v - no_history), "history_call_fraction": float(calls.mean()),
                  "retimed_count": int((chosen_rows[name] == 1).sum()), "zero_pdms_rate": metric(v == 0)}
        if name in GATES or name in [g + "_exact_quota" for g in GATES]:
            random = no_history + calls.mean() * (full_history - no_history)
            result["random_same_calls_pdms"] = metric(random)
            result["minus_random_same_calls"] = metric(v - random)
        policies[name] = result
    if "full_history_paired_reference" in chosen_rows:
        ix = np.arange(len(rows))
        p_static = scores[ix, chosen_rows["paired_reference_static"]]
        p_history = scores[ix, chosen_rows["full_history_paired_reference"]]
        p_gate = scores[ix, chosen_rows["evidence_gate_paired_reference"]]
        gate_result = policies["evidence_gate_paired_reference"]
        random = p_static + gate_result["history_call_fraction"] * (p_history - p_static)
        gate_result["random_same_calls_pdms"] = metric(random)
        gate_result["minus_random_same_calls"] = metric(p_gate - random)
        gate_result["minus_paired_reference_static"] = metric(p_gate - p_static)
        paired_result = policies["full_history_paired_reference"]
        paired_result["minus_paired_reference_static"] = metric(p_history - p_static)
        paired_result["minus_full_history_tree"] = metric(p_history - full_history)
    return {"n": len(rows), "drives": n_groups, "policies": policies, "candidate_pdms": variants,
            "score_difference_retime_minus_p": metric(scores[:, 1] - scores[:, 0]), "oracle_menu_upper_pdms": oracle,
            "retime_beats_p": int((scores[:, 1] > scores[:, 0]).sum()),
            "retime_ties_p": int((scores[:, 1] == scores[:, 0]).sum()),
            "retime_loses_to_p": int((scores[:, 1] < scores[:, 0]).sum()),
            "history_tree_changed_action_n": int(np.sum(chosen_rows["single_frame_tree"] != chosen_rows["full_history_tree"]))}


def summarize(roster, choices, paired=False):
    rows = choices["rows"]
    if [r["token"] for r in rows] != [c["query"]["token"] for c in roster]:
        raise ValueError("The frozen policy does not match NAVTEST roster")
    if paired:
        aux_file = OUTPUT / "paired-choices.json"
        aux = read(aux_file)
        if aux["primary_choices_sha256"] != digest(OUTPUT / "choices.json"):
            raise ValueError("Paired Reference invokes different primary gate choices")
        for a, b in zip(rows, aux["rows"], strict=True):
            if a["token"] != b["token"]:
                raise ValueError("Reference predictions mix NAVTEST tokens")
            a["choices"].update(b["choices"])
            a["calls"].update(b["calls"])
    source = []
    stored = {}
    for case, row in zip(roster, rows, strict=True):
        score = saved("official", case)
        if score is None:
            raise FileNotFoundError(f"Missing official score for {row['token']}")
        if (score["inference_sha256"] != digest(target("inference", case))
                or row["menu_sha256"] != digest(target("menu", case))):
            raise ValueError("Evaluation provenance mismatch")
        source.append(score["official_pdms"])
        stored[row["token"]] = digest(target("official", case))
    names = list(rows[0]["choices"])
    scores = np.asarray([[v[k]["score"] * 100 for k in VARIANTS] for v in source])
    chosen_rows = {name: np.asarray([VARIANTS.index(r["choices"][name]) for r in rows]) for name in names}
    metrics = [k for k in source[0][VARIANTS[0]] if k not in {"score", "seed", "model", "token", "candidate_index", "expert_noise_sha256"}]
    subscores = {metric: np.asarray([[s[k][metric] * 100 for k in VARIANTS] for s in source]) for metric in metrics}
    results = {}
    for label, use in (("full", np.ones(len(rows), dtype=bool)), ("detected_front_vehicle", np.asarray([r["front_group"] for r in rows]))):
        if not use.any():
            results[label] = {"n": 0, "drives": 0}
            continue
        ids = np.flatnonzero(use)
        subset_choices = {k: v[use] for k, v in chosen_rows.items()}
        record = cohort([rows[i] for i in ids], scores[use], subset_choices)
        for name, ix in subset_choices.items():
            record["policies"][name]["subscore_means_0_100"] = {m: float(a[ids, ix].mean()) for m, a in subscores.items()}
        results[label] = record
    return {"manifest_sha256": MANIFEST_SHA, "choices_sha256": digest(OUTPUT / "choices.json"),
            "paired_choices_sha256": digest(aux_file) if paired else None,
            "official_score_sha256": stored, "protocol": "NAVSIM v1.1 official PDMS on 0–100 scale",
            "complete": len(rows) == 128, "populations": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("source", "freeze", "paired", "summarize"))
    p.add_argument("--follow", action="store_true")
    p.add_argument("--paired", action="store_true", help="Include the frozen paired Reference when summarizing")
    args = p.parse_args()
    roster = cases()
    start = monotonic()
    with stage_lock(args.stage):
        while True:
            try:
                if args.stage == "source":
                    data, _ = source_snapshot()
                    print(read(OUTPUT / "source-readiness.json")["ready"], "source cases ready", flush=True)
                    if data is None and args.follow:
                        raise FileNotFoundError("More HUGSIM receipts expected")
                elif args.stage == "freeze":
                    path = OUTPUT / "choices.json"
                    if not path.exists():
                        write_local(path, freeze(roster))
                elif args.stage == "paired":
                    path = OUTPUT / "paired-choices.json"
                    if not path.exists():
                        write_local(path, freeze_paired(roster))
                else:
                    write_local(OUTPUT / ("summary-paired.json" if args.paired else "summary.json"),
                                summarize(roster, read(OUTPUT / "choices.json"), args.paired))
                print(args.stage, f"finished at {monotonic()-start:.2f}s", flush=True)
                return
            except FileNotFoundError as exc:
                if not args.follow:
                    raise
                print(args.stage, str(exc), flush=True)
                sleep(15)


if __name__ == "__main__":
    main()
