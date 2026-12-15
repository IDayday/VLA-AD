"""TUNE projection gaps, safety flips and finite versus continuous score decomposition."""

from itertools import combinations
from time import monotonic

import numpy as np

from alpasim_contract import digest, read, write
from clean_actor_data import LABELS, MENU
from offgrid import BANKS, frozen_menu, save, verified
from offgrid_certificate import offgrid_path


SCORE_FIELDS = {"v1": "score", "v2": "score_no_ec"}
SCORE_TIE = 1e-12


def official(path, kind, root, plan, menu):
    path = offgrid_path(path, "runtime").resolve(strict=True)
    proof = read(path / "complete.json")
    if (proof["status"], proof["split"], proof["protocol"], proof["menu_sha256"], proof["official_singletons_verified"],
            proof["prepared_receipt_sha256"], proof["scorer_source_sha256"]) != (
            "complete_tune", "TUNE", kind, plan["input_sha256"], len(menu["poses"]), digest(root / "complete.json"),
            plan["scorer_source_sha256"]) or max(proof["max_error_by_metric"].values()) >= 1e-6:
        raise ValueError("Scored TUNE rows lack a matching complete singleton audit")
    for name, hash_value in proof["files_sha256"].items():
        verified(path / name, hash_value)
    with np.load(path / "native.npz", allow_pickle=False) as source:
        if any(not np.array_equal(source[key], menu[key]) for key in ("tokens", "offsets", "candidate_ids")):
            raise ValueError("Scoring result reordered TUNE or its per-scene candidates")
        raw = source["values"]
    if raw.shape != (len(menu["poses"]), len(proof["metric_names"])) or not np.isfinite(raw).all():
        raise ValueError("Invalid score metrics array")
    return proof, raw


def prior_clean64(menu, plan, protocol):
    binding = read(LABELS / "complete.json")
    if binding["menu_plan_sha256"] != plan["sources"]["menu_plan_sha256"]:
        raise ValueError("Existing 64-menu oracle came from a different bundle")
    verified(MENU / "TUNE.npz", plan["sources"]["tune_manifest_sha256"])
    with np.load(MENU / "TUNE.npz", allow_pickle=False) as original:
        if (not np.array_equal(original["tokens"][menu["row"]], menu["tokens"])
                or not np.array_equal(original["candidate_ids"][menu["row"]], menu["clean64_ids"])):
            raise ValueError("Existing official clean64 scores do not match the selected rows and IDs")
    key = f"{protocol}-TUNE"
    path = LABELS / f"{key}.npy"
    signature = verified(path, binding["files_sha256"][path.name])
    cohort = binding["cohorts"][key]
    if (cohort["scenes"], cohort["candidates_per_scene"], cohort["max_singleton_delta"]) != (512, 64, 0):
        raise ValueError("Existing TUNE64 oracle is missing the matched native scoring proof")
    r = np.load(path, mmap_mode="r", allow_pickle=False)[menu["row"], :, cohort["metric_names"].index(SCORE_FIELDS[protocol])]
    return r, signature


def maximum_with_ties(table):
    highest = max(table.values())
    tied = [k for k, v in table.items() if highest - v <= SCORE_TIE]
    return highest, min(tied), len(tied)


def references(menu, scalar, cached64):
    scores = np.empty((len(cached64), 4))
    actions = np.empty(scores.shape, dtype=np.int64)
    limits = np.empty(scores.shape, dtype=np.int64)
    ties = np.empty(scores.shape, dtype=np.int64)
    exact_errors = []
    external2048 = set(menu["public2048_ids"])
    for row, ids64 in enumerate(menu["clean64_ids"]):
        known64 = {int(idx): float(value) for idx, value in zip(ids64, cached64[row], strict=True)}
        clean, public = dict(known64), {}
        left, right = menu["offsets"][row:row+2]
        for key, score in zip(menu["candidate_ids"][left:right], scalar[left:right], strict=True):
            pool, idx = key.split(":", 1)
            if pool == "actual":
                continue
            idx = int(idx)
            if pool == "clean":
                if idx in known64:
                    error = abs(known64[idx] - score)
                    if error > 1e-6:
                        raise ValueError("Old native clean64 score did not replay in the current scorer")
                    exact_errors.append(error)
                # Newly simulated value is authoritative for a candidate we replayed.
                clean[idx] = float(score)
            elif pool == "public":
                public[idx] = float(score)
            else:
                raise ValueError("Unknown guarded candidate identity")
        partial = {idx: q for idx, q in public.items() if idx in external2048}
        for j, table in enumerate((known64, clean, partial, public)):
            scores[row, j], actions[row, j], ties[row, j] = maximum_with_ties(table)
            limits[row, j] = len(table)
    return scores, actions, limits, ties, exact_errors


def distribution(values):
    values = np.asarray(values)
    if not len(values):
        return None
    qs = np.quantile(values, [.10, .50, .90])
    return {"n": len(values), "mean": float(values.mean()), "min": float(values.min()), "p10": float(qs[0]),
            "median": float(qs[1]), "p90": float(qs[2]), "max": float(values.max())}


def categorize(delta):
    return np.where(delta > SCORE_TIE, 2, np.where(delta < -SCORE_TIE, 0, 1))


def signs(base, snap):
    u, v = categorize(base), categorize(snap)
    code = 3*u + v
    table = np.bincount(code, minlength=9).reshape(3, 3)
    strict = int(table[0, 0] + table[0, 2] + table[2, 0] + table[2, 2])
    flip = int(table[0, 2] + table[2, 0])
    return {"scene_denominator": len(base), "categories": ["negative", "tie", "positive"],
            "actual_by_projected_counts": table.tolist(), "strict_denominator": strict, "opposite_sign": flip,
            "strict_flip_rate": float(flip/strict) if strict else None, "all_scene_flip_rate": float(flip/len(base)),
            "actual_tie_became_non_tie": int(table[1, 0] + table[1, 2]), "projected_tie_from_non_tie": int(table[0, 1] + table[2, 1]),
            "whole_group_actual_delta": float(base.mean()), "whole_group_projected_delta": float(snap.mean()),
            "whole_group_sign_changed": bool(categorize(base.mean()) != categorize(snap.mean()))}


def flips(actual, projected):
    actual, projected = np.asarray(actual, dtype=bool), np.asarray(projected, dtype=bool)
    return {"n": len(actual), "actual_failed": int(actual.sum()), "nearest_failed": int(projected.sum()),
            "actual_pass_near_fail": int((~actual & projected).sum()), "actual_pass_denominator": int((~actual).sum()),
            "actual_fail_near_pass": int((actual & ~projected).sum()), "actual_fail_denominator": int(actual.sum()),
            "any_flip": int((actual != projected).sum()), "any_flip_fraction": float((actual != projected).mean())}


def group_report(mask, menu, q, failure, gate, reference, ref_count, model_names):
    q, distance = q[mask], menu["phi_distances"][mask]
    failure, gate = failure[mask], gate[mask]
    reference, ref_count = reference[mask], ref_count[mask]
    methods, comparisons = {}, {}
    for m, name in enumerate(model_names):
        actual = q[:, m, 0]
        summary = {"rows": len(actual), "actual_score": distribution(actual), "actual_catastrophic_gate_failures": int(failure[:, m, 0].sum()),
                   "projections": {}}
        for j, bank in enumerate(BANKS[1:], start=1):
            near = q[:, m, j]
            prox = near-actual
            reference_score = reference[:, j-1]
            finite_regret = reference_score - near
            true_gap = reference_score - actual
            if np.min(finite_regret) < -1e-6 or np.max(np.abs(true_gap - (finite_regret+prox))) > 1e-12:
                raise ValueError("Finite menu plus snap gap failed its score identity")
            summary["projections"][bank] = {
                "phi_distance": distribution(distance[:, m, j]), "nearest_native_score": distribution(near),
                "nearest_minus_actual": distribution(prox), "absolute_score_error": distribution(np.abs(prox)),
                "nearest_better": int((prox > SCORE_TIE).sum()), "actual_better": int((prox < -SCORE_TIE).sum()),
                "equal_scores": int((np.abs(prox) <= SCORE_TIE).sum()),
                "distance_tie_scenes": int((menu["distance_ties"][mask, m, j] > 1).sum()),
                "catastrophic_nc_dac_gate": flips(failure[:, m, 0], failure[:, m, j]),
                "official_multiplicative_gate": flips(gate[:, m, 0], gate[:, m, j]),
                "decomposition": {"reference_type": "full_native_finite_oracle" if bank == "clean64" else "native_scored_subset_lower_bound",
                    "reference_count": distribution(ref_count[:, j-1]), "reference_score": distribution(reference_score),
                    "reference_minus_nearest_finite_regret": distribution(finite_regret), "nearest_minus_actual_execution_term": distribution(prox),
                    "reference_minus_actual": distribution(true_gap)}
            }
        summary["nested_bank_comparisons"] = {f"{BANKS[b]}_minus_{BANKS[a]}": {
            "larger_minus_smaller_native_nearest_score": distribution(q[:, m, b] - q[:, m, a]),
            "larger_minus_smaller_phi_distance": distribution(distance[:, m, b] - distance[:, m, a]),
            "same_action_id": int((menu["action_ids"][mask, m, b] == menu["action_ids"][mask, m, a]).sum())}
            for a, b in ((1, 2), (3, 4))}
        methods[name] = summary
    for a, b in combinations(range(len(model_names)), 2):
        base = q[:, b, 0] - q[:, a, 0]
        comparisons[f"{model_names[b]}__minus__{model_names[a]}"] = {
            label: signs(base, q[:, b, j] - q[:, a, j]) for j, label in enumerate(BANKS[1:], start=1)}
    return {"models": methods, "model_contrasts": comparisons, "scenes": len(q)}


def summarize(args):
    start = monotonic()
    root, plan, menu = frozen_menu(args.input)
    output = offgrid_path(args.output, "records")
    if output.exists():
        raise FileExistsError(output)
    summary, rows = {}, {key: menu[key] for key in ("tokens", "sessions", "logs", "candidate_ids", "action_ids", "slot_map", "phi_distances", "distance_ties")}
    for label, path in (("v1", args.v1), ("v2", args.v2)):
        proof, raw = official(path, label, root, plan, menu)
        metrics = proof["metric_names"]
        scalar = raw[:, metrics.index(SCORE_FIELDS[label])]
        mapped = raw[menu["slot_map"]]
        score = mapped[..., metrics.index(SCORE_FIELDS[label])]
        fatal = (mapped[..., metrics.index("no_at_fault_collisions")] == 0) | (mapped[..., metrics.index("drivable_area_compliance")] == 0)
        official_gate = fatal.copy()
        if label == "v2":
            official_gate |= ((mapped[..., metrics.index("driving_direction_compliance")] == 0)
                              | (mapped[..., metrics.index("traffic_light_compliance")] == 0))
        cached, signature = prior_clean64(menu, plan, label)
        refs, best_ids, ref_count, tied, errors = references(menu, scalar, cached)
        if not errors:
            raise ValueError("Expected native playback parity for a subset of the clean64 oracle")
        group = group_report(np.ones(len(score), dtype=bool), menu, score, fatal, official_gate, refs, ref_count, plan["models"])
        group.update({"metric_names": metrics, "score_name": SCORE_FIELDS[label], "singleton_parity": proof["max_error_by_metric"],
                      "verified_distinct": proof["official_singletons_verified"], "timings": {"wall_s": proof["elapsed_s"], **proof["worker_seconds"]},
                      "native_clean64_cache_sha256": signature, "replayed_clean64_candidates": len(errors),
                      "native_clean64_replay_max_error": float(max(errors)),
                      "group_by_session": {str(key): group_report(menu["sessions"] == key, menu, score, fatal, official_gate, refs,
                                                                  ref_count, plan["models"]) for key in np.unique(menu["sessions"])}})
        summary[label] = group
        rows.update({f"{label}_native_components": mapped, f"{label}_scores": score, f"{label}_catastrophic": fatal, f"{label}_official_gate": official_gate,
                     f"{label}_reference_scores": refs, f"{label}_reference_ids": best_ids, f"{label}_reference_counts": ref_count,
                     f"{label}_reference_ties": tied})
    count = len(plan["models"])
    output.mkdir(parents=True)
    rows_file = output / "paired_rows.npz"
    save(rows_file, rows)
    write(output / "summary.json", {"status": "complete_tune", "split": "TUNE", "scenes": plan["scenes"],
          "fixed_panel_size": plan["max_tune_panel"], "sessions": plan["sessions"], "models": plan["models"], "model_count": count,
          "model_pair_count": count*(count-1)//2, "inference_scope": "frozen model contrasts on one paired panel; models are not independent seeds",
          "comparative_limitation": "0 model pairs" if count == 1 else ("one model pair only" if count == 2 else "few specified models, no cross-model generalization"),
          "banks": BANKS, "score_tie_tolerance": SCORE_TIE, "distance_tie_squared_tolerance": plan["distance_tie_squared_tolerance"],
          "deduplicated_candidates": plan["deduplicated_slots"], "protocols": summary, "source_model_files": plan["model_files"],
          "source_prepared_receipt_sha256": digest(root / "complete.json"), "paired_rows_sha256": digest(rows_file), "elapsed_s": monotonic()-start})
    print(f"Wrote TUNE paired measurements for {plan['scenes']} scenes and {count} models")
