"""Score every frozen risk-panel candidate and read out safety/ranking decomposition."""

import argparse
from time import monotonic

import numpy as np

from motion_price import grouped_interval
from natural_risk_panel import CLASSES, MANIFEST, OUT
from natural_risk_panel_run import K, PROBES, REGISTRATION, SOURCE_METHODS, TARGET_NAMES, stage_lock, token_path, verify_registration
from qwen_cohort import digest, read, write_local

FIELDS = ("score", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
          "time_to_collision_within_bound", "comfort", "driving_direction_compliance")


def locked_cases():
    checked = verify_registration()
    lock = read(OUT / "choices-lock.json")
    if lock["registration_sha256"] != digest(REGISTRATION) or lock["manifest_sha256"] != checked["manifest_sha256"]:
        raise ValueError("The official scorer must use the original blind choice lock")
    roster = read(MANIFEST)["cases"]
    if len(roster) != lock["cases"] or set(lock["choices_sha256"]) != {r["query"]["token"] for r in roster}:
        raise ValueError("All and only frozen risk scenes must be present")
    return checked["manifest_sha256"], lock, roster


def open_choices(case, sha, lock):
    bound = token_path("choices", case)
    token = case["query"]["token"]
    if digest(bound) != lock["choices_sha256"][token]:
        raise ValueError("A candidate or decision changed after score authorization")
    row = read(bound)
    actions = row["actions"]
    if row["manifest_sha256"] != sha or row["token"] != token or row["session"] != case["session"]:
        raise ValueError("Different scene receipt for locked risk choices")
    if tuple(a["candidate_name"] for a in actions) != (*TARGET_NAMES, *PROBES) or [a["candidate_index"] for a in actions] != list(range(11)):
        raise ValueError("Official trajectory and label order changed")
    return row, digest(bound)


def score():
    from qwen_runtime import V1Scorer

    sha, lock, roster = locked_cases()
    with stage_lock("scores"):
        scorer = None
        start = monotonic()
        for i, case in enumerate(roster, 1):
            before, choices_sha = open_choices(case, sha, lock)
            source = token_path("scores", case)
            if source.is_file():
                existing = read(source)
                if existing["manifest_sha256"] != sha or existing["choices_sha256"] != choices_sha:
                    raise ValueError("A prior official receipt is not for the locked candidates")
                continue
            if scorer is None:
                scorer = V1Scorer()
            t = monotonic()
            evaluated = scorer.score(case, before["actions"])
            if [a["candidate_index"] for a in evaluated] != list(range(11)):
                raise ValueError("Official isolated scorer changed indexed evaluation order")
            final = [{**r, "candidate_name": (*TARGET_NAMES, *PROBES)[j]} for j, r in enumerate(evaluated)]
            write_local(source, {"manifest_sha256": sha, "choices_sha256": choices_sha, "token": before["token"],
                                "session": before["session"], "scoring_seconds": monotonic() - t, "scores": final})
            if i % 12 == 0 or i == len(roster):
                print(f"Official isolated risk results {i}/{len(roster)} elapsed={monotonic()-start:.2f}s", flush=True)
    write_local(OUT / "official-state.json", {"complete": len(roster), "scored_candidates": len(roster) * 11,
                "choices_lock_sha256": digest(OUT / "choices-lock.json"), "elapsed_s": monotonic() - start})


def confidence(groups):
    groups = np.asarray(groups)
    n = len(np.unique(groups))
    w = np.random.default_rng(60325).multinomial(n, np.full(n, 1 / n), size=4000)
    return lambda y: grouped_interval(groups, y, w)


def oracle_replacements(record, scores):
    safe = scores[:K, 1] == 1
    progress = scores[:K, 3]
    distance = np.asarray(record["tracked_path_distance_m"])
    result = {"both_official_safety_and_progress": int(np.argmax(safe * progress)), "official_singleton_pdms_oracle": int(np.argmax(scores[:K, 0]))}
    for method in SOURCE_METHODS:
        risk = np.asarray(record["candidate_contact_risk"][method])
        result[method + "_replace_risk_keep_distance"] = int(np.argmax(safe * distance))
        result[method + "_replace_distance_keep_risk"] = int(np.argmax((1 - risk) * progress))
    return result


def risk_readout(rows, true_collision):
    opt = {}
    informative = np.any(true_collision, axis=1) & np.any(~true_collision, axis=1)
    for name in SOURCE_METHODS:
        p = np.asarray([r["candidate_contact_risk"][name] for r in rows])
        conc = []
        for risk, y, use in zip(p, true_collision, informative, strict=True):
            if use:
                d = risk[y][:, None] - risk[~y][None, :]
                conc.append(float((np.sum(d > 0) + .5 * np.sum(d == 0)) / d.size))
        opt[name] = {"target_candidate_brier_diagnostic": float(np.mean((p - true_collision)**2)),
                     "cases_with_both_official_safe_unsafe": len(conc),
                     "mean_within_scene_unsafe_higher_risk_concordance": float(np.mean(conc)) if conc else None}
    return opt


def population(rows, q):
    n = len(rows)
    if n == 0:
        return {"n": 0, "drives": 0}
    groups = [r["session"] for r in rows]
    ci = confidence(groups)
    target = q[:, :K]
    coll = target[:, :, 1] < 1.0
    vary = np.any(coll, axis=1) & np.any(~coll, axis=1)
    safe_ref = ~coll[:, 0]
    ix = np.arange(n)
    results = {"n": n, "drives": len(set(groups)), "any_target_official_collision_cases": int(np.any(coll, axis=1).sum()),
               "all_targets_official_collision_cases": int(np.all(coll, axis=1).sum()),
               "mixed_official_collision_cases": int(vary.sum()), "mixed_official_collision_rate": ci(vary),
               "nonidentical_official_safety_values_cases": int((np.ptp(target[:, :, 1], axis=1) > 0).sum()),
               "original_official_collision_cases": int(coll[:, 0].sum()),
               "original_unsafe_but_safe_target_exists_cases": int((coll[:, 0] & np.any(~coll, axis=1)).sum()),
               "original_safe_but_unsafe_target_exists_cases": int((safe_ref & np.any(coll, axis=1)).sum()),
               "risk_transfer_diagnostics": risk_readout(rows, coll), "candidates": {}, "policies": {}}
    for j, name in enumerate((*TARGET_NAMES, *PROBES)):
        values = q[:, j]
        events = values[:, 1] < 1
        results["candidates"][name] = {"pdms": ci(100 * values[:, 0]), "official_collision_rate": ci(events),
                                      "official_collision_cases": int(events.sum()), "mean_subscores_0_100": {
                                          k: float(100 * x) for k, x in zip(FIELDS[1:], values[:, 1:].mean(0), strict=True)}}
    baselines = {**{k: [r["choices"][k] for r in rows] for k in rows[0]["choices"]},
                 **{k: [r["oracle_replacement_choices"][k] for r in rows] for k in rows[0]["oracle_replacement_choices"]}}
    for name, opts in baselines.items():
        a = target[ix, opts]
        yes = a[:, 1] < 1
        minus_p = 100 * (a[:, 0] - target[:, 0, 0])
        minus_medoid = 100 * (a[:, 0] - target[ix, baselines["medoid"], 0])
        results["policies"][name] = {"pdms": ci(100 * a[:, 0]), "pdms_minus_p": ci(minus_p), "pdms_minus_medoid": ci(minus_medoid),
                     "official_collision_rate": ci(yes), "official_collision_rate_minus_p": ci(yes.astype(float) - coll[:, 0]),
                     "avoids_original_official_collision": int((~yes & coll[:, 0]).sum()),
                     "adds_official_collision_vs_original_p": int((yes & safe_ref).sum()),
                     "changed_from_p": int(np.count_nonzero(opts)), "avg_selected_official_progress_0_100": float(100 * a[:, 3].mean()),
                     "selected_histogram": dict(zip(TARGET_NAMES, np.bincount(opts, minlength=K).tolist(), strict=True))}
    return results


def summarize():
    sha, lock, roster = locked_cases()
    all_scores, rows, hashes = [], [], {}
    for case in roster:
        chosen, chosen_sha = open_choices(case, sha, lock)
        official = token_path("scores", case)
        scored = read(official)
        token = case["query"]["token"]
        if scored["manifest_sha256"] != sha or scored["choices_sha256"] != chosen_sha or scored["token"] != token:
            raise ValueError("Scores for an unregistered alternate action menu are unavailable")
        q = np.asarray([[a[k] for k in FIELDS] for a in scored["scores"]])
        if q.shape != (11, len(FIELDS)) or not np.isfinite(q).all() or not np.all((q >= 0) & (q <= 1)):
            raise ValueError("Expected 11 intact official rollout component rows")
        hashes[token] = digest(official)
        all_scores.append(q)
        rows.append({"token": token, "scene": case["scene"], "session": case["session"], "risk_class": case["risk_class"],
                     "physical_applicability": chosen["physical_applicability"], "choices": chosen["choices"],
                     "oracle_replacement_choices": oracle_replacements(chosen, q), "candidate_contact_risk": chosen["candidate_contact_risk"],
                     "tracked_path_distance_m": chosen["tracked_path_distance_m"],
                     "official_no_fault_values": q[:K, 1].tolist(), "official_pdms_0_100": (100*q[:, 0]).tolist(),
                     "has_target_safety_variation": bool(np.any(q[:K, 1] < 1) and np.any(q[:K, 1] == 1)),
                     "official_receipt_sha256": hashes[token]})
    scores = np.asarray(all_scores)
    masks = {"full": np.ones(len(rows), dtype=bool),
             **{k: np.asarray([r["risk_class"] == k for r in rows]) for k in CLASSES},
             "input_rgb_central_front": np.asarray([r["physical_applicability"] for r in rows]),
             "posthoc_target_has_varying_binary_official_safety": np.asarray([r["has_target_safety_variation"] for r in rows])}
    group = {k: population([x for x, use in zip(rows, mask, strict=True) if use], scores[mask]) for k, mask in masks.items()}
    q = OUT / "scored-rows.json"
    write_local(q, {"manifest_sha256": sha, "action_order": [*TARGET_NAMES, *PROBES], "rows": rows})
    payload = OUT / "summary.json"
    write_local(payload, {"manifest_sha256": sha, "choices_lock_sha256": digest(OUT / "choices-lock.json"),
                          "scored_rows_sha256": digest(q), "official_single_candidate_calls": len(rows)*11,
                          "enrichment_not_natural_prevalence": True, "official_score_sha256": hashes, "populations": group})
    write_local(OUT / "acceptance.json", {"status": "accepted", "cases": len(rows), "drives": len({r["session"] for r in rows}),
                "new_independent_official_candidates": len(rows)*11, "input_manifest_sha256": sha,
                "summary_sha256": digest(payload), "scored_rows_sha256": digest(q)})
    print(f"Accepted enriched-risk panel, {len(rows)} cases and {len(rows)*11} independent official score calls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "summarize"))
    a = parser.parse_args()
    if a.stage == "score":
        score()
    else:
        summarize()
