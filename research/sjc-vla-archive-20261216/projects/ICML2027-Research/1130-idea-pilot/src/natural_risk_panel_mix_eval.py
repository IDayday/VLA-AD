"""Evaluate only the post-hoc mixed trajectories and join untouched endpoint references."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from natural_risk_panel import CLASSES, MANIFEST, OUT
from natural_risk_panel_eval import FIELDS, confidence
from natural_risk_panel_mix import LAMBDAS, MIX, MIX_NAMES, PROTOCOL
from natural_risk_panel_run import PROBES, stage_lock, token_path
from qwen_cohort import digest, read, write_local

ACTION_ORDER = ("original_p", *MIX_NAMES, *PROBES)


def sequence():
    menu_lock = MIX / "candidate-lock.json"
    selector_lock = MIX / "choices-lock.json"
    c, x = read(menu_lock), read(selector_lock)
    roster = read(MANIFEST)["cases"]
    tokens = {r["query"]["token"] for r in roster}
    if (c["protocol_sha256"] != digest(PROTOCOL) or c["source_manifest_sha256"] != digest(MANIFEST)
            or c["source_choices_sha256"] != digest(OUT / "choices-lock.json") or x["candidate_lock_sha256"] != digest(menu_lock)
            or c["status"] != "posthoc_input_and_recipe_locked_before_new_scores" or x["new_official_scores_opened"]
            or set(c["candidate_receipt_sha256"]) != tokens or set(x["choice_receipt_sha256"]) != tokens):
        raise ValueError("Post-hoc candidate or method provenance changed before the score stage")
    return roster, c, x


def records(case, menu_lock, selector_lock):
    token = case["query"]["token"]
    c_path = MIX / "candidates" / (token + ".json")
    x_path = MIX / "choices" / (token + ".json")
    c_hash = digest(c_path)
    if c_hash != menu_lock["candidate_receipt_sha256"][token] or digest(x_path) != selector_lock["choice_receipt_sha256"][token]:
        raise ValueError("Mixed candidate or choice differs from frozen receipt")
    c, x = read(c_path), read(x_path)
    if tuple(a["candidate_name"] for a in c["actions"]) != MIX_NAMES or x["candidate_sha256"] != c_hash:
        raise ValueError("Mixed candidate order or choice source is invalid")
    return c, x, c_hash


def score():
    from qwen_runtime import V1Scorer

    register = MIX / "evaluation-registration.json"
    if not register.exists():
        write_local(register, {"protocol_sha256": digest(PROTOCOL), "method_sha256": digest(Path(__file__)),
                     "candidate_lock_sha256": digest(MIX / "candidate-lock.json"),
                     "choices_lock_sha256": digest(MIX / "choices-lock.json"), "new_scores_opened": False})
    if read(register)["method_sha256"] != digest(Path(__file__)):
        raise ValueError("Post-hoc evaluation code changed successively")
    roster, menu, lock = sequence()
    with stage_lock("mixed-menu-score"):
        scorer = None
        start = monotonic()
        for i, case in enumerate(roster, 1):
            c, _, receipt_sha = records(case, menu, lock)
            token = c["token"]
            target = MIX / "scores" / (token + ".json")
            if target.is_file():
                if read(target)["candidate_sha256"] != receipt_sha:
                    raise ValueError("Formal mixed score refers to a different candidate")
                continue
            scorer = V1Scorer() if scorer is None else scorer
            rows = scorer.score(case, c["actions"])
            if [a["candidate_index"] for a in rows] != list(range(12)):
                raise ValueError("Official mix order changed")
            write_local(target, {"token": token, "candidate_sha256": receipt_sha,
                        "scores": [{**r, "candidate_name": MIX_NAMES[j]} for j, r in enumerate(rows)]})
            if i % 12 == 0:
                print(f"Post-hoc officially scored {i}/{len(roster)} in {monotonic()-start:.2f}s", flush=True)
        write_local(MIX / "scoring-state.json", {"complete": len(roster), "world_action_calls": len(roster) * 12,
                    "candidate_lock_sha256": digest(MIX / "candidate-lock.json"), "seconds": monotonic()-start})


def summaries(features, official):
    size = len(features)
    c = confidence([r["session"] for r in features])
    unsafe = official[:, :, 1] != 1
    mix = unsafe[:, 1:13]
    all_with_p = unsafe[:, :13]
    different = mix.any(1) & ~mix.all(1)
    selected = {"n": size, "full_drives": len({r["session"] for r in features}),
                "any_collision_in_twelve_mixes_cases": int(mix.any(1).sum()), "all_twelve_collision_cases": int(mix.all(1).sum()),
                "mixed_binary_safety_in_twelve_cases": int(different.sum()), "mixed_binary_safety_in_twelve_rate": c(different),
                "differing_binary_safety_with_original_p_cases": int((all_with_p.any(1) & ~all_with_p.all(1)).sum()),
                "mixed_candidate_contact_count": int(mix.sum()), "cases_with_exact_duplicate_mix": sum(r["duplicate_within_mixes"] for r in features),
                "mixes_equal_to_an_original_endpoint": sum(r["mixes_equal_to_an_endpoint"] for r in features),
                "per_candidate": {}, "per_mixing_fraction": {}, "policies": {}}
    for i, name in enumerate(ACTION_ORDER):
        q = official[:, i]
        selected["per_candidate"][name] = {"pdms": c(100*q[:, 0]), "official_responsibility_collision_count": int(unsafe[:, i].sum()),
                "official_responsibility_collision_rate": c(unsafe[:, i]), "ttc_0_100": c(100*q[:, 4]), "progress_0_100": c(100*q[:, 3]),
                "other_components_0_100": {k: float(100*v) for k, v in zip(FIELDS[1:], q[:, 1:].mean(0), strict=True)}}
    for j, weight in enumerate(LAMBDAS):
        q = official[:, 1:13][:, j::3]
        b = (q[:, :, 1] != 1)
        selected["per_mixing_fraction"][str(weight)] = {"calls": int(b.size), "official_collisions": int(b.sum()),
                "collision_rate_scene_clustered": c(b.mean(1)), "pdms_0_100": c(100*q[:, :, 0].mean(1)),
                "ttc_0_100": c(100*q[:, :, 4].mean(1)), "progress_0_100": c(100*q[:, :, 3].mean(1))}
    ref = official[:, 0, 0]
    medoid = official[np.arange(size), [r["choices"]["medoid_with_p"] for r in features], 0]
    for name in features[0]["choices"]:
        idx = [r["choices"][name] for r in features]
        q = official[np.arange(size), idx]
        hit = q[:, 1] != 1
        selected["policies"][name] = {"pdms": c(100*q[:, 0]), "pdms_minus_original_p": c(100*(q[:, 0]-ref)),
            "pdms_minus_medoid_with_p": c(100*(q[:, 0]-medoid)), "collision_count": int(hit.sum()), "collision_rate": c(hit),
            "ttc_0_100": c(100*q[:, 4]), "progress_0_100": c(100*q[:, 3]), "kept_original_p": idx.count(0)}
    selected["oracle_13"] = {"pdms": c(100*official[:, :13, 0].max(1)),
                              "pdms_minus_original_p": c(100*(official[:, :13, 0].max(1)-ref))}
    return selected


def summarize():
    roster, menu, sel = sequence()
    prior = read(OUT / "summary.json")
    rows, scored = [], []
    for case in roster:
        token = case["query"]["token"]
        c, x, h = records(case, menu, sel)
        new_path = MIX / "scores" / (token + ".json")
        fresh = read(new_path)
        old_path = token_path("scores", case)
        if digest(old_path) != prior["official_score_sha256"][token] or fresh["candidate_sha256"] != h:
            raise ValueError("Prior endpoints or new official responses changed")
        ends = read(old_path)["scores"]
        q = [ends[0], *fresh["scores"], *ends[-4:]]
        if tuple(r["candidate_name"] for r in q) != ACTION_ORDER:
            raise ValueError("Incorrect official action join across mixed and prior endpoints")
        numeric = np.asarray([[r[field] for field in FIELDS] for r in q])
        if not np.isfinite(numeric).all() or np.any((numeric < 0) | (numeric > 1)):
            raise ValueError("Invalid recorded official metric")
        rows.append({"token": token, "session": case["session"], "risk_class": case["risk_class"], "choices": x["choices"],
                    "duplicate_within_mixes": bool(c["exact_duplicates_within_twelve"]),
                    "mixes_equal_to_an_endpoint": c["mixed_exact_equal_any_endpoint_count"], "new_official_sha256": digest(new_path),
                    "old_official_sha256": digest(old_path), "scores_0_100": (100*numeric).tolist()})
        scored.append(numeric)
    a = np.asarray(scored)
    groups = {"full": np.ones(len(rows), dtype=bool), **{k: np.asarray([r["risk_class"] == k for r in rows]) for k in CLASSES}}
    out_rows = MIX / "scored-rows.json"
    write_local(out_rows, {"action_order": list(ACTION_ORDER), "official_components": list(FIELDS), "rows": rows})
    out = MIX / "summary.json"
    write_local(out, {"posthoc_on_previously_scored_same_96_inputs": True, "reused_official_endpoints_per_scene": 5,
              "new_official_calls": len(rows)*12, "populations": {k: summaries([r for r, p in zip(rows, use, strict=True) if p], a[use])
                for k, use in groups.items()}, "scored_rows_sha256": digest(out_rows),
                "candidate_lock_sha256": digest(MIX / "candidate-lock.json"), "choices_lock_sha256": digest(MIX / "choices-lock.json")})
    write_local(MIX / "acceptance.json", {"status": "accepted", "cases": len(rows), "posthoc_mixed_new_official_calls": 12*len(rows),
                    "unchanged_prior_official_endpoint_rows": len(rows)*5, "summary_sha256": digest(out), "scored_rows_sha256": digest(out_rows)})
    print(f"Accepted {len(rows)} post-hoc cases with twelve fresh officially tracked blends each", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "summarize"))
    a = p.parse_args()
    if a.stage == "score":
        score()
    else:
        summarize()
