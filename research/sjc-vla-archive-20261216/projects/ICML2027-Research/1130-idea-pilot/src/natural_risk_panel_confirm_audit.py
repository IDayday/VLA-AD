"""Independently validate the isolated confirmation candidates, probes and official labels."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from natural_risk_panel import MANIFEST as OLD
from natural_risk_panel_confirm import MANIFEST, ROOT
from qwen_cohort import PILOT, digest, read, write_local


def fingerprint(action):
    a = np.asarray(action["submitted_trajectory"], dtype="<f4")
    native = np.asarray(action["native_trajectory"], dtype="<f4")
    if a.shape != (8, 3) or native.shape != (50, 3) or not np.array_equal(a, native[4:40:5]):
        raise ValueError("A frozen official submission changed")
    return sha256(a.tobytes()).hexdigest()


def cache_duplicates(new_cases, old_cases):
    old_by_size = defaultdict(list)
    new_by_size = defaultdict(list)
    for rows, groups in ((new_cases, new_by_size), (old_cases, old_by_size)):
        for r in rows:
            path = Path(r["scoring"]["cache_v1"]).resolve()
            groups[path.stat().st_size].append((r["query"]["token"], path))
    pairs = []
    for size, cohort in new_by_size.items():
        previous = old_by_size[size]
        if len(cohort) == 1 and not previous:
            continue
        new = []
        old = [(token, digest(path)) for token, path in previous]
        for ident, path in cohort:
            h = digest(path)
            pairs.extend({"new_token": ident, "prior_token": k, "sha256": h, "relation": "old96"} for k, hh in old if hh == h)
            pairs.extend({"new_token": ident, "prior_token": k, "sha256": h, "relation": "within_new64"} for k, hh in new if hh == h)
            new.append((ident, h))
    return pairs


def verify():
    roster = read(MANIFEST)["cases"]
    old = read(OLD)["cases"]
    previous = PILOT / "results/natural-risk-panel"
    mixture = ROOT / "mixed-menu"
    original_lock = read(ROOT / "choices-lock.json")
    choice_mix = read(mixture / "choices-lock.json")
    mix_inputs = read(mixture / "candidate-lock.json")
    probe_candidate = read(ROOT / "probe-submission-lock.json")
    original_eval = read(ROOT / "summary.json")
    mixed_eval = read(mixture / "summary.json")
    n = len(roster)
    if len(set(r["scene"] for r in roster)) != n or set(r["session"] for r in roster) & set(r["session"] for r in old):
        raise ValueError("The new inputs are not independent of the old 96 on full drives")
    if mixed_eval["new_official_calls"] != 12*n or original_eval["official_single_candidate_calls"] != 11*n:
        raise ValueError("The official acceptance did not cover all newly requested actions")
    old_shapes = set()
    for r in old:
        raw = read(previous / "choices" / (r["query"]["token"]+".json"))
        old_shapes.update(fingerprint(x) for x in raw["actions"])
    input_hash, target_hash, mix_hash, probe_artifacts = {}, {}, {}, {}
    same_inputs = {"target7_cases_with_exact_8_pose_duplicates": 0, "all11_cases_with_exact_8_pose_duplicates": 0,
                   "mix12_cases_with_exact_8_pose_duplicates": 0, "new_target7_matches_an_old96_local_action": 0,
                   "new_mix12_matches_an_old96_local_action": 0, "mix12_equal_to_original_endpoint_actions": 0}
    for case in roster:
        token = case["query"]["token"]
        filename = token + ".json"
        candidates = ROOT / "choices" / filename
        scored = ROOT / "scores" / filename
        blended = mixture / "candidates" / filename
        mixed_scored = mixture / "scores" / filename
        probe = ROOT / "probe-submissions" / filename
        mixed_choice = mixture / "choices" / filename
        if (digest(candidates) != original_lock["choices_sha256"][token]
                or digest(scored) != original_eval["official_score_sha256"][token]
                or digest(probe) != probe_candidate["probe_candidate_sha256"][token]
                or digest(blended) != mix_inputs["candidate_receipt_sha256"][token]
                or digest(mixed_choice) != choice_mix["choice_receipt_sha256"][token]):
            raise ValueError(f"Official scores or blind masks do not match the frozen input at {token}")
        q, m = read(candidates), read(blended)
        d, s = read(scored), read(mixed_scored)
        if (len(q["actions"]) != 11 or len(m["actions"]) != 12 or len(d["scores"]) != 11 or len(s["scores"]) != 12
                or d["choices_sha256"] != digest(candidates) or s["candidate_sha256"] != digest(blended)):
            raise ValueError("Wrong original/probe/mixed official submission receipt")
        b, w = [fingerprint(a) for a in q["actions"]], [fingerprint(a) for a in m["actions"]]
        same_inputs["target7_cases_with_exact_8_pose_duplicates"] += len(set(b[:7])) != 7
        same_inputs["all11_cases_with_exact_8_pose_duplicates"] += len(set(b)) != 11
        same_inputs["mix12_cases_with_exact_8_pose_duplicates"] += len(set(w)) != 12
        same_inputs["new_target7_matches_an_old96_local_action"] += sum(h in old_shapes for h in b[:7])
        same_inputs["new_mix12_matches_an_old96_local_action"] += sum(h in old_shapes for h in w)
        same_inputs["mix12_equal_to_original_endpoint_actions"] += sum(h in {b[0], *b[7:]} for h in w)
        out = ROOT / "official-probes" / filename
        write_local(out, {"token": token, "probe_select_lock_sha256": digest(ROOT / "probe-submission-lock.json"),
                          "original_official_scores_sha256": digest(scored), "probes": d["scores"][-4:]})
        probe_artifacts[token] = digest(out)
        input_hash[token] = digest(candidates)
        target_hash[token] = digest(scored)
        mix_hash[token] = digest(mixed_scored)
    caches = cache_duplicates(roster, old)
    write_local(ROOT / "official-probes-lock.json", {"manifest_sha256": digest(MANIFEST),
                "probe_submission_lock_sha256": digest(ROOT / "probe-submission-lock.json"),
                "isolated_official_probe_receipts_sha256": probe_artifacts})
    write_local(ROOT / "official-truth-lock.json", {"manifest_sha256": digest(MANIFEST),
                "primary_choices_lock_sha256": digest(ROOT / "choices-lock.json"),
                "mixed_choice_lock_sha256": digest(mixture / "choices-lock.json"),
                "original_policy_candidate_receipts_sha256": input_hash, "original_target_and_probe_truth_sha256": target_hash,
                "all_mixed_truth_sha256": mix_hash, "independent_score_calls": 23*n})
    write_local(ROOT / "independent-acceptance.json", {"status": "accepted", "inputs_sha256": digest(MANIFEST), "cases": n,
                "independent_full_drives": len({r["session"] for r in roster}), "actual_qwen_rl_native_seed_calls": 4*n,
                "independent_official_score_calls": 23*n, "scores_sha256": digest(ROOT / "official-truth-lock.json"),
                "probe_sha256": digest(ROOT / "official-probes-lock.json"), "exact_trajectory_checks": same_inputs,
                "byte_equal_metric_cache_pairs": caches})
    print(f"{n} cases, frozen original and mixed choices, {23*n} checked official isolated calls. Exact-cache matches {len(caches)}.", flush=True)


if __name__ == "__main__":
    verify()
