"""Verify actual Alpamayo motion inputs, action tensors and physics receipts."""

from pathlib import Path

import numpy as np

from alpa15_motion_inputs import BRANCHES, CAPTURE_OFFSETS, PANEL, load_case, selected
from alpa15_motion_score import RESULTS
from qwen_cohort import PILOT, digest, read, write_local
from world_view_inputs import require


def summarize(records):
    labels = ("matched_minus_best_fixed_pp", "matched_minus_repeated_current_pp", "menu_opportunity_pp")
    values = {key: [row[key] for row in records] for key in labels}
    result = {}
    for key, scores in values.items():
        if scores:
            scores = np.asarray(scores)
            result[key] = {"mean": float(scores.mean()), "median": float(np.median(scores)),
                           "positive": int((scores > 1e-9).sum()), "negative": int((scores < -1e-9).sum()),
                           "ties": int((np.abs(scores) <= 1e-9).sum())}
    return {"cases": len(records), "statistics": result}


def run():
    records = []
    observations = []
    qwen_overlap = []
    settings = read(RESULTS / "panel/binding.json")
    manifest_sha = digest(PANEL)
    require(settings["manifest_sha256"] == manifest_sha, "Alpamayo inference bound to another input cohort")
    for entry, case in selected():
        case_id = case["id"]
        path = RESULTS / "panel" / f"{case_id}.json"
        score = RESULTS / "physics/alpa15" / f"{case_id}.json"
        if not path.is_file() or not score.is_file():
            observations.append({"id": case_id, "state": "missing", "prediction": path.is_file(), "score": score.is_file()})
            continue
        _, proof = load_case(entry, case)
        evidence = read(path)
        require(evidence["case"] == entry and evidence["input"] == proof and set(evidence["branches"]) == set(BRANCHES),
                "Actual Alpamayo inputs differ from the focal and causal capture evidence")
        require(tuple(t - proof["t0_us"] for t in proof["captures_us"]) == CAPTURE_OFFSETS,
                "Alpamayo request times differ from the causal contract")
        branches = evidence["branches"]
        for field in ("ego_history_sha256", "navigation", "expert_noise"):
            require(len({str(a[field]) for a in branches.values()}) == 1, f"Alpamayo common {field} changed")
        require(branches["slow"]["expert_noise"]["seed"] == entry["action_seed"] and
                branches["slow"]["expert_noise"]["shape"] == [1, 64, 2], "Wrong actual expert stochastic input")
        require(all(a["text_seed"] == entry["text_seed"] and np.asarray(a["native_xyz"]).shape == (64, 3)
                    for a in branches.values()), "Wrong native trajectory dimensions or text seed")
        score_binding = read(RESULTS / "physics/binding" / f"{case_id}.json")
        require(score_binding["source_sha256"] == digest(path) and score_binding["manifest_sha256"] == manifest_sha,
                "Physics scorer did not consume the same native decisions")
        seedrows = read(score)["seeds"]
        require(set(seedrows) == {str(entry["action_seed"])}, "Physical score seed changed")
        row = seedrows[str(entry["action_seed"])]
        records.append(row)
        require(np.asarray(row["scores_pp_of_nominal_proceed"]).shape == (2, 3), "Missing crossed physics cells")
        reference = PILOT / "results/motion-native/rl" / f"{case_id}.json"
        comparison = None
        if reference.is_file():
            old = read(reference)
            matching = [r for r in old["seeds"].values() if r["plans"] == row["plans"]]
            if len(matching) == 1 and old["horizon_s"] == 4:
                comparison, = matching
                qwen_overlap.append((row, comparison))
        observations.append({"id": case_id, "state": "complete", "group": case["group"],
                             "inference_sha256": digest(path), "score_sha256": digest(score),
                             "native_functional": {k: row[k] for k in ("same_text", "mean_plan_xy_difference_m",
                                  "matched_minus_best_fixed_pp", "matched_minus_repeated_current_pp", "menu_opportunity_pp")},
                             "inference_seconds": {name: a["elapsed_seconds"] for name, a in branches.items()},
                             "qwen_reference": str(reference) if comparison is not None else None})
    smoke_id = selected()[0][0]["id"]
    smoke = read(RESULTS / "smoke" / f"{smoke_id}.json")
    parity = smoke["branches"]["repeated_current"]["duplicate_focal_max_abs_delta"]
    require(parity <= 1e-6, "Same-input native GPU duplicate did not pass")
    result = {"expected": len(observations), "accepted": len(records), "cases": observations,
              "smoke_duplicate_focal_max_abs_delta_m": parity, "manifest_sha256": manifest_sha,
              "alpa15": summarize(records), "common_cases_alpa15": summarize([r for r, _ in qwen_overlap]),
              "common_cases_qwen_rl": summarize([r for _, r in qwen_overlap]),
              "interpretation": "Within-family whole-history against fixed plans, with each family's physical camera ages and action support."}
    write_local(RESULTS / "acceptance.json", result)
    print(f"Accepted {len(records)}/{len(observations)} real Alpamayo motion pairs, native parity {parity}", flush=True)


if __name__ == "__main__":
    run()
