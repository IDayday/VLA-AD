"""Post-lock probe cross-tabs and the official rule for a contact witness."""

from collections import Counter
from pathlib import Path

import numpy as np

from natural_actor_transfer import IN, INPUT, OUT, NAMES, Official, compare_endpoints, digest, read, require, roster, write_local


def witness(item, case, official, nofault):
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_utils import get_collision_type
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex, MultiMetricIndex

    token = item["token"]
    cache = official.load(case)
    arr = OUT / "sealed-geometry" / (token + ".npz")
    require(digest(arr) == item["sealed_geometry_sha256"], "Witness execution already changed")
    with np.load(arr, allow_pickle=False) as record:
        state = record["ego_states_world"]
    obs = cache.observation
    official.scorer.score_proposals(state, obs, cache.centerline, cache.route_lane_ids, cache.drivable_area_map)
    require(np.array_equal(official.scorer._multi_metrics[MultiMetricIndex.NO_COLLISION], nofault),
            "Official witness scorer disagrees with independent risk-panel receipt")
    collisions = []
    track = case["screening_target"]["track_token"]
    for j, step in enumerate(item["first_contact_tick"][:7]):
        if step < 0:
            continue
        shape = official.scorer._ego_polygons[j, step]
        require(track in obs[step].intersects(shape), "Official occupancy search missed the stored contact")
        other = obs.unique_objects[track]
        kind = get_collision_type(state[j, step], shape, other, obs[step][track])
        flags = official.scorer._ego_areas[j, step]
        collisions.append({"candidate": NAMES[j], "first_contact_tick": step, "first_contact_seconds": step / 10,
                           "official_collision_type_at_contact": kind.name, "official_no_at_fault_score": float(nofault[j]),
                           "preexisting_track_exclusion": track in obs.collided_track_ids,
                           "ego_in_multiple_lanes": bool(flags[EgoAreaIndex.MULTIPLE_LANES]),
                           "ego_in_non_drivable_area": bool(flags[EgoAreaIndex.NON_DRIVABLE_AREA]),
                           "ego_screened_target_category": case["screening_target"]["category"]})
    return {"token": token, "risk_class": item["risk_class"], "exact_target_track_token": track, "contacts": collisions}


def main():
    label_path = OUT / "target-truth.json"
    result = read(label_path)
    lock = read(OUT / "blind-lock.json")
    require(result["blind_lock_sha256"] == digest(OUT / "blind-lock.json") and lock["input_sha256"] == digest(INPUT),
            "Audit requires the sealed 96-case analysis")
    cases = {c["query"]["token"]: c for c in roster()}
    inputs = result["rows"]
    require(len(inputs) == len(cases), "The diagnostic requires all target and official pairs")
    official, receipts = {}, {}
    for r in inputs:
        t = r["token"]
        p = IN / "scores" / f"{t}.json"
        s = read(p)
        require(s["token"] == t and s["choices_sha256"] == r["choice_sha256"]
                and tuple(v["candidate_name"] for v in s["scores"]) == NAMES, "Audit endpoint receipt changed")
        official[t] = np.asarray([v["no_at_fault_collisions"] for v in s["scores"]])
        receipts[t] = digest(p)
    probe = {}
    for group in ("all", "closing_lead", "crossing_cut_in"):
        rows = [r for r in inputs if group == "all" or r["risk_class"] == group]
        pairs = [(r["contact"][7:], official[r["token"]][7:] < 1) for r in rows]
        probe[group] = {**compare_endpoints(pairs),
                        "cases_with_any_positive_probe": sum(any(r["contact"][7:]) for r in rows),
                        "target_contact_by_probe": {name: sum(r["contact"][7+j] for r in rows) for j, name in enumerate(NAMES[7:])},
                        "official_probe_no_at_fault_score_counts": dict(Counter(str(float(x)) for r in rows for x in official[r["token"]][7:]))}
    executor = Official()
    examples = [witness(r, cases[r["token"]], executor, official[r["token"]]) for r in inputs if any(r["contact"][:7])]
    write_local(OUT / "endpoint-audit.json", {"analysis_scope": "Post-lock endpoint/probe diagnostics; no certificate refit",
                "target_truth_sha256": digest(label_path), "official_receipts_sha256": receipts,
                "four_probe_contact_vs_at_fault": probe, "seven_target_contact_witnesses": examples})
    print(probe, examples, flush=True)


if __name__ == "__main__":
    main()
