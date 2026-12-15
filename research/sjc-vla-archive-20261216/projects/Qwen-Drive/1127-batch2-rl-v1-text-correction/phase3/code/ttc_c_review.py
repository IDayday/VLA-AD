"""Index current C labels that require follow-up against the TTC diagnostics."""
from base import WORK3, case, read, write


def risk_matches(simulation, submitted):
    shared = []
    for event in simulation["events"]:
        for reference in submitted["events"]:
            if event["track_token"] == reference["track_token"]:
                shared.append({
                    "track_token": event["track_token"],
                    "simulation_time_s": event["proposal_time_s"],
                    "simulation_projection_s": event["projection_offset_s"],
                    "submitted_time_s": reference["proposal_time_s"],
                    "submitted_projection_s": reference["projection_offset_s"],
                })
    return shared


def collect():
    prior = read(WORK3 / "history.json")
    report = {"shared_first_risk": [], "tracking_cause_to_confirm": [], "diagnostics_pending": []}
    for reviewer in range(1, 9):
        for path in sorted((WORK3 / "reviews" / str(reviewer)).glob("?" * 16 + ".json")):
            token = path.stem
            if token in prior:
                continue
            for directory in ("specialist", "spot-final"):
                adjudicated = WORK3 / "audit" / directory / path.name
                if adjudicated.is_file():
                    path = adjudicated
            review = read(path)
            if review["label"] != "C":
                continue
            scores = case(token)["scores"]
            low = {seed: score for seed, score in scores.items()
                   if score["score"] < 0.7 and score["time_to_collision_within_bound"] < 1}
            if not low:
                continue
            pure = [seed for seed, score in low.items()
                    if score["no_at_fault_collisions"] == score["drivable_area_compliance"] == 1]
            diagnostic = WORK3 / "ttc" / f"{token}.json"
            entry = {"token": token, "reviewer": reviewer, "review_path": str(path),
                     "diagnostic_path": str(diagnostic), "ttc_low_seeds": list(low),
                     "ttc_low_with_safety_intact": pure}
            if not diagnostic.is_file():
                report["diagnostics_pending"].append(entry)
                continue
            branches = read(diagnostic)["by_seed"]
            shared = {}
            relevant = {}
            for seed in low:
                sim = branches[seed]["simulation"]
                ref = branches[seed]["submitted_with_estimated_speed"]
                relevant[seed] = {"simulation_s": sim["first_ttc_s"], "submitted_s": ref["first_ttc_s"],
                                  "simulation_tracks": sorted({event["track_token"] for event in sim["events"]}),
                                  "submitted_tracks": sorted({event["track_token"] for event in ref["events"]})}
                common = risk_matches(sim, ref)
                if common:
                    shared[seed] = common
            entry["first_events"] = relevant
            if shared:
                entry["shared_first_risk"] = shared
                report["shared_first_risk"].append(entry)
            else:
                # Without a shared first target, geometry, comparable speed and the
                # visible lane still matter for the claim of a tracking-only cause.
                entry["safety_drop_seeds"] = [seed for seed in low if seed not in pure]
                report["tracking_cause_to_confirm"].append(entry)
    return report


if __name__ == "__main__":
    report = collect()
    write(WORK3 / "audit" / "ttc-c-review.json", report)
    print({key: len(rows) for key, rows in report.items()})
