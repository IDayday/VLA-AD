"""Repeat the locked single-target teacher on the predeclared post-analysis blend menu."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from build_candidate_bank import write_npz
import natural_actor_transfer as original
from natural_actor_transfer_sat import GRIDS, candidate_states, domain, SAFE, HIT, UNKNOWN
from qwen_cohort import digest, read, write_local
from world_view_inputs import require


OUT = original.OUT / "mix"
ROOT = original.IN / "mixed-menu"
CANDIDATE_LOCK = ROOT / "candidate-lock.json"
PROTOCOL = OUT / "protocol.json"
PROBES = original.NAMES[7:]
WEIGHTS = (.25, .5, .75)
NAMES = tuple(f"{probe}_lambda{int(100 * fraction):03}" for probe in PROBES for fraction in WEIGHTS)


def register():
    original.check_protocol()
    original.freeze(PROTOCOL, {"schema": 1, "original_input_sha256": digest(original.INPUT),
        "original_target_lock_sha256": digest(original.OUT / "blind-lock.json"),
        "original_method_protocol_sha256": digest(original.PROTO), "cases": 96, "group_counts": [48, 48],
        "probe_amount": 4, "original_probe_actions": list(PROBES), "new_targets": list(NAMES),
        "blend_probe_weights": list(WEIGHTS), "blend_rule": "Same-clock original rear-axle pose, XY affine and shortest wrapped yaw difference",
        "analysis_scope": "Post-primary fixed candidate menu in the same 96 drives and the same preselected track identities",
        "time_s": original.TIMES.tolist(), "always_clear": "All target slots predicted clear, denominator all evaluated targets",
        "release_order": ["candidate source lock", "seal 12 trajectories without target outcomes", "all-case new blind certificate lock", "target intersections", "official full-scene fault receipts"]})


def check():
    original.check_protocol()
    protocol = read(PROTOCOL)
    require(protocol["original_input_sha256"] == digest(original.INPUT)
            and protocol["original_target_lock_sha256"] == digest(original.OUT / "blind-lock.json")
            and protocol["original_method_protocol_sha256"] == digest(original.PROTO) and protocol["new_targets"] == list(NAMES),
            "Original natural target setup changed")


def candidate_path(token):
    return ROOT / "candidates" / f"{token}.json"


def native_lock(roster):
    lock = read(CANDIDATE_LOCK)
    tokens = {c["query"]["token"] for c in roster}
    hashes = lock["candidate_receipt_sha256"]
    require(lock["status"] == "posthoc_input_and_recipe_locked_before_new_scores" and lock["candidate_names"] == list(NAMES)
            and lock["source_manifest_sha256"] == digest(original.INPUT)
            and lock["source_choices_sha256"] == digest(original.IN / "choices-lock.json")
            and set(hashes) == tokens and all(digest(candidate_path(t)) == hashes[t] for t in tokens),
            "The new source lock must identify every actual ordered candidate receipt")
    return digest(CANDIDATE_LOCK), hashes


def verify_submission(token, candidate, old):
    rows = candidate["actions"]
    require(candidate["token"] == token and tuple(r["candidate_name"] for r in rows) == NAMES
            and tuple(r["candidate_index"] for r in rows) == tuple(range(12)), "Mixed candidate order or identity changed")
    base = np.asarray(old["actions"][0]["submitted_trajectory"], dtype=np.float64)
    previous = np.asarray([r["submitted_trajectory"] for r in old["actions"][7:]], dtype=np.float64)
    expected = []
    for probe in previous:
        for w in WEIGHTS:
            p = (1 - w) * base + w * probe
            p[:, 2] = original.wrap(base[:, 2] + w * original.wrap(probe[:, 2] - base[:, 2]))
            expected.append(p)
    actual = np.asarray([r["submitted_trajectory"] for r in rows], dtype=np.float64)
    native = np.asarray([r["native_trajectory"] for r in rows], dtype=np.float64)
    expected = np.asarray(expected)
    require(actual.shape == (12, 8, 3) and native.shape == (12, 50, 3) and np.array_equal(actual, native[:, 4:40:5])
            and np.allclose(actual[:, :, :2], expected[:, :, :2], atol=2e-6, rtol=1e-7)
            and np.max(np.abs(original.wrap(actual[:, :, 2] - expected[:, :, 2]))) < 2e-6,
            "New actions differ from the fixed input-only convex blend")
    return actual


def replay(plans, cache, engine):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    initial = cache.ego_state
    vehicle = initial.car_footprint.vehicle_parameters
    require(np.allclose([vehicle.length, vehicle.width, vehicle.rear_axle_to_center], engine.lwo, atol=1e-10),
            "Mixed board differs from official vehicle geometry")
    sampling = TrajectorySampling(num_poses=8, interval_length=.5)
    reference = get_trajectory_as_array(cache.trajectory, engine.sampling, initial.time_point)
    states = []
    for plan in plans:
        transformed = transform_trajectory(Trajectory(plan, sampling), initial)
        expected = get_trajectory_as_array(transformed, engine.sampling, initial.time_point)
        states.append(engine.simulator.simulate_proposals(np.stack((reference, expected)), initial)[1])
    full = np.asarray(states)
    require(full.shape == (12, 41, 11) and np.isfinite(full).all()
            and np.array_equal(full[:, 0, :3], np.broadcast_to(initial.rear_axle.serialize(), (12, 3))),
            "Official blend trajectories do not share their exact executed initial state")
    return full, state_array_to_coords_array(full, engine.car)


def seal_one(case, engine, past):
    t = case["query"]["token"]
    dst = OUT / "receipts" / f"{t}.json"
    vessel = candidate_path(t)
    if not vessel.exists():
        return False
    sha = digest(vessel)
    if dst.exists():
        require(read(dst)["mixed_candidate_sha256"] == sha, "New choices changed after per-case sealing")
        return True
    old_choice = original.IN / "choices" / f"{t}.json"
    require(digest(old_choice) == past["choices_sha256"], "Original evidence roster changed")
    plans = verify_submission(t, read(vessel), read(old_choice))
    start = perf_counter()
    cache = engine.load(case)
    target, audit = original.target_geometry(case, cache)
    decoded = perf_counter() - start
    base = {"token": t, "mixed_candidate_sha256": sha, "risk_class": case["risk_class"], "session": case["session"],
            "old_blind_input_sha256": past["blind_input_sha256"], "cache_decode_and_target_s": decoded}
    if target is None:
        write_local(dst, {**base, **audit, "status": "unavailable"})
        return True
    start = perf_counter()
    objects, coords = replay(plans, cache, engine)
    track_time = perf_counter() - start
    public, private = original.public_private(case, engine, objects, coords, target)
    original_public = original.blind_input(past)
    shared_fields = set(public) - {"paths41"}
    require(all(np.array_equal(public[k], original_public[k]) for k in shared_fields), "Main and mixed teacher motion or car differs")
    public["paths41"] = np.concatenate((public["paths41"], original_public["paths41"][7:]))
    public["probe_contact"] = original_public["probe_contact"]
    require(set(public) == original.BASIC and public["paths41"].shape == (16, 41, 3), "Unexpected private-to-public layout")
    bsha = write_npz(OUT / "blind" / (t + ".npz"), **public)
    psha = write_npz(OUT / "sealed-geometry" / (t + ".npz"), **private)
    write_local(dst, {**base, "status": "sealed", "blind_input_sha256": bsha, "sealed_geometry_sha256": psha,
                     "official_replay_s": track_time})
    return True


def receipts(roster):
    return [read(OUT / "receipts" / f"{row['query']['token']}.json") for row in roster]


def collect(roster, follow):
    _, parent = original.locked_collection(roster)
    old = {r["token"]: r for r in parent}
    engine = original.Official()
    done = set()
    while True:
        for row in roster:
            t = row["query"]["token"]
            if t not in done and seal_one(row, engine, old[t]):
                done.add(t)
        print(f"New trajectories sealed {len(done)}/96", flush=True)
        if len(done) == 96 or not follow:
            break
        sleep(5)
    if follow:
        while not CANDIDATE_LOCK.is_file():
            sleep(5)
    if len(done) == 96:
        source, hashes = native_lock(roster)
        index = receipts(roster)
        require(all(r["mixed_candidate_sha256"] == hashes[r["token"]] for r in index), "Mixed candidate changes before source lock")
        write_local(OUT / "collection.json", {"candidate_lock_sha256": source, "rows": index})


def certified(b, params, resolution):
    xy, yaw, present, position_error, yaw_error = params
    support = domain(resolution, position_error, yaw_error)
    paths = b["paths41"]
    car = b["ego_vehicle_lwo"]
    states = lambda p: candidate_states(p, xy, yaw, present, car, support)
    alive = np.ones((len(support[0]) - 1) * support[1].shape[1], dtype=bool)
    for p, hit in zip(paths[12:], b["probe_contact"], strict=True):
        alive &= states(p) != (SAFE if hit else HIT)
    result = []
    for path in paths[:12]:
        z = states(path)[alive]
        result.append(int(z[0]) if len(z) and np.all(z == z[0]) else UNKNOWN)
    return result, int(alive.sum())


def lock_blind(roster):
    sha, candidates = native_lock(roster)
    index = receipts(roster)
    bundle = []
    for j, row in enumerate(index, 1):
        token = row["token"]
        require(row["mixed_candidate_sha256"] == candidates[token], "New private package is for a stale candidate")
        if row["status"] != "sealed":
            continue
        p = OUT / "blind" / (token + ".npz")
        require(digest(p) == row["blind_input_sha256"], "Public mixed data stale")
        with np.load(p, allow_pickle=False) as f:
            require(set(f.files) == original.BASIC and f["token"].item() == token, "Unsafe blind schema")
            b = {key: f[key] for key in f.files}
        require(b["paths41"].shape == (16, 41, 3) and np.array_equal(b["b_relative_xy"][0], np.zeros(2)),
                "Blind mix must use official states and no initial phase")
        model = {"A": (b["a_relative_xy"], b["a_yaw"], np.ones(41, dtype=bool), b["a_position_error"], b["a_yaw_error"]),
                 "B": (b["b_relative_xy"], b["b_yaw"], b["b_presence"], np.zeros(41), np.zeros(41))}
        pred = {}
        for kind, params in model.items():
            for grid, resolution in GRIDS.items():
                started = perf_counter()
                states, remain = certified(b, params, resolution)
                pred[kind + "_" + grid] = {"certificate": states, "remaining_cells": remain, "seconds": perf_counter() - started}
        bundle.append({"token": token, "blind_input_sha256": digest(p), "predictions": pred})
        if j % 12 == 0:
            print(f"New blind certificate {j}/96", flush=True)
    target = OUT / "blind-predictions.json"
    require(not (OUT / "target-truth.json").exists(), "New outcome already decoded before current lock")
    if not target.exists():
        write_local(target, {"action_order": list(NAMES), "rows": bundle})
    else:
        historic = read(target)
        require([[(k,v["certificate"]) for k,v in r["predictions"].items()] for r in historic["rows"]] ==
                [[(k,v["certificate"]) for k,v in r["predictions"].items()] for r in bundle], "Rebuilt blind predictions differ")
    original.freeze(OUT / "blind-lock.json", {"status": "locked_without_any_mixed_target_outcomes", "cases": len(bundle),
                    "candidate_lock_sha256": sha, "input_sha256": digest(original.INPUT), "protocol_sha256": digest(PROTOCOL),
                    "input_sha256_by_case": {r["token"]: r["blind_input_sha256"] for r in bundle},
                    "prediction_sha256": digest(target), "code_sha256": original.bind([Path(__file__), Path(__file__).with_name("natural_actor_transfer_sat.py")])})


def release(roster):
    lock = read(OUT / "blind-lock.json")
    source, choices = native_lock(roster)
    require(lock["status"] == "locked_without_any_mixed_target_outcomes" and lock["candidate_lock_sha256"] == source
            and lock["prediction_sha256"] == digest(OUT / "blind-predictions.json")
            and lock["protocol_sha256"] == digest(PROTOCOL), "New targets cannot be opened before the bound blind lock")
    original.Official()
    rows = []
    for row in receipts(roster):
        t = row["token"]
        if row["status"] != "sealed":
            continue
        source = OUT / "sealed-geometry" / (t + ".npz")
        require(choices[t] == row["mixed_candidate_sha256"] and digest(source) == row["sealed_geometry_sha256"]
                and row["blind_input_sha256"] == lock["input_sha256_by_case"][t], "Independent new execution is not bound to the blind inputs")
        with np.load(source, allow_pickle=False) as f:
            hits, first, seconds = original.contact_labels(f["ego_coords_world"], f["actor_corners_world"], f["present"])
            geo = np.r_[f["target_phase_m"].item(), f["target_dimensions_lw"]]
        require(hits.shape == first.shape == (12,), "Mixed evaluation origin changed")
        support = (original.GAP_RANGE, original.LENGTH_RANGE, original.WIDTH_RANGE)
        rows.append({"token": t, "session": row["session"], "risk_class": row["risk_class"], "contact": hits.tolist(),
                     "first_contact_tick": first.tolist(), "direct_geometry_s": seconds, "official_replay_s": row["official_replay_s"],
                     "cache_decode_and_target_s": row["cache_decode_and_target_s"], "mixed_candidate_sha256": choices[t],
                     "in_protected_geometry_support": all(lo <= x <= hi for x, (lo,hi) in zip(geo, support, strict=True))})
    entry = OUT / "target-truth.json"
    if not entry.exists():
        write_local(entry, {"blind_lock_sha256": digest(OUT / "blind-lock.json"), "action_order": list(NAMES), "rows": rows})
    else:
        require(read(entry)["blind_lock_sha256"] == digest(OUT / "blind-lock.json") and
                [r["contact"] for r in read(entry)["rows"]] == [r["contact"] for r in rows], "New independent outcomes changed")
    print(f"New target labels released after lock: {len(rows)}×12", flush=True)


def report(roster):
    b = read(OUT / "blind-lock.json")
    actual = read(OUT / "target-truth.json")
    require(b["prediction_sha256"] == digest(OUT / "blind-predictions.json") and actual["blind_lock_sha256"] == digest(OUT / "blind-lock.json"),
            "Some mixed targets were released outside their binding")
    predictions = {r["token"]: r["predictions"] for r in read(OUT / "blind-predictions.json")["rows"]}
    pairs = {}
    score_bind = {}
    for r in actual["rows"]:
        token = r["token"]
        pair = ROOT / "scores" / (token + ".json")
        if not pair.exists():
            continue
        data = read(pair)
        sha_candidates = r["mixed_candidate_sha256"]
        require(data["token"] == token and sha_candidates == data["candidate_sha256"]
                and tuple(e["candidate_name"] for e in data["scores"]) == NAMES, "Mixed official endpoint path differs from sealed candidate")
        pairs[token] = np.asarray([e["no_at_fault_collisions"] for e in data["scores"]])
        score_bind[token] = digest(pair)
    summary = {}
    for cls in ("all", "closing_lead", "crossing_cut_in"):
        rows = [r for r in actual["rows"] if cls == "all" or r["risk_class"] == cls]
        truth = np.asarray([r["contact"] for r in rows], dtype=bool)
        masks = {}
        for method in ("A_fine", "B_fine", "A_coarse", "B_coarse", "always_clear"):
            if method == "always_clear":
                pred = np.full(truth.shape, SAFE)
                elapsed = []
            else:
                details = [predictions[z["token"]][method] for z in rows]
                pred = np.asarray([p["certificate"] for p in details])
                elapsed = [p["seconds"] for p in details]
            support = np.asarray([r["in_protected_geometry_support"] for r in rows])
            if method.startswith("B_"):
                require(not np.any(((pred != 0) & ((pred > 0) != truth))[support]), "A deterministic script certificate contradicted its frozen support")
            masks[method] = {**original.confusion(pred, truth),
                "positive_slots_covered": int(((pred != 0) & truth).sum()),
                "positive_slot_certificate_coverage": float((pred[truth] != 0).mean()) if truth.any() else None,
                "positive_slot_contact_recall": float((pred[truth] > 0).mean()) if truth.any() else None,
                "cases_with_at_least_one_label": int((pred != 0).any(1).sum()),
                "cases_with_mixed_positive_certification": int(((pred > 0) & truth).any(1).sum()),
                "blind_certificate_cost": original.cost(elapsed)}
        compare = [(r["contact"], pairs[r["token"]] < 1) for r in rows if r["token"] in pairs]
        summary[cls] = {"cases": len(rows), "target_slots": truth.size, "target_contacts": int(truth.sum()),
                        "target_clears": int((~truth).sum()), "cases_with_target_contact": int(truth.any(1).sum()),
                        "by_candidate": {name: int(truth[:, i].sum()) for i, name in enumerate(NAMES)},
                        "method": masks, "official_vs_target": original.compare_endpoints(compare),
                        "official_no_at_fault_counts": dict(Counter(str(float(x)) for case in rows if case["token"] in pairs for x in pairs[case["token"]])),
                        "full_known_geometry_cost": original.cost([r["direct_geometry_s"] for r in rows]),
                        "official_replay_cost": original.cost([r["official_replay_s"] for r in rows])}
    write_local(OUT / "summary.json", {"roster_sha256": digest(original.INPUT), "scope": "Same 96 drives as original natural risk panel; fixed follow-up candidates",
                "target_truth_sha256": digest(OUT / "target-truth.json"), "blind_lock_sha256": digest(OUT / "blind-lock.json"),
                "paired_official_cases": len(pairs), "official_score_sha256": score_bind, "summary": summary})
    print({k: (v["cases"], v["target_contacts"], v["method"]["A_fine"]["correct_contact"],
                  v["method"]["B_fine"]["correct_contact"], v["method"]["B_fine"]["candidate_coverage"],
                  v["official_vs_target"].get("any_at_fault_penalty")) for k, v in summary.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "collect", "blind", "release", "report"))
    parser.add_argument("--follow", action="store_true")
    cli = parser.parse_args()
    if cli.stage == "register":
        register()
        return
    check()
    cases = original.roster()
    if cli.stage == "collect":
        collect(cases, cli.follow)
    elif cli.stage == "report" and cli.follow:
        report(cases)
        while not all((ROOT / "scores" / (r["query"]["token"] + ".json")).exists() for r in cases):
            sleep(5)
        report(cases)
    else:
        {"blind": lock_blind, "release": release, "report": report}[cli.stage](cases)


if __name__ == "__main__":
    main()
