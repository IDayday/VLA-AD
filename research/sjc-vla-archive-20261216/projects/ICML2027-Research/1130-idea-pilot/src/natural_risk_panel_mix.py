"""Freeze the single requested post-hoc NAVSIM trajectory interpolation recipe."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import monotonic

import joblib
import numpy as np

from motion_clearance import geometry
from natural_risk_panel import MANIFEST, OUT
from natural_risk_panel_run import MODEL, PROBES, SOURCE_METHODS, stage_lock, token_path
from navsim_motion_clearance_choices import WEIGHTS
from navsim_motion_run import action
from navsim_native_bank import consensus_cost
from qwen_cohort import digest, read, write_local
from world_pair_physics import controls_for_native, rollout_ego

MIX = OUT / "mixed-menu"
PROTOCOL = OUT / "mixed-menu-protocol.md"
LAMBDAS = (.25, .5, .75)
MIX_NAMES = tuple(f"{name}_lambda{round(x * 100):03d}" for name in PROBES for x in LAMBDAS)
NATIVE_GRID = np.arange(1, 51) * .1
SUBMISSION_GRID = np.arange(9) * .5
_MODELS = None


def wrap(yaw):
    return np.arctan2(np.sin(yaw), np.cos(yaw))


def eight_to_adapter(poses):
    """Make a 10 Hz storage adapter while preserving the actual eight submitted poses exactly."""
    p = np.vstack((np.zeros(3), np.asarray(poses, dtype=np.float32)))
    p[:, 2] = np.unwrap(p[:, 2])
    scaffold = np.column_stack([np.interp(NATIVE_GRID, SUBMISSION_GRID, p[:, i]) for i in range(3)])
    scaffold[:, 2] = wrap(scaffold[:, 2])
    scaffold[4:40:5] = poses
    return scaffold.astype(np.float32)


def blend(p, probe, multiplier):
    xy = (1 - multiplier) * p[:, :2] + multiplier * probe[:, :2]
    yaw = wrap(p[:, 2] + multiplier * wrap(probe[:, 2] - p[:, 2]))
    return np.column_stack((xy, yaw)).astype(np.float32)


def fingerprint(poses):
    return sha256(np.ascontiguousarray(poses, dtype="<f4").tobytes()).hexdigest()


def original(case, original_lock):
    path = token_path("choices", case)
    identifier = case["query"]["token"]
    if original_lock["choices_sha256"][identifier] != digest(path):
        raise ValueError("The accepted original/probe source candidates changed")
    a = read(path)["actions"]
    records = [a[0], *a[-4:]]
    if tuple(r["candidate_name"] for r in records) != ("original_p", *PROBES):
        raise ValueError("Trajectory endpoints bind to a different original menu")
    frames = {r["candidate_name"]: np.asarray(r["submitted_trajectory"], dtype=np.float32) for r in records}
    if any(v.shape != (8, 3) or not np.isfinite(v).all() for v in frames.values()):
        raise ValueError("Expected eight finite rear-axle-local poses for all endpoints")
    return path, frames


def candidate(case, original_lock):
    pth, source = original(case, original_lock)
    p = source["original_p"].astype(float)
    candidates = []
    for name in PROBES:
        probe = source[name].astype(float)
        for lam in LAMBDAS:
            j = len(candidates)
            poses = blend(p, probe, lam)
            record = {"head": "posthoc_mixed", "candidate_name": MIX_NAMES[j], "candidate_index": j,
                      "action_seed": -25 - j, "probe": name, "lambda": lam, "submitted_sha256": fingerprint(poses)}
            candidates.append(action(record, eight_to_adapter(poses)))
    endpoints = {k: {"xy_yaw": v.tolist(), "sha256": fingerprint(v)} for k, v in source.items()}
    all_ids = [c["submitted_sha256"] for c in candidates]
    duplicates = {key: sum(q == key for q in all_ids) for key in set(all_ids) if all_ids.count(key) > 1}
    return {"token": case["query"]["token"], "session": case["session"], "risk_class": case["risk_class"],
            "main_choice_source_sha256": digest(pth), "endpoints": endpoints, "actions": candidates,
            "exact_duplicates_within_twelve": duplicates,
            "mixed_exact_equal_any_endpoint_count": sum(k in {r["sha256"] for r in endpoints.values()} for k in all_ids)}


def freeze():
    lock = OUT / "choices-lock.json"
    register = read(OUT / "evaluation-registration.json")
    previous = read(lock)
    if register["target_outcomes_opened"] or previous["manifest_sha256"] != digest(MANIFEST):
        raise ValueError("Wrong original input/choice ancestry")
    roster = read(MANIFEST)["cases"]
    committed = MIX / "candidate-lock.json"
    with stage_lock("mixed-menu-freeze"):
        if committed.exists():
            old = read(committed)
            if (old["protocol_sha256"] != digest(PROTOCOL) or old["source_choices_sha256"] != digest(lock)
                    or any(digest(MIX / "candidates" / (t + ".json")) != h for t, h in old["candidate_receipt_sha256"].items())):
                raise ValueError("The frozen twelve-way recipe no longer matches its receipts")
            return
        hashes = {}
        t = monotonic()
        for case in roster:
            r = candidate(case, previous)
            filepath = MIX / "candidates" / (r["token"] + ".json")
            write_local(filepath, r)
            hashes[r["token"]] = digest(filepath)
        write_local(committed, {"status": "posthoc_input_and_recipe_locked_before_new_scores", "cases": len(hashes),
                    "source_manifest_sha256": digest(MANIFEST), "source_choices_sha256": digest(lock),
                    "protocol_sha256": digest(PROTOCOL), "candidate_receipt_sha256": hashes,
                    "source_code_sha256": digest(Path(__file__)), "candidate_names": list(MIX_NAMES),
                    "source_model_sha256": digest(MODEL), "lambdas": list(LAMBDAS), "seconds": monotonic() - t})
        print(f"Frozen {len(hashes)} cases ×12 mixed targets, {monotonic()-t:.2f}s", flush=True)


def initialize():
    global _MODELS
    models = joblib.load(MODEL)
    _MODELS = {k: models[k] for k in SOURCE_METHODS}


def select_one(work):
    token, expected = work
    f = MIX / "candidates" / (token + ".json")
    if digest(f) != expected:
        raise ValueError("A mixed candidate moved after freezing its input")
    r = read(f)
    observed_path = OUT / "perception" / (token + ".json")
    perception = read(observed_path)
    static = np.asarray(perception["static12"])
    v = np.asarray(perception["speed_support_mps"])
    ego = np.r_[0., 0., 0., max(0., static[0]), static[1]]
    p = np.asarray(r["endpoints"]["original_p"]["xy_yaw"], dtype=np.float32)
    submitted = np.concatenate([p[None], np.asarray([a["submitted_trajectory"] for a in r["actions"]])])
    paths = np.asarray([rollout_ego(ego, controls_for_native(eight_to_adapter(a), ego, 4))[:, :3] for a in submitted])
    _, distance = geometry(paths, v)
    medoid = int(np.argmin(consensus_cost(submitted)))
    choices = {"original_p": 0, "medoid_with_p": medoid, "medoid_mixes_only": 1 + int(np.argmin(consensus_cost(submitted[1:])))}
    risk = {}
    for k, model in _MODELS.items():
        p_hit = WEIGHTS @ model.risk(static, paths, v)
        best = int(np.argmax((1 - p_hit) * distance))
        choices[k + "_all"] = best
        choices[k + "_front"] = best if perception["physical_applicability"] else medoid
        risk[k] = p_hit.tolist()
    target = MIX / "choices" / (token + ".json")
    write_local(target, {"token": token, "candidate_sha256": expected, "causal_perception_sha256": digest(observed_path),
                          "choices": choices, "risk": risk, "distance_m": distance.tolist()})
    return token, digest(target)


def choices(workers):
    reg = MIX / "candidate-lock.json"
    lock = read(reg)
    if lock["source_code_sha256"] != digest(Path(__file__)) or lock["source_model_sha256"] != digest(MODEL):
        raise ValueError("Frozen mixture or student code/checkpoint changed")
    with stage_lock("mixed-menu-choices"):
        done, queue = {}, []
        start = monotonic()
        for t, h in lock["candidate_receipt_sha256"].items():
            existing = MIX / "choices" / (t + ".json")
            if existing.is_file():
                x = read(existing)
                if x["candidate_sha256"] != h or x["causal_perception_sha256"] != digest(OUT / "perception" / (t + ".json")):
                    raise ValueError("Earlier score-blind choice differs from its candidates")
                done[t] = digest(existing)
            else:
                queue.append((t, h))
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
            for token, h in pool.map(select_one, queue):
                done[token] = h
                if len(done) % 12 == 0:
                    print(f"Post-hoc menu blind choices {len(done)}/{len(lock['candidate_receipt_sha256'])}", flush=True)
        write_local(MIX / "choices-lock.json", {"candidate_lock_sha256": digest(reg), "chooser_sha256": digest(Path(__file__)),
                    "choice_receipt_sha256": done, "new_official_scores_opened": False, "seconds": monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "choose"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        choices(args.workers)
