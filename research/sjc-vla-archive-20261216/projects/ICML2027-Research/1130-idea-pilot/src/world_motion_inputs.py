"""Resolve late native HUGSIM ego histories with two exogenous actor-speed tracks."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from qwen_cohort import PILOT, digest, read, write_local
from world_view_inputs import DT, EXPOSURES, PAIR_BANK, POPULATION, ROOT as VIEW_ROOT
from world_view_inputs import actor_dimensions, archived_rollouts, background_key, is_constant_traffic
from world_view_inputs import logged_trace, overlaps, reconstituted_steering, require, verify_physics_archive, yaml_inputs
from world_pair_physics import wheelbase


ROOT = PILOT / "inputs/world-motion"
WORLDS = ("slow", "fast")
MANIFEST = ROOT / "manifest.json"
HISTORY_SECONDS = 1.5


@lru_cache(maxsize=1)
def sources():
    catalogs = {case["scenario_id"]: case for case in read(POPULATION)}
    strict = {row["pair_id"]: row for row in read(PAIR_BANK) if row["classification"] == "empty_vs_single"
              and row["config_exact"] and not row["exclusion_reasons"]
              and row["added_actor"]["planner"] == "ConstantPlanner"}
    require(len(strict) == 196, "Temporal interventions require the strict one-actor bank")
    base = {case["id"]: case for case in read(VIEW_ROOT / "manifest.json")["cases"]}
    return catalogs, strict, base, archived_rollouts()


@lru_cache(maxsize=128)
def archived_ego(scenario):
    archive_row = sources()[3][scenario]
    episode, frames, complete = verify_physics_archive(archive_row)
    require(all(not frame["obj_boxes"] for frame in frames), "Archived temporal source contains traffic")
    trace, ego = logged_trace(episode, archive_row, frames)
    source = {"path": str(episode), "trace_sha256": archive_row["evidence"]["inference_sha256"],
              "physics_sha256": complete["data_sha256"]}
    return ego, [row["action_seed"] for row in trace], source, complete["simulator_seed"]


@lru_cache(maxsize=1)
def constant_cases():
    return {case["id"]: case for case in read(MANIFEST)["cases"]}


def actor_displacement(relative_times, speeds, label, profile):
    """Distance along the shared actor heading from the common focal center."""
    delta = np.asarray(relative_times, dtype=np.float64)
    speed_end = speeds[label]
    linear = speed_end * delta
    if profile == "constant":
        return linear
    require(profile == "equal_endpoints", f"Unsupported temporal motion profile: {profile}")
    other_start = speeds[WORLDS[1 - WORLDS.index(label)]]
    history = HISTORY_SECONDS
    oldest_displacement = -0.5 * history * (speed_end + other_start)
    earlier = oldest_displacement + other_start * (delta + history)
    in_window = linear + 0.5 * (speed_end - other_start) / history * delta ** 2
    # Explicit branches make both endpoints bitwise equal. Future tracks retain
    # the respective focal speeds, exactly as in the constant-speed control.
    return np.where(delta <= -history, earlier, np.where(delta < 0, in_window, linear))


def normalize(template):
    catalogs, strict, baseline, _ = sources()
    pair_id = template["pair_id"]
    pair = strict[pair_id]
    clear, traffic = (catalogs[pair[key]] for key in ("control", "treatment"))
    base = baseline[template["base_case_id"]] if "base_case_id" in template else {}
    if base:
        require(pair_id == base["pair_id"], "Temporal source case and strict pair disagree")
    step = template.get("decision_step", base.get("decision_step"))
    require(isinstance(step, int) and step >= 6, "Use an archive step with a complete Qwen 1.5-second history")
    expected_exposures = [step - offset for offset in EXPOSURES]
    require(template.get("exposure_steps", expected_exposures) == expected_exposures, "Use native Qwen visual exposures")
    world_id = template["id"]
    require(world_id and world_id.replace("-", "").replace("_", "").isalnum(), "Unsafe temporal case name")

    clear_yaml, traffic_yaml = yaml_inputs(clear), yaml_inputs(traffic)
    require(not clear_yaml["plan_list"] and is_constant_traffic(traffic_yaml)
            and background_key(clear_yaml) == background_key(traffic_yaml), "Temporal asset pair is not strict")
    ego, action_seeds, source, simulator_seed = archived_ego(clear["scenario_id"])
    require(step < len(ego), "Requested pose is after the archived rollout stops")
    ego = ego[:step + 1]
    require(template.get("ego_states_prefix", ego) == ego, "Ego differs from the archived native inputs")
    actor_row, = traffic_yaml["plan_list"]
    dimensions, paths = actor_dimensions(traffic["dataset"], [actor_row])

    anchor, speeds = template["actor_anchor"], template["speed_m_s"]
    profile = template.get("history_profile", "constant")
    parent_id = template.get("parent_id")
    if parent_id is not None:
        parent = constant_cases()[parent_id]
        bound_fields = ("pair_id", "decision_step", "actor_anchor", "speed_m_s", "ego_states_prefix", "exposure_steps")
        require(profile == "equal_endpoints" and parent.get("history_profile", "constant") == "constant"
                and all(template[field] == parent[field] for field in bound_fields),
                "The equal-endpoint case changed its constant parent anchor or future")
    xy = np.asarray(anchor["xy_m"], dtype=np.float64)
    yaw = float(anchor["yaw_rad"])
    require(xy.shape == (2,) and np.isfinite(xy).all() and np.isfinite(yaw), "Invalid actor anchor")
    require(set(speeds) == set(WORLDS) and np.isfinite(list(speeds.values())).all()
            and 0 <= speeds["slow"] < speeds["fast"], "Pass two finite nonnegative speeds with slow < fast")
    times = (np.arange(step + 1) - step) * DT
    direction = np.array([np.cos(yaw), np.sin(yaw)])
    actor_prefix = {}
    full_boxes = template.get("actor_boxes_prefix")
    for label in WORLDS:
        boxes = np.empty((step + 1, 7), dtype=np.float64)
        boxes[:, :2] = xy + actor_displacement(times, speeds, label, profile)[:, None] * direction
        boxes[:, 2] = 0
        boxes[:, 3:6] = dimensions
        boxes[:, 6] = yaw
        require(not any(overlaps(np.asarray(s["ego_box"]), box) for s, box in zip(ego, boxes, strict=True)),
                f"{world_id}/{label}: historical actor intersects archived ego")
        if full_boxes is not None:
            supplied = np.asarray(full_boxes[label], dtype=np.float64).reshape(step + 1, 7)
            use = [0, 1, 3, 4, 5]
            difference = np.max(np.abs(boxes[:, use] - supplied[:, use]))
            angles = np.max(np.abs(np.angle(np.exp(1j * (boxes[:, 6] - supplied[:, 6])))))
            require(np.isfinite(supplied).all() and difference < 2e-4 and angles < 1e-6,
                    f"Supplied {label} actor boxes differ from the locked speed track")
        actor_prefix[label] = boxes.tolist()
    require(actor_prefix["slow"][-1] == actor_prefix["fast"][-1], "Focal native actor pose differs")
    slow, fast = (actor_prefix[label] for label in WORLDS)
    if profile == "equal_endpoints":
        require(slow[expected_exposures[0]] == fast[expected_exposures[0]]
                and all(slow[k] != fast[k] for k in expected_exposures[1:-1]),
                "Equal-endpoint history geometry differs from the profile")
    else:
        require(any(slow[k] != fast[k] for k in expected_exposures[:-1]), "Temporal history poses are identical")

    return {
        "id": world_id, "pair_id": pair_id, "base_case_id": template.get("base_case_id"),
        "group": clear["reconstruction"], "clear": clear, "traffic": traffic, "decision_step": step,
        "exposure_steps": expected_exposures, "ego_states_prefix": ego,
        "source": source, "simulator_seed": simulator_seed, "reference_action_seed": action_seeds[step],
        "steering": reconstituted_steering(ego, step, wheelbase()),
        "speed_m_s": speeds, "actor_anchor": anchor, "actor_boxes_prefix": actor_prefix,
        "history_profile": profile, "parent_id": parent_id,
        "actor_boxes_world_z_expected": None if full_boxes is None else {
            world: np.asarray(full_boxes[world]).reshape(step + 1, 7)[:, 2].tolist() for world in WORLDS},
        "actor_asset_mount_height": float(actor_row[2]), "actor_assets": [str(path) for path in paths],
    }


def selected_templates(manifest, requested, rank, shards):
    require(0 <= rank < shards and manifest.resolve().is_relative_to(ROOT), "Invalid temporal manifest or shard")
    roster = read(manifest)["cases"]
    names = {case["id"] for case in roster}
    require(len(names) == len(roster), "Repeated temporal case ID")
    if requested:
        require(set(requested) <= names, "Unknown temporal case ID")
        roster = [case for case in roster if case["id"] in requested]
    return roster[rank::shards]


def cases_for(manifest, requested, rank, shards):
    return [normalize(record) for record in selected_templates(manifest, requested, rank, shards)]


def cases_across_manifests(manifests, requested, rank, shards):
    require(0 <= rank < shards, "Invalid shard")
    records = [record for manifest in manifests for record in selected_templates(manifest, None, 0, 1)]
    names = {case["id"] for case in records}
    require(len(names) == len(records), "Repeated ID across temporal manifests")
    if requested:
        require(set(requested) <= names, "Unknown case across temporal manifests")
        records = [case for case in records if case["id"] in requested]
    groups = {}
    for record in records:
        groups.setdefault(record["pair_id"], []).append(record)
    return [[normalize(record) for record in group] for group in list(groups.values())[rank::shards]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    records = selected_templates(args.manifest, args.cases, args.rank, args.shards)
    roster, failures = [], []
    for record in records:
        try:
            roster.append(normalize(record))
        except (ValueError, KeyError, OSError, IndexError) as error:
            failures.append({"id": record["id"], "reason": str(error)})
    write_local(ROOT / f"cpu-preflight-{args.manifest.stem}-{args.rank:03d}.json",
                {"manifest_sha256": digest(args.manifest), "expected": len(records), "passed": len(roster),
                 "reconstructions": len({case["group"] for case in roster}),
                 "camera_exposures_per_world": sum(len(case["exposure_steps"]) for case in roster) * 3,
                 "cases": roster, "failures": failures})
    print(f"CPU temporal native-geometry check passed: {len(roster)}/{len(records)} cases", flush=True)
    require(not failures, f"Invalid temporal cases: {failures[:4]}")


if __name__ == "__main__":
    main()
