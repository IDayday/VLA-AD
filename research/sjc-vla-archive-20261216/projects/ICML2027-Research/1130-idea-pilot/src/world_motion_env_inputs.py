"""Freeze a score-blind temporal HUGSIM sample and validate native environment inputs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from qwen_cohort import PILOT, digest, read, write_local
from world_motion_inputs import MANIFEST, WORLDS, normalize
from world_motion_physics_check import KINEMATIC, DT, initial_ego, source_controls

OUTPUT = PILOT / "results/world-motion-env"
BINDING = OUTPUT / "sample.json"
SALT = "world-motion-native-first4s-v1"
SLOTS = (
    ("kitti360", "near"), ("kitti360", "middle"),
    ("nuscenes", "middle"), ("nuscenes", "far"),
    ("pandaset", "far"), ("pandaset", "near"),
    ("waymo", "near"), ("waymo", "far"),
)
ACTIONS = ("proceed", "yield")


def input_hash(case):
    raw = json.dumps(case, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(f"{SALT}|{raw}".encode()).hexdigest()


def actor_stats(case, world):
    box = case["actor_boxes_prefix"][world][-1]
    x, y, _, _, _, _, yaw = box
    return np.asarray([-y, x, case["actor_asset_mount_height"], yaw, case["speed_m_s"][world]],
                      dtype=np.float32)


def freeze():
    manifest = read(MANIFEST)
    chosen = []
    seen = set()
    for dataset, gap in SLOTS:
        legal = [row for row in manifest["cases"] if row["group"].startswith(dataset + "/")
                 and row["gap_kind"] == gap and row["group"] not in seen]
        if not legal:
            raise ValueError(f"No input candidate for {dataset}/{gap}")
        row = min(legal, key=input_hash)
        chosen.append({"id": row["id"], "group": row["group"], "pair_id": row["pair_id"],
                       "dataset": dataset, "gap_kind": gap, "selection_input_sha256": input_hash(row)})
        seen.add(row["group"])
    payload = {"schema": 1, "selection_salt": SALT, "input": str(MANIFEST),
               "input_sha256": digest(MANIFEST), "samples": chosen,
               "selection": "Minimum canonical input SHA-256 in each predeclared dataset/gap slot, "
                            "excluding previously selected reconstruction IDs",
               "worlds": list(WORLDS), "actions": list(ACTIONS), "seconds": 4,
               "foreground_window_secondary_seconds": 6, "clock_s": DT}
    if BINDING.is_file():
        if read(BINDING) != payload:
            raise ValueError("Frozen native HUGSIM sample changed")
    else:
        write_local(BINDING, payload)
    return payload


def selected_cases(binding=BINDING, request=None):
    specification = read(binding)
    if specification["input_sha256"] != digest(MANIFEST) or specification["input"] != str(MANIFEST):
        raise ValueError("Native HUGSIM sample no longer matches main manifest")
    authored = {row["id"]: row for row in read(MANIFEST)["cases"]}
    ids = [x["id"] for x in specification["samples"]]
    if len(ids) != 8 or len(set(ids)) != 8 or request and not set(request) <= set(ids):
        raise ValueError("Expected eight frozen cases or an explicit subset")
    output = []
    for sample in specification["samples"]:
        case = authored[sample["id"]]
        if sample["selection_input_sha256"] != input_hash(case):
            raise ValueError("Sample changed after freezing")
        if request is None or case["id"] in request:
            output.append((case, normalize(case)))
    return output


def preflight():
    specification = freeze()
    cases = selected_cases()
    cfg = yaml.safe_load(KINEMATIC.read_text())
    checked = []
    for template, case in cases:
        reference = initial_ego(template)
        if not np.isclose(reference[4], case["steering"], atol=1e-10, rtol=0):
            raise ValueError("Focal steering differs from the archived HUGSIM reconstruction")
        observed = case["ego_states_prefix"][-1]
        if observed["timestamp"] != case["decision_step"] * DT:
            raise ValueError("Focal clock differs from the archived native state")
        slow, fast = [actor_stats(case, label) for label in WORLDS]
        if not np.array_equal(slow[:4], fast[:4]) or not 0 <= slow[4] < fast[4]:
            raise ValueError("Traffic worlds differ in more than focal velocity")
        source = (Path(case["traffic"]["source"]["path"]), Path(case["actor_assets"][0]) / "gs.pth")
        if not all(path.is_file() for path in source):
            raise FileNotFoundError(source)
        commands = np.asarray(source_controls(reference[3], 24))
        if (commands.shape != (2, 24, 2) or not np.isfinite(commands).all()
                or commands[..., 0].min() < cfg["min_acc"] - 1e-10
                or commands[..., 0].max() > cfg["max_acc"] + 1e-10
                or np.any(commands[..., 1])):
            raise ValueError("Fixed menu commands are outside original HUGSIM action limits")
        checked.append({"id": case["id"], "focal_time_s": observed["timestamp"],
                        "ego_world_x_y_yaw_speed_steer": reference.tolist(),
                        "native_actor_initial_state_ab_height_yaw_speed": {
                            "slow": slow.tolist(), "fast": fast.tolist()},
                        "control_action_step_feature": commands.tolist(),
                        "actor_asset": str(source[1]), "traffic_yaml_sha256": digest(source[0])})
    payload = {"status": "cpu_preflight_passed", "native_env_step_executed": False,
               "binding_sha256": digest(BINDING), "cases": checked,
               "groups": len({x["group"] for x in specification["samples"]}),
               "datasets": dict(Counter(x["dataset"] for x in specification["samples"])),
               "gaps": dict(Counter(x["gap_kind"] for x in specification["samples"]))}
    write_local(OUTPUT / "cpu-preflight.json", payload)
    print(json.dumps({k: payload[k] for k in ("status", "groups", "datasets", "gaps")}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "preflight"))
    args = parser.parse_args()
    if args.stage == "freeze":
        print(json.dumps(freeze(), ensure_ascii=False))
    else:
        preflight()
