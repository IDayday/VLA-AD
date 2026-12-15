"""Freeze and compute three original/retimed trajectories from one archived IL candidate."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from feedback_data import TASK, save_arrays, save_json
import motion_native
from world_action_menu import ego_at, longitudinal_menu
from world_motion_design import moving_boxes
from world_pair_physics import DT, library, rollout_ego, signed_margin

INPUT = TASK / "inputs/world-motion"
MANIFEST = INPUT / "manifest.json"
OUT = TASK / "results/world-motion/native-il-menu"
REGISTRATION = TASK / "notes/native-il-action-menu.md"
REFERENCE = TASK / "results/motion-native"
ACTIONS = ("native_il", "retimed_alpha_065", "retimed_alpha_025")
SLOPES = (1.0, .65, .25)
WORLDS = ("slow", "fast")
SOURCE_TIME = np.arange(1, 51) / 10
EXECUTION_TIME = np.arange(17) * DT


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def array_sha(values):
    return sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def cohort():
    cases = read(MANIFEST)["cases"]
    ids = [r["id"] for r in cases]
    if len(set(ids)) != len(ids) or len(ids) != 195:
        raise ValueError("Expected the frozen 195 main motion cases")
    return cases


def freeze(cases):
    binding = {
        "schema": 1, "frozen_case_count": len(cases), "case_ids": [c["id"] for c in cases],
        "manifest_path": str(MANIFEST), "manifest_sha256": sha(MANIFEST),
        "registration_path": str(REGISTRATION), "registration_sha256": sha(REGISTRATION),
        "candidate_order": list(ACTIONS), "alpha": list(SLOPES), "world_order": list(WORLDS),
        "archived_seed": "20261121 + decision_step, one source seed per case shared by all candidates",
        "retiming": "s(t)=alpha*t+(1-alpha)*(1-exp(-t)), linear xy and unwrapped heading from [0..5]s",
        "score": "Original motion_native score with the fixed nominal proceed denominator, zero on specified foreground contact",
        "actual_times_s": EXECUTION_TIME.tolist(),
        "source_code": {file.name: sha(file) for file in (
            Path(__file__), Path(motion_native.__file__), TASK / "src/world_motion_design.py",
            TASK / "src/world_action_menu.py", TASK / "src/world_pair_physics.py")},
    }
    path = OUT / "binding.json"
    if path.is_file():
        if read(path) != binding:
            raise ValueError("The preregistered action menu binding changed")
    else:
        save_json(path, binding)
    return path


def retime(plan, alpha):
    if alpha == 1:
        return plan.copy()
    anchors = np.r_[0., SOURCE_TIME]
    lookup_t = alpha * SOURCE_TIME - (1 - alpha) * np.expm1(-SOURCE_TIME)
    pose = np.vstack((np.zeros((1, 3), dtype=np.float64), plan))
    pose[:, 2] = np.unwrap(pose[:, 2])
    result = np.column_stack([np.interp(lookup_t, anchors, pose[:, i]) for i in range(3)])
    result[:, 2] = np.arctan2(np.sin(result[:, 2]), np.cos(result[:, 2]))
    return result.astype(np.float32)


def localize(track, ego):
    angle = ego[2]
    c, s = np.cos(angle), np.sin(angle)
    xy = (track[:, :2] - ego[:2]) @ np.array([[c, -s], [s, c]])
    yaw = np.arctan2(np.sin(track[:, 2] - angle), np.cos(track[:, 2] - angle))
    return np.column_stack((xy, yaw))


def three_action_outcomes(tracks, actor_boxes, reference):
    distance = np.asarray([np.linalg.norm(np.diff(t[:, :2], axis=0), axis=1).sum() for t in tracks])
    contacts = np.zeros((len(actor_boxes), len(tracks)), dtype=bool)
    first_step = np.full(contacts.shape, -1, dtype=np.int8)
    clearance = np.empty(contacts.shape)
    for w, series in enumerate(actor_boxes):
        for a, path in enumerate(tracks):
            gaps = np.asarray([signed_margin(p, box) for p, box in zip(path, series, strict=True)])
            clearance[w, a] = gaps.min()
            hits = np.flatnonzero(gaps <= 0)
            if len(hits):
                contacts[w, a] = True
                first_step[w, a] = hits[0]
    score = np.where(contacts, 0., 100 * distance[None, :] / reference)
    return distance, contacts, first_step, clearance, score


@contextmanager
def scoped_solver():
    with patch.object(motion_native, "OUT", OUT):
        yield motion_native.solve


def source_action(case):
    path = INPUT / "rendered" / case["id"] / "REPEATED_CURRENT.json"
    receipt = read(path)
    query, = [row for row in receipt["actions"] if row["head"] == "il"]
    expected = 20261121 + case["decision_step"]
    plan = np.asarray(query["native_trajectory"], dtype=np.float32)
    if (receipt["case_id"] != case["id"] or receipt["pair_id"] != case["pair_id"]
            or query["world"] != "repeated-current" or query["seed"] != expected
            or plan.shape != (50, 3) or not np.isfinite(plan).all()):
        raise ValueError(f"Repeated-current IL candidate changed at {case['id']}")
    return path, receipt, query, plan


def case_run(case, worlds, pairs, binding):
    raw_path, raw, old_action, original = source_action(case)
    old_path = REFERENCE / "il" / f"{case['id']}.json"
    past = read(old_path)
    old = past["seeds"][str(old_action["seed"])]
    prior_column = old["plans"].index("repeated-current")
    if old["worlds"] != list(WORLDS) or past["horizon_s"] != 4:
        raise ValueError(f"Old repeated-current column had a different protocol for {case['id']}")
    control_ref = REFERENCE / "controls" / f"{old['control_ids'][prior_column]}.npz"
    if not control_ref.is_file():
        raise ValueError(f"Existing source control is missing at {case['id']}")
    pair = pairs[case["pair_id"]]
    ego = ego_at(worlds[pair["world_indices"][0]], case["ego_states_prefix"], case["decision_step"])
    with np.load(control_ref, allow_pickle=False) as control:
        if not np.array_equal(original, control["native"]) or not np.array_equal(ego, control["ego"]):
            raise ValueError(f"Original cached trajectory is misaligned for {case['id']}")
    baseline_id, baseline_u, baseline_path = motion_native.solve(original, ego)
    plans = np.stack([retime(original, k) for k in SLOPES])
    ids, controls, paths = [baseline_id], [baseline_u], [baseline_path]
    with scoped_solver() as solve:
        for plan in plans[1:]:
            tag, u, poses = solve(plan, ego)
            ids.append(tag)
            controls.append(u)
            paths.append(poses)
    normalized = rollout_ego(ego, longitudinal_menu(ego, 16)[0])
    reference = float(np.linalg.norm(np.diff(normalized[:, :2], axis=0), axis=1).sum())
    anchor = case["actor_anchor"]
    boxes = [
        moving_boxes(np.asarray(anchor["xy_m"]), anchor["yaw_rad"], pair["added_actor"]["wlh_m"],
                     case["speed_m_s"][w], EXECUTION_TIME)
        for w in WORLDS
    ]
    paths, controls = np.stack(paths), np.stack(controls)
    distance, contact, first, clearance, score = three_action_outcomes(paths, boxes, reference)
    if (baseline_id != old["control_ids"][prior_column]
            or reference != old["reference_metres"]
            or not np.array_equal(baseline_u[0], old["actual_first_controls"][prior_column])
            or distance[0] != old["untruncated_metres"][prior_column]
            or not np.array_equal(contact[:, 0], np.asarray(old["foreground_contact"])[:, prior_column])
            or not np.array_equal(score[:, 0], np.asarray(old["scores_pp_of_nominal_proceed"])[:, prior_column])):
        raise ValueError(f"Original repeated-current score or trajectory differs for {case['id']}")
    local = np.stack([localize(track, ego) for track in paths])
    if not np.array_equal(local[:, 0], np.zeros((3, 3))) or not np.isfinite(local).all():
        raise ValueError("Unexpected decision origin or nonfinite trajectory")
    folder = OUT / "cases"
    file = folder / f"{case['id']}.npz"
    save_arrays(file, ego=ego, native=plans, control=controls, local_xy_yaw=local,
                metres=distance, contact=contact, first_contact_step=first,
                clearance_m=clearance, score=score, time_s=EXECUTION_TIME)
    report = {
        "case_id": case["id"], "pair_id": case["pair_id"], "fold": case["fold"],
        "seed": old_action["seed"], "binding_sha256": sha(binding),
        "source": {"repeated_current_receipt": str(raw_path), "repeated_current_sha256": sha(raw_path),
                   "frames_sha256": raw["frames_sha256"], "processed_input_sha256": old_action["processed_input_sha256"],
                   "expert_noise_sha256": old_action["expert_noise_sha256"],
                   "old_score_receipt": str(old_path), "old_score_sha256": sha(old_path),
                   "old_native_control_sha256": sha(control_ref)},
        "native_sha256": [array_sha(p) for p in plans],
        "control_sha256": [array_sha(c) for c in controls],
        "local_xy_yaw_sha256": [array_sha(p) for p in local],
        "control_ids": ids, "reference_metres": reference,
        "first_candidate_native_parity": True, "case_data_sha256": sha(file),
    }
    save_json(file.with_suffix(".json"), report)


def assemble(cases, binding):
    reports, stack = [], {}
    path = OUT / "native-il-menu.npz"
    for case in cases:
        file = OUT / "cases" / f"{case['id']}.npz"
        report = read(file.with_suffix(".json"))
        if report["case_id"] != case["id"] or report["binding_sha256"] != sha(binding) or (
            not report["first_candidate_native_parity"] or report["case_data_sha256"] != sha(file)
        ):
            raise ValueError(f"Invalid preregistered native action row at {case['id']}")
        with np.load(file, allow_pickle=False) as arrays:
            for name in arrays.files:
                if name != "time_s":
                    stack.setdefault(name, []).append(arrays[name])
        reports.append(report)
    save_arrays(path, token=np.asarray([case["id"] for case in cases]), action=np.asarray(ACTIONS),
                world=np.asarray(WORLDS), time_s=EXECUTION_TIME,
                alpha=np.asarray(SLOPES), seed=np.asarray([row["seed"] for row in reports]),
                group=np.asarray([case["group"] for case in cases]), fold=np.asarray([c["fold"] for c in cases]),
                reference_metres=np.asarray([row["reference_metres"] for row in reports]),
                **{name: np.stack(rows) for name, rows in stack.items()})
    result = {"status": "accepted", "cases": len(reports), "original_il_parity_cases": len(reports),
              "candidate_order": list(ACTIONS), "world_order": list(WORLDS),
              "shape_local_xy_yaw": [len(cases), 3, 17, 3], "shape_contact_and_score": [len(cases), 2, 3],
              "binding_sha256": sha(binding), "data_sha256": sha(path), "rows": reports}
    save_json(OUT / "acceptance.json", result)


def run():
    cases = cohort()
    binding = freeze(cases)
    worlds, pairs = library()
    with (OUT / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for idx, case in enumerate(cases, 1):
            file = OUT / "cases" / f"{case['id']}.npz"
            if not file.with_suffix(".json").is_file():
                case_run(case, worlds, pairs, binding)
            if idx % 25 == 0 or idx == len(cases):
                print(f"Three-action CPU coverage {idx}/{len(cases)}", flush=True)
        assemble(cases, binding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    if args.stage == "freeze":
        print(freeze(cohort()))
    else:
        run()
