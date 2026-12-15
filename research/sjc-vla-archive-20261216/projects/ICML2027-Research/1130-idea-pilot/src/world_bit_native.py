"""Run strictly one-bit active and independent exhaustive native HUGSIM queries."""

from time import monotonic, time_ns

START = monotonic()

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from feedback_data import save_arrays
from qwen_cohort import PILOT, digest, read, write_local
from world_action_menu import longitudinal_menu
from world_bit_transport import model
from world_gap_native_env import BINDING as OLD_SAMPLE, FEATURE_PARTS, arm, recover_controls
from world_gap_shift_inputs import MANIFEST, load_cases
from world_gap_shift_scores import DENSE_NAMES, FIXED_NAMES, IL_NAMES, RL_NAMES, SPEED_FRACTIONS, decelerate, ego_state, localize
from world_motion_inputs import WORLDS
from world_native_query import paired_interval, public_route
from world_native_query_policy import get_observation
from world_pair_physics import DT, rollout_ego
from world_view_render import configure, start_environment


OUT = PILOT / "results/world-bit-transport"
LOCK = OUT / "binding.json"
PROTOCOL = OUT / "protocol.md"
SOURCE = Path(__file__).resolve().parent
QWEN = (*IL_NAMES, *RL_NAMES)
MENUS = {"qwen5": QWEN, "mixed26": (*QWEN, *DENSE_NAMES[len(FIXED_NAMES):])}
HORIZON = 16
SALT = "native-one-bit-prospective-20261201-v1"
STRATEGIES = ("exhaustive", "shared_safe_first")
ABLATION = [(shared, order) for shared in (False, True) for order in ("fixed", "safe_first")]
ROUTE_MARGIN_M = 1e-6


def keyed_hash(kind, value):
    return sha256(f"{SALT}/{kind}/{value}".encode()).hexdigest()


def sample():
    excluded = {r["group"] for r in read(OLD_SAMPLE)["samples"]}
    available = [row for row in read(MANIFEST)["cases"] if row["group"] not in excluded]
    chosen = []
    for dataset in ("kitti360", "nuscenes", "pandaset", "waymo"):
        scope = [x for x in available if x["group"].split("/", 1)[0] == dataset]
        keys = sorted(scope, key=lambda r: keyed_hash("sample", r["id"]))
        used = set()
        for row in keys:
            if row["group"] in used:
                continue
            chosen.append(row)
            used.add(row["group"])
            if len(used) == 3:
                break
        if len(used) != 3:
            raise ValueError(f"Unable to draw three new reconstruction groups for {dataset}")
    return sorted(chosen, key=lambda r: keyed_hash("order", r["id"]))


def canonical_indices(controls):
    """Deduplicate exact numerical inputs, normalizing signed zero only."""
    table = {}
    reps = []
    for u in controls:
        normalized = np.where(u == 0, 0, u).astype("<f8", copy=False)
        reps.append(table.setdefault(np.ascontiguousarray(normalized).tobytes(), len(table)))
    first = [reps.index(i) for i in range(len(table))]
    return first, reps


def numeric_inputs(case):
    case_id = case["id"]
    public_path = FEATURE_PARTS / f"{case_id}.json"
    received = read(public_path)
    paths = {p["name"]: np.asarray(p["local_xy_yaw_17"]) for p in received["candidates"]}
    ego = ego_state(case)
    dense = [*longitudinal_menu(ego, HORIZON), decelerate(ego, .75, 2), decelerate(ego, .25, 2),
             decelerate(ego, 0, 4), *(decelerate(ego, n / 100, 2) for n in SPEED_FRACTIONS)]
    actuations = dict(zip(DENSE_NAMES, dense, strict=True))
    steering_ambiguous = {}
    for name in QWEN:
        actuations[name], steering_ambiguous[name] = recover_controls(paths[name], ego)
    names = MENUS["mixed26"]
    inputs = np.asarray([actuations[name] for name in names])
    local = np.asarray([paths[name] for name in names])
    xy_world = np.asarray([rollout_ego(ego, u) for u in inputs])
    replay = np.asarray([localize(path, ego) for path in xy_world])
    error = float(np.max(np.abs(local - replay)))
    if (local.shape != (26, 17, 3) or inputs.shape != (26, 16, 2) or not np.isfinite(inputs).all() or error > 1e-8):
        raise ValueError(f"Frozen candidate cannot be physically replayed for {case_id}")
    path = OUT / "inputs" / f"{case_id}.npz"
    data = {"names": np.asarray(names), "controls": inputs, "local_xy_yaw": local,
            "ego_xy": xy_world[:, :, :2], "speed": np.array([case["speed_m_s"][w] for w in WORLDS])}
    if path.is_file():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(data) or not all(np.array_equal(old[k], v) for k, v in data.items()):
                raise ValueError("Frozen numerical controls changed")
    else:
        save_arrays(path, **data)
    mixes = {}
    for key, candidates in MENUS.items():
        first, ids = canonical_indices(inputs[:len(candidates)])
        if any(not np.array_equal(xy_world[i], xy_world[first[j]]) for i, j in enumerate(ids)):
            raise ValueError("A duplicate intervention changed the deterministic ego states")
        mixes[key] = {"canonical": first, "alias_to_canonical": ids, "unique": len(first)}
    return {"id": case_id, "group": case["group"], "data_index_sha256": digest(public_path),
            "numeric_inputs_sha256": digest(path), "input_selection_sha256": keyed_hash("sample", case_id),
            "max_frozen_pose_abs_error": error, "underdetermined_vla_steering_steps": steering_ambiguous,
            "dedup": mixes}


def route_flags(ego_xy, camera_xy):
    goal = np.arange(1, len(camera_xy) + 1) / (len(camera_xy) * .9) >= 1
    distance = np.linalg.norm(ego_xy[:, 1:, None] - camera_xy, axis=-1)
    difference = distance[:, :, goal].min(axis=2) - distance[:, :, ~goal].min(axis=2)
    min_support = difference.min(axis=1)
    return min_support > ROUTE_MARGIN_M, min_support


def lock_inputs(create=False):
    readers = tuple(SOURCE / name for name in ("world_bit_native.py", "world_bit_transport.py", "world_bit_native_verify.py",
                    "world_bit_native.sh", "world_gap_native_env.py", "world_view_render.py", "world_native_query_policy.py",
                    "motion_label_transport.py", "motion_label_transport_extended.py"))
    source = {"selection_salt": SALT, "native_manifest_sha256": digest(MANIFEST), "excluded_sample_sha256": digest(OLD_SAMPLE),
              "code_sha256": {p.name: digest(p) for p in readers}, "protocol_sha256": digest(PROTOCOL),
              "worlds": list(WORLDS), "menus": {k: list(v) for k, v in MENUS.items()}}
    if LOCK.is_file():
        locked = read(LOCK)
        if any(locked[k] != v for k, v in source.items()):
            raise ValueError("One-bit protocol or its code changed after preregistration")
        return locked
    if not create:
        raise ValueError("Preregister before querying any native outcome")
    selected = []
    for rank, scene in enumerate(sample()):
        record = numeric_inputs(scene)
        record["strategy_order"] = list(STRATEGIES if rank % 2 == 0 else STRATEGIES[::-1])
        selected.append(record)
    source["sample"] = selected
    write_local(LOCK, source)
    return source


def frozen_arrays(menu, row):
    path = OUT / "inputs" / f"{row['id']}.npz"
    if digest(path) != row["numeric_inputs_sha256"]:
        raise ValueError("One-bit target input path or control was mutated")
    ix = row["dedup"][menu]["canonical"]
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key][ix] for key in ("names", "controls", "local_xy_yaw", "ego_xy")} | {"speed": data["speed"]}


def prepare():
    from world_motion_env_run import road, static_bank

    lock = lock_inputs(create=True)
    normalized = {c["id"]: c for c in load_cases([s["id"] for s in lock["sample"]])}
    report = []
    for row in lock["sample"]:
        case = normalized[row["id"]]
        lookup = static_bank()[case["clear"]["scenario_id"]]
        poses, _ = road(lookup["ground_parameters"])
        timings = {}
        for menu in MENUS:
            arrays = frozen_arrays(menu, row)
            eligible, margins = route_flags(arrays["ego_xy"], public_route(poses))
            start = monotonic()
            permitted = model(arrays["local_xy_yaw"], arrays["speed"])
            timings[menu] = {"unique_exhaustive_targets": int(2 * len(eligible)), "routes_excluded_from_inference": int((~eligible).sum()),
                             "minimum_route_goal_margin_m": float(margins.min()), "grid_shape": list(permitted.shape),
                             "cold_model_wall_s": monotonic() - start}
        report.append({"id": row["id"], "menus": timings})
    summary = {"status": "preregistered_inputs_and_route_guard_no_native_queries", "binding_sha256": digest(LOCK), "rows": report}
    write_local(OUT / "cpu-preflight.json", summary)
    return summary


def bit_process(public, ask):
    worker = [sys.executable, "-B", str(SOURCE / "world_bit_transport.py")]
    child_env = os.environ.copy()
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    with subprocess.Popen(worker, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=child_env, cwd=SOURCE) as child:
        child.stdin.write(json.dumps(public, separators=(",", ":")) + "\n")
        child.stdin.flush()
        result, sent = None, set()
        for line in child.stdout:
            message = json.loads(line)
            if set(message) == {"result"}:
                result = message["result"]
                break
            if set(message) != {"ask"} or len(message["ask"]) != 2:
                raise ValueError("Teacher sent an out-of-contract request")
            w, a = message["ask"]
            if (type(w) is not int or type(a) is not int or not 0 <= w < 2
                    or not 0 <= a < len(public["local_xy_yaw"]) or (w, a) in sent):
                raise ValueError("Teacher requested an invalid or repeated native query")
            sent.add((w, a))
            child.stdin.write(json.dumps(ask(w, a)) + "\n")
            child.stdin.flush()
        child.stdin.close()
        if child.wait(timeout=15) or result is None:
            raise RuntimeError("One-bit teacher process failed")
        if {(x["world"], x["action"]) for x in result["events"]} != sent:
            raise ValueError("Native query transcript did not match teacher requests")
        return result


def exhaustive(query, n):
    events = [{"world": w, "action": a, "failed": query(w, a)} for a in range(n) for w in range(2)]
    return {"labels": [{**e, "source": "native_query" if e["failed"] is not None else "oracle_refused"} for e in events],
            "events": events, "anomalies": []}


def run_case(core, menu, row, case, arrays):
    scratch = OUT / "native-scenes" / menu / row["id"]
    wrapper, scene_setup, _ = start_environment(core, case, scratch)
    env = wrapper.unwrapped
    try:
        eligible, margin = route_flags(arrays["ego_xy"], public_route(env.ground_model[0]))
        public = {"local_xy_yaw": arrays["local_xy_yaw"].tolist(), "route_success_excluded": eligible.tolist(),
                  "intervention_speeds_m_s": arrays["speed"].tolist()}
        native = env.planner
        strategies = {}
        for strategy in row["strategy_order"]:
            raw_calls = []

            def query(w, a):
                started = monotonic()
                item = {"world": int(w), "action": int(a)}
                try:
                    trace = arm(env, case, WORLDS[w], str(arrays["names"][a]), arrays["controls"][a], native, None)
                    item["trace"] = trace
                    outcome = get_observation(trace)["failed"]
                except (RuntimeError, ValueError) as exc:
                    outcome = None
                    item["oracle_error"] = f"{type(exc).__name__}: {exc}"
                raw_calls.append({**item, "failed": outcome, "wall_s": monotonic() - started})
                return outcome

            start = monotonic()
            result = exhaustive(query, len(eligible)) if strategy == "exhaustive" else bit_process(public, query)
            wall = monotonic() - start
            oracle = sum(x["wall_s"] for x in raw_calls)
            private = OUT / "private-oracle" / menu / row["id"] / f"{strategy}.json"
            write_local(private, raw_calls)
            strategies[strategy] = {**result, "total_calls": len(raw_calls), "oracle_wall_s": oracle,
                                    "teacher_wall_s": wall - oracle, "strategy_wall_s": wall,
                                    "native_steps": sum(len(x["trace"]["steps"]) for x in raw_calls if "trace" in x),
                                    "private_oracle_sha256": digest(private)}
            print(menu, row["id"], strategy, "calls", len(raw_calls), "wall_s", round(wall, 3), flush=True)
        return {"id": row["id"], "group": row["group"], "binding_sha256": digest(LOCK), "menu": menu,
                "strategy_order": row["strategy_order"], "scene_setup_s": scene_setup,
                "route_success_excluded": eligible.tolist(), "route_proof_margin_m": margin.tolist(),
                "actions": arrays["names"].tolist(), "strategies": strategies}
    finally:
        wrapper.close()


def run(menu, max_cases):
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Wait for a designated native accelerator window")
    lock = lock_inputs()
    todo = [row for row in lock["sample"] if not (OUT / "cases" / menu / f"{row['id']}.json").is_file()]
    if max_cases is not None:
        todo = todo[:max_cases]
    if not todo:
        return
    import qwen_hugsim as core
    import torch

    start = monotonic()
    configure(core, 0, "world-bit-transport")
    ready = monotonic()
    selected = {case["id"]: case for case in load_cases([r["id"] for r in todo])}
    for scene in todo:
        path = OUT / "cases" / menu / f"{scene['id']}.json"
        write_local(path, run_case(core, menu, scene, selected[scene["id"]], frozen_arrays(menu, scene)))
        torch.cuda.empty_cache()
    write_local(OUT / "run-parts" / f"{menu}-{time_ns()}.json",
                {"binding_sha256": digest(LOCK), "menu": menu, "completed_ids": [r["id"] for r in todo],
                 "runtime_import_s": start - START, "configure_s": ready - start, "python_wall_s": monotonic() - START})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run", "verify"))
    parser.add_argument("--menu", choices=MENUS)
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    if args.stage == "preflight":
        print(prepare())
    elif args.stage == "run":
        if not args.menu or args.max_cases is not None and args.max_cases <= 0:
            parser.error("Pick one locked menu and an optional positive number of next cases")
        run(args.menu, args.max_cases)
    else:
        from world_bit_native_verify import verify

        if not args.menu:
            parser.error("Pick one locked menu")
        print(verify(args.menu)["status"])


if __name__ == "__main__":
    main()
