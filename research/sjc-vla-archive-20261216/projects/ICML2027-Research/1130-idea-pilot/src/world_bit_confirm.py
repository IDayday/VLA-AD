"""Measure shared and per-action fixed-order one-bit policies on eight fresh scene groups."""

from time import monotonic, time_ns

START = monotonic()

import argparse
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from feedback_data import save_arrays
from qwen_cohort import PILOT, digest, read, write_local
from world_bit_native import LOCK as PREVIOUS_EXP, QWEN, canonical_indices, exhaustive, route_flags
from world_bit_native_verify import label_set, native_checks
from world_bit_transport import model, policy
from world_gap_native_env import BINDING as EARLY_EXP, FEATURE_PARTS, arm, recover_controls
from world_gap_shift_inputs import MANIFEST, load_cases
from world_gap_shift_scores import ego_state, localize
from world_motion_inputs import WORLDS
from world_native_query import paired_interval, public_route
from world_native_query_policy import get_observation
from world_pair_physics import rollout_ego
from world_view_render import configure, start_environment


OUT = PILOT / "results/world-bit-confirm"
LOCK = OUT / "binding.json"
SOURCE = Path(__file__).resolve().parent
WORKER = SOURCE / "world_bit_confirm_worker.py"
MODES = ("exhaustive", "independent_fixed", "shared_fixed")
SALT = "native-one-bit-fixed-order-independent-confirm-v1"


def hash_input(lane, value):
    return sha256(f"{SALT}/{lane}/{value}".encode()).hexdigest()


def select():
    groups = {r["group"] for r in read(EARLY_EXP)["samples"]} | {r["group"] for r in read(PREVIOUS_EXP)["sample"]}
    remaining = [r for r in read(MANIFEST)["cases"] if r["group"] not in groups]
    by_group = {}
    for case in sorted(remaining, key=lambda r: hash_input("sample", r["id"])):
        by_group.setdefault(case["group"], case)
    ordered = sorted(by_group.values(), key=lambda r: hash_input("order", r["id"]))
    first = sorted(permutations(MODES), key=lambda order: hash_input("permutation", "/".join(order)))
    arrangements = first + [(MODES[0], MODES[1], MODES[2]), (MODES[2], MODES[0], MODES[1])]
    if not 0 < len(ordered) <= len(arrangements):
        raise ValueError("Unexpected remaining blind54 scene group count")
    return list(zip(ordered, arrangements[:len(ordered)], strict=True))


def commands(case):
    frozen = FEATURE_PARTS / f"{case['id']}.json"
    bank = {row["name"]: np.asarray(row["local_xy_yaw_17"]) for row in read(frozen)["candidates"]}
    origin = ego_state(case)
    local = np.asarray([bank[n] for n in QWEN])
    u, unresolved = zip(*(recover_controls(x, origin) for x in local), strict=True)
    controls = np.asarray(u)
    state = np.asarray([rollout_ego(origin, c) for c in controls])
    error = float(np.max(np.abs(local - np.asarray([localize(x, origin) for x in state]))))
    if controls.shape != (5, 16, 2) or not np.isfinite(controls).all() or error > 1e-8:
        raise ValueError("The fresh confirmation does not replay the archived Qwen five actions")
    canonical, alias = canonical_indices(controls)
    if any(not np.array_equal(state[i], state[canonical[j]]) for i, j in enumerate(alias)):
        raise ValueError("Duplicate actuator sequence led to unequal states")
    path = OUT / "inputs" / f"{case['id']}.npz"
    data = {"controls": controls[canonical], "local_xy_yaw": local[canonical], "ego_xy": state[canonical, :, :2],
            "names": np.asarray(QWEN)[canonical], "speed": np.array([case["speed_m_s"][w] for w in WORLDS])}
    if path.is_file():
        with np.load(path, allow_pickle=False) as old:
            if not all(np.array_equal(old[k], v) for k, v in data.items()):
                raise ValueError("Unchanged public inputs are required for the prospective confirmation")
    else:
        save_arrays(path, **data)
    return {"id": case["id"], "group": case["group"], "input_sha256": digest(path), "frozen_features_sha256": digest(frozen),
            "alias_to_canonical": alias, "unique_controls": len(canonical), "replay_abs_error": error,
            "ambiguous_steer_steps": sum(unresolved)}


def lock_design(create=False):
    modules = [SOURCE / n for n in ("world_bit_confirm.py", "world_bit_confirm.sh", "world_bit_confirm_worker.py", "world_bit_native.py",
                                    "world_bit_native_verify.py", "world_bit_transport.py", "world_gap_native_env.py",
                                    "world_view_render.py", "motion_label_transport.py", "motion_label_transport_extended.py")]
    sources = {"salt": SALT, "manifest_sha256": digest(MANIFEST), "previous_panel_sha256": [digest(p) for p in (EARLY_EXP, PREVIOUS_EXP)],
               "protocol_sha256": digest(OUT / "protocol.md"), "code_sha256": {m.name: digest(m) for m in modules}, "menu": list(QWEN),
               "worlds": list(WORLDS), "primary_contrasts": [[MODES[0], MODES[1]], [MODES[1], MODES[2]], [MODES[0], MODES[2]]]}
    if LOCK.is_file():
        old = read(LOCK)
        if any(old[k] != v for k, v in sources.items()):
            raise ValueError("The confirmation code or predeclared design has changed")
        return old
    if not create:
        raise ValueError("Preflight and register before running the fresh board")
    sources["sample"] = [{**commands(case), "strategy_order": list(order), "case_selection_sha256": hash_input("sample", case["id"])}
                         for case, order in select()]
    write_local(LOCK, sources)
    return sources


def load_input(row):
    p = OUT / "inputs" / f"{row['id']}.npz"
    if digest(p) != row["input_sha256"]:
        raise ValueError("Altered confirmation control packet")
    with np.load(p, allow_pickle=False) as packed:
        return {k: packed[k] for k in packed.files}


def prepare():
    from world_motion_env_run import road, static_bank

    design = lock_design(create=True)
    normalized = {c["id"]: c for c in load_cases([r["id"] for r in design["sample"]])}
    checks = []
    for row in design["sample"]:
        case = normalized[row["id"]]
        array = load_input(row)
        world = static_bank()[case["clear"]["scenario_id"]]
        poses, _ = road(world["ground_parameters"])
        eligible, margin = route_flags(array["ego_xy"], public_route(poses))
        geometry = model(array["local_xy_yaw"], array["speed"])
        checks.append({"id": row["id"], "eligible_count": int(eligible.sum()), "min_goal_margin_m": float(margin.min()),
                       "grid_shape": list(geometry.shape), "normalized_context_ready": True})
    order_balance = {mode: [sum(r["strategy_order"][i] == mode for r in design["sample"]) for i in range(3)] for mode in MODES}
    receipt = {"status": "frozen_no_native_outcomes", "binding_sha256": digest(LOCK), "case_count": len(checks),
               "order_balance_first_middle_last": order_balance, "inputs": checks}
    write_local(OUT / "cpu-preflight.json", receipt)
    return receipt


def worker_query(public, callback, mode):
    child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    child = [sys.executable, "-B", str(WORKER), mode]
    with subprocess.Popen(child, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=SOURCE, env=child_env, text=True) as io:
        io.stdin.write(json.dumps(public) + "\n")
        io.stdin.flush()
        keys, complete = set(), None
        for line in io.stdout:
            data = json.loads(line)
            if set(data) == {"result"}:
                complete = data["result"]
                break
            if set(data) != {"ask"} or len(data["ask"]) != 2:
                raise ValueError("Unexpected worker I/O")
            w, a = data["ask"]
            if type(w) is not int or type(a) is not int or not 0 <= w < 2 or not 0 <= a < len(public["local_xy_yaw"]) or (w, a) in keys:
                raise ValueError("The worker asked an out-of-protocol query")
            keys.add((w, a))
            io.stdin.write(json.dumps(callback(w, a)) + "\n")
            io.stdin.flush()
        io.stdin.close()
        if io.wait(timeout=15) or complete is None:
            raise RuntimeError("The confirmation worker did not complete")
        if keys != {(q["world"], q["action"]) for q in complete["events"]}:
            raise ValueError("The confirmation worker left an inconsistent query transcript")
        return complete


def run_case(core, case, row, array):
    folder = OUT / "native-scenes" / row["id"]
    wrapped, setup, _ = start_environment(core, case, folder)
    env = wrapped.unwrapped
    try:
        native = env.planner
        eligible, margin = route_flags(array["ego_xy"], public_route(env.ground_model[0]))
        public = {"local_xy_yaw": array["local_xy_yaw"].tolist(), "route_success_excluded": eligible.tolist(),
                  "intervention_speeds_m_s": array["speed"].tolist()}
        results = {}
        for mode in row["strategy_order"]:
            raw = []

            def callback(w, a):
                start = monotonic()
                q = {"world": w, "action": a}
                try:
                    trace = arm(env, case, WORLDS[w], str(array["names"][a]), array["controls"][a], native, None)
                    q["trace"] = trace
                    outcome = get_observation(trace)["failed"]
                except (RuntimeError, ValueError) as exc:
                    outcome = None
                    q["oracle_error"] = f"{type(exc).__name__}: {exc}"
                raw.append({**q, "failed": outcome, "wall_s": monotonic() - start})
                return outcome

            clock = monotonic()
            output = exhaustive(callback, len(eligible)) if mode == "exhaustive" else worker_query(public, callback, mode)
            total = monotonic() - clock
            oracle = sum(q["wall_s"] for q in raw)
            private = OUT / "private-oracle" / row["id"] / f"{mode}.json"
            write_local(private, raw)
            results[mode] = {**output, "strategy_wall_s": total, "oracle_wall_s": oracle, "teacher_wall_s": total - oracle,
                             "original_steps": sum(len(q["trace"]["steps"]) for q in raw if "trace" in q),
                             "actual_calls": len(raw), "private_sha256": digest(private)}
            print(row["id"], mode, "actual_calls", len(raw), "end_to_end_s", round(total, 3), flush=True)
        return {"id": row["id"], "group": row["group"], "strategy_order": row["strategy_order"], "binding_sha256": digest(LOCK),
                "scene_setup_s": setup, "route_success_excluded": eligible.tolist(), "route_min_margin_m": margin.tolist(),
                "actions": array["names"].tolist(), "strategies": results}
    finally:
        wrapped.close()


def run(max_cases):
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Wait for the designated accelerator window")
    design = lock_design()
    pending = [r for r in design["sample"] if not (OUT / "cases" / f"{r['id']}.json").is_file()][:max_cases]
    if not pending:
        return
    import qwen_hugsim as core
    import torch

    start = monotonic()
    configure(core, 0, "world-bit-confirm")
    ready = monotonic()
    cases = {c["id"]: c for c in load_cases([x["id"] for x in pending])}
    for row in pending:
        write_local(OUT / "cases" / f"{row['id']}.json", run_case(core, cases[row["id"]], row, load_input(row)))
        torch.cuda.empty_cache()
    write_local(OUT / "run-parts" / f"native-{time_ns()}.json", {"binding_sha256": digest(LOCK),
                "cycles": [r["id"] for r in pending], "runtime_import_s": start - START, "configure_s": ready - start,
                "driver_wall_s": monotonic() - START})


def verify():
    design = lock_design()
    missing = [r["id"] for r in design["sample"] if not (OUT / "cases" / f"{r['id']}.json").is_file()]
    if missing:
        return {"status": "pending_native", "missing": missing}
    labels, details = [], []
    for row in design["sample"]:
        case_file = OUT / "cases" / f"{row['id']}.json"
        receipt = read(case_file)
        array = load_input(row)
        if (receipt["binding_sha256"] != digest(LOCK) or receipt["strategy_order"] != row["strategy_order"]
                or receipt["actions"] != array["names"].tolist()):
            raise ValueError("Confirmation native record is not bound to the prospective inputs")
        count = len(array["names"])
        expected = {(w, a) for a in range(count) for w in range(2)}
        truth = label_set(receipt["strategies"]["exhaustive"]["labels"])
        rng_states = model(array["local_xy_yaw"], array["speed"])
        report = {"id": row["id"], "group": row["group"], "method_order": row["strategy_order"], "case_sha256": digest(case_file),
                  "scene_setup_s": receipt["scene_setup_s"], "canonical_targets": len(expected), "methods": {}}
        observed = {}
        for mode in MODES:
            result = receipt["strategies"][mode]
            private = OUT / "private-oracle" / row["id"] / f"{mode}.json"
            events = read(private)
            delivered = [(r["world"], r["action"], r["failed"]) for r in result["events"]]
            y = label_set(result["labels"])
            if (set(y) != expected or len(events) > len(expected) or mode == "exhaustive" and len(events) != len(expected)
                    or result["private_sha256"] != digest(private)
                    or [(r["world"], r["action"], r["failed"]) for r in events] != delivered):
                raise ValueError("A strategy diverged from measured one-bit native I/O")
            observed[mode], audit = native_checks(events, array, receipt)
            if mode != "exhaustive":
                smoke = policy(rng_states, receipt["route_success_excluded"], lambda w, a: truth[w, a],
                               shared=mode == "shared_fixed", ordering="fixed")
                audit["transcript_replay_violation"] += int(smoke["events"] != result["events"])
            report["methods"][mode] = {**{p: result[p] for p in ("actual_calls", "original_steps", "teacher_wall_s", "oracle_wall_s", "strategy_wall_s")},
                                       "with_scene_setup_s": result["strategy_wall_s"] + receipt["scene_setup_s"],
                                       "mismatches": sum(y[k] is not None and truth[k] is not None and y[k] != truth[k] for k in expected),
                                       "unanswered": sum(y[k] is None or truth[k] is None for k in expected),
                                       "audit_violations": {k: v for k, v in audit.items() if v}, "anomalies": result["anomalies"]}
            labels.extend({"id": row["id"], "strategy": mode, "world": WORLDS[w], "action": name, "failed": y[w, j],
                           "independent_native_bit": truth[w, j], "canonical_action": receipt["actions"][j]}
                          for name, j in zip(QWEN, row["alias_to_canonical"], strict=True) for w in range(2))
        checked = 0
        for a in range(count):
            slow, fast = (observed["exhaustive"][w, a] for w in range(2))
            if slow is None or fast is None:
                continue
            keys = ("world_ego_state", "background", "offroute", "route_completion", "route_offset_m")
            checked += int(all(all(s[k] == f[k] for k in keys) for s, f in zip(slow["steps"], fast["steps"])))
        report["common_background_pair_violations"] = count - checked
        originals = observed["exhaustive"]
        report["native_cross_strategy_event_mismatches"] = sum(get_observation(t) != get_observation(originals[k])
            for name in MODES[1:] for k, t in observed[name].items() if t is not None and originals[k] is not None)
        details.append(report)
    metrics = ("actual_calls", "original_steps", "strategy_wall_s", "oracle_wall_s", "teacher_wall_s", "with_scene_setup_s")
    aggregates = {mode: {m: sum(row["methods"][mode][m] for row in details) for m in metrics} for mode in MODES}
    contrasts = {f"{r}_vs_{l}": {m: paired_interval([c["methods"][l][m] for c in details], [c["methods"][r][m] for c in details])
                 for m in ("actual_calls", "strategy_wall_s", "with_scene_setup_s")} for l, r in design["primary_contrasts"]}
    bad = any(c["common_background_pair_violations"] or c["native_cross_strategy_event_mismatches"] or any(
        v["mismatches"] or v["unanswered"] or v["audit_violations"] for v in c["methods"].values()) for c in details)
    starts = [read(path) for path in sorted((OUT / "run-parts").glob("native-*.json"))]
    result = {"status": "complete_with_disagreements" if bad else "accepted", "binding_sha256": digest(LOCK), "groups": len(details),
              "full_menu_targets": len(labels) // len(MODES), "true_full_menu_failures": sum(x["failed"] is True and x["strategy"] == "exhaustive" for x in labels),
              "timed_aggregates": aggregates, "paired_contrasts": contrasts, "case_rows": details, "cold_start_segments": starts}
    write_local(OUT / "label-parity.json", labels)
    write_local(OUT / "acceptance.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run", "verify"))
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    if args.stage == "preflight":
        print(prepare())
    elif args.stage == "run":
        if args.max_cases is not None and args.max_cases <= 0:
            parser.error("Expected a positive pending-case limit")
        run(args.max_cases)
    else:
        print(verify()["status"])


if __name__ == "__main__":
    main()
