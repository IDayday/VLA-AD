"""Compare frozen one-bit policies with the exact native contact-clock domain."""

import argparse
import ast
from collections import Counter
from pathlib import Path

import numpy as np

import motion_label_transport as geometry
from qwen_cohort import PILOT, digest, read, write_local
from world_bit_confirm import OUT as CONFIRM_OUT, load_input, lock_design
from world_bit_native import ABLATION, OUT as TRANSPORT_OUT, frozen_arrays, lock_inputs
from world_bit_native_verify import label_set
from world_bit_transport import model, policy
from world_gap_native_env import OUT as EARLIER_NATIVE
from world_motion_physics_check import polygon, signed_edge_gap, upstream
from world_pair_physics import DT, ENVIRONMENT


OUT = PILOT / "results/world-bit-clock-audit"


def code_evidence():
    module = ast.parse(ENVIRONMENT.read_text())
    native, = [c for c in module.body if isinstance(c, ast.ClassDef) and c.name == "HUGSimEnv"]
    methods = {f.name: f for f in native.body if isinstance(f, ast.FunctionDef)}
    operations = {}
    for name in ("reset", "step", "_get_obs", "_get_info"):
        method = methods[name]
        calls = {n.func.id: n.lineno for n in ast.walk(method) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id in ("bg_collision_det", "fg_collision_det")}
        operations[name] = {"first_line": method.lineno, "last_line": method.end_lineno, "collision_test_lines": calls}
    assert not any(operations[k]["collision_test_lines"] for k in ("reset", "_get_obs", "_get_info"))
    assert set(operations["step"]["collision_test_lines"]) == {"fg_collision_det", "bg_collision_det"}
    advance = methods["step"].body[0]
    assert isinstance(advance, ast.AugAssign) and ast.unparse(advance) == "self.timestamp += self.dt"
    assert advance.lineno < min(operations["step"]["collision_test_lines"].values())
    operations["step"]["time_advance_line"] = advance.lineno
    return {"path": str(ENVIRONMENT), "sha256": digest(ENVIRONMENT), "native_methods": operations,
            "audit": "The native reset/current observation does not call the contact detectors. The native step increments time before detector calls."}


def initial_measurement(traces):
    focal = {}
    for oracle in traces:
        if "trace" not in oracle:
            continue
        state = oracle["trace"]["initial"]
        actor, = state["actor_boxes"]
        world = oracle["world"]
        if world in focal and focal[world] != (state["ego_box"], actor):
            raise ValueError("A single native world changed its t=0 geometry across frozen controls")
        focal[world] = (state["ego_box"], actor)
    results = []
    for world, (ego, actor) in sorted(focal.items()):
        foreground = bool(upstream().foreground(np.asarray(ego), np.asarray([actor])))
        ego_polygon, actor_polygon = polygon(ego), polygon(actor)
        results.append({"world_index": world, "native_foreground_at_t0_independently_evaluated": foreground,
                        "exact_polygon_clearance_m": float(ego_polygon.distance(actor_polygon)),
                        "signed_separating_axis_margin_m": signed_edge_gap(ego_polygon, actor_polygon)})
    return results


def no_time_zero_model(paths, speeds):
    published_time = geometry.TIMES
    try:
        geometry.TIMES = np.arange(1, 17) * DT
        return model(paths[:, 1:], speeds)
    finally:
        geometry.TIMES = published_time


def menu_sources(menu):
    if menu == "confirm_qwen5":
        lock = lock_design()
        return (lock["sample"], CONFIRM_OUT / "acceptance.json", CONFIRM_OUT / "cases", CONFIRM_OUT / "private-oracle",
                load_input, {"independent_fixed", "shared_fixed"})
    lock = lock_inputs()
    return (lock["sample"], TRANSPORT_OUT / menu / "acceptance.json", TRANSPORT_OUT / "cases" / menu,
            TRANSPORT_OUT / "private-oracle" / menu, lambda row: frozen_arrays(menu, row), {"shared_safe_first"})


def earlier_t0():
    summary_path = EARLIER_NATIVE / "acceptance.json"
    summary = read(summary_path)
    if summary["status"] != "accepted":
        raise ValueError("Earlier audited native panel is missing")
    groups = []
    for label, ref in summary["receipts"].items():
        if digest(Path(ref["path"])) != ref["sha256"]:
            raise ValueError("Earlier native receipt changed")
        old_case = read(Path(ref["path"]))
        states = [{"world": i, "trace": action["arms"][world]} for action in old_case["results"].values()
                  for i, world in enumerate(("slow", "fast"))]
        groups.append({"id": label, "group": old_case["group"], "t0_worlds": initial_measurement(states)})
    states = [world for case in groups for world in case["t0_worlds"]]
    result = {"status": "audited_previous_controlled_t0_only", "source_native_sha256": digest(summary_path),
              "t0_native_states": len(states), "t0_confirmed_foreground_contacts": sum(
                  t["native_foreground_at_t0_independently_evaluated"] for t in states),
              "minimum_t0_polygon_clearance_m": min(t["exact_polygon_clearance_m"] for t in states), "cases": groups}
    write_local(OUT / "earlier_online8_t0.json", result)
    return result


def verify(menu):
    cases, receipt_file, labels_root, raw_root, read_input, native_policies = menu_sources(menu)
    if not receipt_file.is_file():
        return {"status": "pending_native", "menu": menu}
    receipt = read(receipt_file)
    details, diffs = [], []
    for row in cases:
        identifier = row["id"]
        traces = read(raw_root / identifier / "exhaustive.json")
        native = read(labels_root / f"{identifier}.json")
        exhaustive = native["strategies"]["exhaustive"]
        expected_sha = exhaustive.get("private_oracle_sha256", exhaustive.get("private_sha256"))
        if expected_sha != digest(raw_root / identifier / "exhaustive.json"):
            raise ValueError("Initial state or reference native bit source changed")
        initial = initial_measurement(traces)
        truth = label_set(exhaustive["labels"])
        arrays = read_input(row)
        original = model(arrays["local_xy_yaw"], arrays["speed"])
        precise = no_time_zero_model(arrays["local_xy_yaw"], arrays["speed"])
        same_domains = bool(np.array_equal(original, precise))
        checks = {}
        for shared, order in ABLATION:
            label = f"{'shared' if shared else 'independent'}_{order}"
            old, new = (policy(g, native["route_success_excluded"], lambda w, a: truth[w, a], shared, order)
                        for g in (original, precise))
            yo, yn = label_set(old["labels"]), label_set(new["labels"])
            old_query = [(q["world"], q["action"], q["failed"]) for q in old["events"]]
            new_query = [(q["world"], q["action"], q["failed"]) for q in new["events"]]
            checks[label] = {"original_17_calls": len(old_query), "native_clock_16_calls": len(new_query),
                             "same_query_sequence": old_query == new_query, "same_complete_internal_trace": old["events"] == new["events"],
                             "same_predicted_bits": yo == yn, "original_mismatch_count": sum(yo[k] != truth[k] for k in truth),
                             "native_clock_mismatch_count": sum(yn[k] != truth[k] for k in truth),
                             "native_replay_comparison": (old["events"] == native["strategies"][label]["events"] if label in native_policies else None)}
            if old_query != new_query:
                diffs.append({"id": identifier, "strategy": label, "original_queries": old_query, "strict_queries": new_query})
        details.append({"id": identifier, "group": row["group"], "t0_worlds": initial, "grids_bitwise_equal": same_domains,
                        "changed_geometry_entries": int(np.count_nonzero(original != precise)), "configurations": checks})
    grid_differences = Counter()
    for d in details:
        grid_differences.update({k: a for k, a in (("changed_geometry_entries", d["changed_geometry_entries"]),
                                ("cases_with_changed_grids", int(not d["grids_bitwise_equal"])))})
    t0 = [state for group in details for state in group["t0_worlds"]]
    totals = {label: {"calls_17": sum(c["configurations"][label]["original_17_calls"] for c in details),
                      "calls_16": sum(c["configurations"][label]["native_clock_16_calls"] for c in details),
                      "changed_query_sequences": sum(not c["configurations"][label]["same_query_sequence"] for c in details),
                      "changed_complete_internal_traces": sum(not c["configurations"][label]["same_complete_internal_trace"] for c in details),
                      "changed_predicted_bits_cases": sum(not c["configurations"][label]["same_predicted_bits"] for c in details),
                      "native_clock_16_mismatches": sum(c["configurations"][label]["native_clock_mismatch_count"] for c in details),
                      "original_online_replay_matches": sum(c["configurations"][label]["native_replay_comparison"] is True for c in details)}
              for label in details[0]["configurations"]}
    result = {"status": "audited_without_altering_registered_runs", "menu": menu, "native_acceptance": receipt["status"],
              "source_native_sha256": digest(receipt_file), "source_clock_evidence": code_evidence(),
              "t0_native_states": len(t0), "t0_confirmed_foreground_contacts": sum(x["native_foreground_at_t0_independently_evaluated"] for x in t0),
              "minimum_t0_polygon_clearance_m": min((x["exact_polygon_clearance_m"] for x in t0), default=None),
              "minimum_t0_signed_sat_margin_m": min((x["signed_separating_axis_margin_m"] for x in t0), default=None),
              "strict_sample_seconds": (np.arange(1, 17) * DT).tolist(), "geometry_differences": dict(grid_differences),
              "query_comparisons": totals, "cases": details, "cases_with_different_native_query_sequence": diffs}
    write_local(OUT / f"{menu}.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("menu", choices=("qwen5", "mixed26", "confirm_qwen5", "earlier_online8_t0"))
    mode = parser.parse_args().menu
    x = earlier_t0() if mode == "earlier_online8_t0" else verify(mode)
    print({k: v for k, v in x.items() if k not in ("cases", "cases_with_different_native_query_sequence")})
