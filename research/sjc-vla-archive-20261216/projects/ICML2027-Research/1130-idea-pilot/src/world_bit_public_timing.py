"""Measure the public preprocessing excluded from the frozen label-stage timer."""

from time import perf_counter_ns

PROCESS_START = perf_counter_ns()

import argparse

import numpy as np

from qwen_cohort import PILOT, digest, write_local
from world_bit_confirm import LOCK as CONFIRM_LOCK, load_input, lock_design
from world_bit_native import LOCK as TRANSPORT_LOCK, MENUS, frozen_arrays, lock_inputs, route_flags
from world_gap_shift_inputs import load_cases
from world_motion_env_run import road, static_bank
from world_native_query import public_route


OUT = PILOT / "results/world-bit-public-preparation/timing.json"


def milliseconds(start, end):
    return (end - start) / 1e6


def distribution(samples):
    return {"p50_ms": float(np.percentile(samples, 50)), "p90_ms": float(np.percentile(samples, 90)),
            "min_ms": float(np.min(samples)), "max_ms": float(np.max(samples))}


def measure(menu, row, poses, arrays, repetitions, input_load_ms):
    durations = []
    for _ in range(repetitions + 1):
        start = perf_counter_ns()
        eligible, _ = route_flags(arrays["ego_xy"], public_route(poses))
        guarded = perf_counter_ns()
        public = {"local_xy_yaw": arrays["local_xy_yaw"].tolist(), "route_success_excluded": eligible.tolist(),
                  "intervention_speeds_m_s": arrays["speed"].tolist()}
        built = perf_counter_ns()
        if len(public["local_xy_yaw"]) != len(public["route_success_excluded"]):
            raise ValueError("Public packet shape changed")
        durations.append((milliseconds(start, guarded), milliseconds(guarded, built), milliseconds(start, built)))
    values = np.array(durations)
    return {"id": row["id"], "group": row["group"], "menu": menu, "unique_actions": len(eligible),
            "input_array_load_ms": input_load_ms, "first_public_build_ms": values[0, 2],
            "route_guard": distribution(values[1:, 0]), "packet_construction": distribution(values[1:, 1]),
            "total_public_preparation": distribution(values[1:, 2]), "per_trial_total_ms": values[1:, 2].tolist()}


def run(repetitions, import_ms):
    readonly_start = perf_counter_ns()
    original, confirm = lock_inputs(), lock_design()
    lock_ready = perf_counter_ns()
    source_rows = {row["id"]: row for row in (*original["sample"], *confirm["sample"])}
    native = {c["id"]: c for c in load_cases(list(source_rows))}
    worlds = static_bank()
    storage_ready = perf_counter_ns()
    rows, data_files = [], []
    for row in source_rows.values():
        case = native[row["id"]]
        lookup = worlds[case["clear"]["scenario_id"]]
        start = perf_counter_ns()
        poses, _ = road(lookup["ground_parameters"])
        stop = perf_counter_ns()
        data_files.append({"id": row["id"], "pose_count": len(poses), "separate_ground_pose_load_ms": milliseconds(start, stop)})
        menus = MENUS if "dedup" in row else {"confirm_qwen5": None}
        for menu in menus:
            load_start = perf_counter_ns()
            arrays = frozen_arrays(menu, row) if "dedup" in row else load_input(row)
            load_done = perf_counter_ns()
            rows.append(measure(menu, row, poses, arrays, repetitions, milliseconds(load_start, load_done)))
    grouped = {}
    for key in (*MENUS, "confirm_qwen5"):
        chosen = [row for row in rows if row["menu"] == key]
        sums = np.asarray([r["per_trial_total_ms"] for r in chosen]).sum(axis=0)
        grouped[key] = {"groups": len(chosen), "cold_sum_public_build_ms": sum(r["first_public_build_ms"] for r in chosen),
                        "sum_per_case_p50_public_build_ms": sum(r["total_public_preparation"]["p50_ms"] for r in chosen),
                        "sum_per_case_p90_public_build_ms": sum(r["total_public_preparation"]["p90_ms"] for r in chosen),
                        "panel_build_time_distribution": distribution(sums),
                        "sum_separate_array_load_ms": sum(r["input_array_load_ms"] for r in chosen)}
    result = {"status": "measured_cpu_optional_public_preparation", "trial_repeats_per_case_menu": repetitions,
              "legacy_frozen_bindings_sha256": {"transport": digest(TRANSPORT_LOCK), "confirmation": digest(CONFIRM_LOCK)},
              "included": ["in-memory native route point coordinate conversion", "route exclusion guard", "construct teacher packet as Python lists"],
              "already_in_measured_strategy_timer": ["packet JSON encoding", "pipe transmission", "teacher compute", "the native simulator oracle"],
              "runtime_import_ms": import_ms, "separately_load_and_hash_frozen_designs_ms": milliseconds(readonly_start, lock_ready),
              "separately_load_normalized_scene_metadata_ms": milliseconds(lock_ready, storage_ready),
              "separate_ground_pose_load_total_ms": sum(r["separate_ground_pose_load_ms"] for r in data_files),
              "runtime_total_ms_before_receipt_write": milliseconds(PROCESS_START, perf_counter_ns()),
              "overall": grouped, "per_case_menu": rows, "pose_loading": data_files}
    write_local(OUT, result)
    return grouped


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--repeats", type=int, default=40)
    options = args.parse_args()
    if options.repeats < 10:
        args.error("Use at least ten repeats for timing quantiles")
    print(run(options.repeats, milliseconds(PROCESS_START, perf_counter_ns())))


if __name__ == "__main__":
    main()
