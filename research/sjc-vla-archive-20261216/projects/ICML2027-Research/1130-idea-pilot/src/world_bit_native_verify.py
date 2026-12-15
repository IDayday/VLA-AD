"""Independently verify fresh one-bit outcomes and replay prespecified offline baselines."""

from collections import Counter
import numpy as np

from qwen_cohort import digest, read, write_local
from world_bit_native import ABLATION, LOCK, MENUS, OUT, STRATEGIES, frozen_arrays, lock_inputs
from world_bit_transport import TOLERANCE_M, model, policy
from world_native_query import paired_interval
from world_native_query_policy import get_observation
from world_pair_physics import DT


def label_set(records):
    labels = {(p["world"], p["action"]): p["failed"] for p in records}
    if len(labels) != len(records):
        raise ValueError("A frozen strategy duplicated a target")
    return labels


def native_checks(traces, arrays, record):
    seen = {}
    flags = Counter()
    for query in traces:
        w, a = query["world"], query["action"]
        if (w, a) in seen:
            raise ValueError("A strategy used the same query twice")
        if "trace" not in query or query["failed"] is None:
            flags["refused"] += 1
            seen[w, a] = None
            continue
        trace = query["trace"]
        observed = get_observation(trace)
        if observed["failed"] != query["failed"]:
            raise ValueError("The one-bit oracle and its raw native trace disagree")
        rows = trace["steps"]
        exact_controls = np.array_equal(arrays["controls"][a, :len(rows)], [r["control_acc_m_s2_steer_rate_rad_s"] for r in rows])
        native_time = [r["timestamp"] - trace["initial"]["time_s"] for r in rows]
        exact_time = np.array_equal(native_time, np.arange(1, len(rows) + 1) * DT)
        exact_cameras = all(len(r["render_shapes"]) == 3 for r in rows)
        if not exact_controls or not exact_time or not exact_cameras:
            flags["clock_controls_or_camera_mismatch"] += 1
        if record["route_success_excluded"][a] and observed["route_success"]:
            flags["route_guard_contradiction"] += 1

        initial = trace["initial"]
        px, py, yaw = initial["ego_world_state"][:3]
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        actor = np.asarray([initial["actor_boxes"][0], *[r["actor_boxes"][0] for r in rows]])
        relative = actor[:, :2] - np.array([px, py])
        along = relative @ heading
        width, length = actor[:, 3], actor[:, 4]
        specified = (0 <= along[0] <= 100 and np.all((.5 <= width) & (width <= 4.5))
                     and np.all((1 <= length) & (length <= 15)))
        x_error = abs(along - along[0] - np.arange(len(actor)) * DT * arrays["speed"][w])
        y_error = abs(relative @ (heading[::-1] * [-1, 1]))
        angle = np.arctan2(np.sin(actor[:, 6] - yaw), np.cos(actor[:, 6] - yaw))
        radius = np.hypot(width, length) / 2
        if not specified or np.max(np.hypot(x_error, y_error) + abs(angle) * radius) > TOLERANCE_M:
            flags["physical_geometry_outside_certificate_support"] += 1
        seen[w, a] = trace
    return seen, flags


def verify(menu):
    lock = lock_inputs()
    completed = OUT / "cases" / menu
    missing = [r["id"] for r in lock["sample"] if not (completed / f"{r['id']}.json").is_file()]
    if missing:
        return {"status": "pending_native", "remaining_cases": missing}
    details, rows = [], []
    for locked in lock["sample"]:
        cid = locked["id"]
        record_path = completed / f"{cid}.json"
        record = read(record_path)
        if record["binding_sha256"] != digest(LOCK) or record["strategy_order"] != locked["strategy_order"]:
            raise ValueError("One-bit native record is bound to another experiment")
        arrays = frozen_arrays(menu, locked)
        if arrays["names"].tolist() != record["actions"]:
            raise ValueError("One-bit candidate order changed")
        n = len(record["actions"])
        expected = {(w, a) for w in range(2) for a in range(n)}
        truth, new = (label_set(record["strategies"][name]["labels"]) for name in STRATEGIES)
        if set(truth) != expected or set(new) != expected:
            raise ValueError("A strategy missed an expected target")
        row = {"id": cid, "group": locked["group"], "strategy_order": record["strategy_order"],
               "receipt_sha256": digest(record_path), "scene_setup_s": record["scene_setup_s"],
               "exact_duplicates": len(MENUS[menu]) - n, "canonical_targets": 2*n,
               "full_menu_labeled_cells": 2*len(MENUS[menu]),
               "measured": {}, "frozen_offline_count_ablations": {}}
        traces = {}
        for strategy in STRATEGIES:
            raw_path = OUT / "private-oracle" / menu / cid / f"{strategy}.json"
            raw = read(raw_path)
            s = record["strategies"][strategy]
            if digest(raw_path) != s["private_oracle_sha256"] or len(raw) != s["total_calls"]:
                raise ValueError("Untrusted or incomplete native truth audit")
            if len(raw) > len(expected) or strategy == "exhaustive" and len(raw) != len(expected):
                raise ValueError("Measured native count exceeded the independent canonical exhaustive ceiling")
            if [(q["world"], q["action"], q["failed"]) for q in raw] != [(q["world"], q["action"], q["failed"]) for q in s["events"]]:
                raise ValueError("Teacher's one-bit receipt differs from measured simulator output")
            traces[strategy], flags = native_checks(raw, arrays, record)
            row["measured"][strategy] = {**{k: s[k] for k in ("total_calls", "oracle_wall_s", "teacher_wall_s", "strategy_wall_s", "native_steps")},
                                         "scene_setup_plus_strategy_wall_s": s["strategy_wall_s"] + record["scene_setup_s"],
                                         "native_audit_violations": dict(flags), "strategy_anomalies": s["anomalies"]}
        same = 0
        for a in range(n):
            slow, fast = (traces["exhaustive"][w, a] for w in range(2))
            if slow is None or fast is None:
                continue
            overlap = zip(slow["steps"], fast["steps"])
            keys = ("world_ego_state", "background", "offroute", "route_completion", "route_offset_m")
            same += int(all(all(s[k] == f[k] for k in keys) for s, f in overlap))
        row["native_background_parity_count"] = same
        row["native_background_parity_expected"] = n
        row["target_mismatches"] = sum(new[k] is not None and truth[k] is not None and new[k] != truth[k] for k in expected)
        row["unanswered_targets"] = sum(new[k] is None or truth[k] is None for k in expected)
        row["observed_native_query_mismatches"] = sum(get_observation(t) != get_observation(traces["exhaustive"][k])
                   for k, t in traces["shared_safe_first"].items() if t is not None and traces["exhaustive"][k] is not None)
        full = locked["dedup"][menu]["alias_to_canonical"]
        source_flags = {(q["world"], q["action"]): q["source"] for q in record["strategies"]["shared_safe_first"]["labels"]}
        details.extend({"id": cid, "world": lock["worlds"][w], "action": name, "exhaustive": truth[w, rep],
                        "shared_safe_first": new[w, rep], "shared_label_source": source_flags[w, rep],
                        "canonical_action": record["actions"][rep]}
                       for name, rep in zip(MENUS[menu], full, strict=True) for w in range(2))
        states = model(arrays["local_xy_yaw"], arrays["speed"])
        for shared, order in ABLATION:
            key = f"{'shared' if shared else 'independent'}_{order}"
            alt = policy(states, record["route_success_excluded"], lambda w, a: truth[w, a], shared=shared, ordering=order)
            mismatch = sum(outcome is not None and truth[k] is not None and outcome != truth[k]
                           for k, outcome in label_set(alt["labels"]).items())
            row["frozen_offline_count_ablations"][key] = {"virtual_calls": len(alt["events"]), "mismatch_with_truth": mismatch,
                                                               "events": alt["events"], "anomalies": alt["anomalies"]}
            if key == "shared_safe_first":
                row["online_offline_active_transcript_exact"] = alt["events"] == record["strategies"][key]["events"]
        rows.append(row)
    measured_keys = ("total_calls", "native_steps", "oracle_wall_s", "teacher_wall_s", "strategy_wall_s", "scene_setup_plus_strategy_wall_s")
    totals = {s: {k: sum(r["measured"][s][k] for r in rows) for k in measured_keys} for s in STRATEGIES}
    paired = {k: paired_interval([r["measured"][s][k] for r in rows], [r["measured"][t][k] for r in rows])
              for k in ("total_calls", "native_steps", "strategy_wall_s", "scene_setup_plus_strategy_wall_s")
              for s, t in (STRATEGIES,)}
    passive = {k: {"virtual_total_calls": sum(r["frozen_offline_count_ablations"][k]["virtual_calls"] for r in rows),
                   "target_mismatches": sum(r["frozen_offline_count_ablations"][k]["mismatch_with_truth"] for r in rows)}
               for k in rows[0]["frozen_offline_count_ablations"]}
    bad = any(r["target_mismatches"] or r["unanswered_targets"] or r["observed_native_query_mismatches"]
              or not r["online_offline_active_transcript_exact"] or r["native_background_parity_count"] != r["native_background_parity_expected"]
              or any(r["measured"][s]["native_audit_violations"] for s in STRATEGIES) for r in rows)
    part_receipts = []
    for path in sorted((OUT / "run-parts").glob(f"{menu}-*.json")):
        doc = read(path)
        if doc["binding_sha256"] != digest(LOCK):
            raise ValueError("Cold-start receipt changed binding")
        part_receipts.append({"file": str(path), **doc})
    result = {"status": "completed_with_refusals_or_mismatches" if bad else "accepted", "menu": menu, "binding_sha256": digest(LOCK),
              "reconstruction_count": len(rows), "canonical_target_count": sum(r["canonical_targets"] for r in rows),
              "full_menu_target_count": len(details), "true_full_menu_failures": sum(x["exhaustive"] is True for x in details),
              "target_mismatches": sum(r["target_mismatches"] for r in rows), "total_unanswered": sum(r["unanswered_targets"] for r in rows),
              "frozen_offline_count_ablations": passive, "paired_reconstruction_intervals": paired, "cold_start_segments": part_receipts,
              "actual_strategy_chart": totals, "rows": rows}
    write_local(OUT / menu / "label-parity.json", details)
    write_local(OUT / menu / "acceptance.json", result)
    return result
