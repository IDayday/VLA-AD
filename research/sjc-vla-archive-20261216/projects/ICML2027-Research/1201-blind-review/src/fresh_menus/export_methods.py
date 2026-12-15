"""Export anonymous native-method receipts after the complete on-node audit."""

from collections import Counter
from datetime import datetime, timezone
import re
from shutil import copyfile
from pathlib import Path

import numpy as np
from methods_replay import profile_digest, results
from node import HOST, JOB, LOGS, STAGES, supplement
from pipeline import (COUNTS, INPUT, LOCK, OUTPUT, PILOT, ROOT, ROSTER, SLOTS, STUDY, WORLDS,
                      check, digest, gate, load, save, stable_hash)
from verify import acceptance, validate_public, validate_truth


POOL_RESULTS = ROOT.parents[1] / "compute-pool/pools/main/results"
PACKAGE = OUTPUT / "package"


def iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def encoded_cells(values):
    packed = sum(int(bit) << i for i, bit in enumerate(bit for row in values for bit in row))
    return f"{packed:015x}"


def native_event(event):
    return [event["steps"], sum(int(v) << i for i, v in enumerate(event["step_flags"][-1]))]


def stages():
    preflight = load(LOGS / "DLC_PREFLIGHT.json")
    check(preflight["job"] == JOB and preflight["hostname"] == HOST, "Wrong node preflight")
    probe_path = POOL_RESULTS / "icml27-blind-fresh-node-verify.json"
    probe = load(probe_path)
    check(probe["status"] == "COMPLETE" and probe["node"] == HOST and probe["returncode"] == 0, "Incomplete node preflight")
    run_records = []
    for stage, (_, expected_substages) in STAGES.items():
        base = f"icml27-blind-fresh-{stage}"
        result_path = POOL_RESULTS / (base + ".json")
        result = load(result_path)
        start_path = LOGS / stage / base / "START.json"
        start = load(start_path)
        runtime = start["runtime"]
        check(result["status"] == "COMPLETE" and result["returncode"] == 0 and result["node"] == HOST
              and runtime["job"] == JOB and runtime["hostname"] == HOST
              and runtime["old_marker_sha256"] == preflight["old_marker_sha256"]
              and len(runtime["devices"]) == len(set(runtime["devices"])) == 16
              and start["stages"] == list(expected_substages) and start["roster_sha256"] == digest(ROSTER), "Invalid run scope")
        run_records.append({"phase": stage, "subphases": start["stages"], "node_code": "node-01",
                            "physical_devices": len(runtime["devices"]), "completed": True,
                            "runtime_binding": runtime, "start_utc": iso(start_path.stat().st_mtime),
                            "finish_utc": result["time"], "pool_completion_sha256": digest(result_path),
                            "source_lock_sha256": digest(start_path)})
    return preflight, run_records


def physical_public_rows(meta):
    approved = {}
    summaries = {}
    for split in COUNTS:
        folder, accepted, assigned = acceptance("public", split)
        public = validate_public(folder, accepted, assigned)
        summaries[split] = validate_truth(split, public, accepted)
        for ident, row in assigned.items():
            public_row = public[ident]
            qfile = INPUT / "candidates" / f"{ident}.json"
            afile = INPUT / "alpa-candidates" / f"{ident}.json"
            rfile = supplement(row) / ident / "RENDER.json"
            qwen, alpa, render = map(load, (qfile, afile, rfile))
            same_history = (qwen["factual_history"] == alpa["binding"]["factual_history"] ==
                            public_row["source"]["factual_history"] == row["factual_history"])
            check(same_history and qwen["frames_sha256"] == row["frames_sha256"] and
                  render["focal_replay_exact"] and render["source_receipt_sha256"] == row["render_sha256"] and
                  public_row["source"]["added_render_sha256"] == alpa["binding"]["supplement_sha256"] == digest(rfile)
                  and public_row["source"]["qwen_sha256"] == digest(qfile)
                  and public_row["source"]["alpamayo_sha256"] == digest(afile), "Factual render or model action binding changed")
            check([a["name"] for a in qwen["actions"]] == SLOTS[:8] and len(alpa["actions"]) == 2 and
                  np.asarray([a["native"] for a in qwen["actions"]]).shape == (8, 50, 3) and
                  np.asarray([a["native_trajectory_forward_left_yaw"] for a in alpa["actions"]]).shape == (2, 64, 3) and
                  [a["expert_noise"]["seed"] for a in alpa["actions"]] == row["alpa_seeds"]["action_seeds"],
                  "Wrong model slot or original trajectory length")
            target = load(OUTPUT / "truth" / split / f"{ident}.json")
            approved[ident] = (row, public_row, target)
        summaries[split].update(public_acceptance_sha256=digest(folder / "ACCEPTED.json"),
                                recordings=len({r["recording"] for r in assigned.values()}),
                                anchors=len(assigned), phase_counts=dict(
                                    original_render=len(assigned),
                                    supplemented_exact_history=len(assigned),
                                    reused_verified_history=sum(r["previous_supplement"] for r in assigned.values()),
                                    newly_rerendered_history=sum(not r["previous_supplement"] for r in assigned.values()),
                                    qwen_slots=8 * len(assigned), alpamayo_slots=2 * len(assigned),
                                    numerical_menus=len(assigned), native_independent_parity=len(assigned)))
    check(set(approved) == {r["id"] for r in meta["rows"]}, "The two accepted partitions are not exhaustive")
    return approved, summaries


def main():
    bound = gate()
    preflight, stage_rows = stages()
    meta = load(ROSTER)
    all_rows, summaries = physical_public_rows(meta)
    earlier = load(STUDY / "inputs/hug/recording-classes.json")["rows"]
    history = {}
    for case, row in earlier.items():
        earlier_result = STUDY / "results/hug" / row["split"] / f"{case}.json"
        check(earlier_result.is_file() and load(earlier_result)["all_tables_agree"], "Original result visibility was not verified")
        history[case] = row["recording"]
    old_references = {history[r] for r in meta["old_reference_ids"]}
    seen = set(history.values())
    trained = set(meta["training_recordings"])
    fresh_test = {r["recording"] for r, _, _ in all_rows.values() if r["split"] == "test"}
    check(fresh_test <= old_references and not (fresh_test & trained), "Unexpected test recording lineage")
    check(not (set(earlier) & set(all_rows)), "Fresh and earlier anchor identities overlap")
    runtime = stage_rows[-1]["runtime_binding"]
    check(all(bound[k] == runtime[k] for k in bound), "Node did not independently bind the locked prediction")
    test_truth = OUTPUT / "truth/test"
    start_file = LOGS / "test-truth/icml27-blind-fresh-test-truth/START.json"
    first = min((test_truth / f"{case}.json").stat().st_mtime for case, (r, _, _) in all_rows.items() if r["split"] == "test")
    locked, started, accepted = (p.stat().st_mtime for p in (LOCK, start_file, test_truth / "ACCEPTED.json"))
    check(locked <= started <= first <= accepted, "A prospective truth receipt predates its prediction lock")
    gate_data = {"runtime_bound_to_prediction_and_public": True, "rows_bound_to_prediction_and_public": True,
                 "native_worker_start_seconds_after_lock": started - locked,
                 "first_truth_receipt_seconds_after_lock": first - locked,
                 "accepted_seconds_after_lock": accepted - locked}
    train_start = (LOGS / "train/icml27-blind-fresh-train/START.json").stat().st_mtime
    old_train_rows = [case for case, (r, _, _) in all_rows.items() if r["split"] == "train" and
                      (OUTPUT / "truth/train" / f"{case}.json").stat().st_mtime < train_start]
    check(len(old_train_rows) == 1, "Expected one validated one-device training smoke reused by the formal suite")
    summaries["train"]["execution"] = {"development-device": len(old_train_rows), "formal-worker": 55 - len(old_train_rows)}
    summaries["test"]["execution"] = {"formal-worker": 67}
    private = {"schema_version": 1, "status": "accepted", "node_preflight": preflight,
               "prediction_sha256": bound, "actual_prediction_lock_utc": iso(locked),
               "earliest_test_accepted_row_utc": iso(first), "gate": gate_data, "stages": stage_rows,
               "reused_same_protocol_dsw_training_rows": old_train_rows,
               "cohort": {"parent_anchors": 195, "previously_evaluated_anchors": len(history), "fresh_anchors": len(all_rows),
                          "train_source_recordings": len(trained), "fresh_test_recordings": len(fresh_test),
                          "fresh_test_previously_evaluated_recordings": len(seen & fresh_test),
                          "fresh_test_overlap_with_training_recordings": len(trained & fresh_test)},
               "splits": summaries}
    recs = {p: f"r{i:03}" for i, p in enumerate(sorted({r["recording"] for r, _, _ in all_rows.values()},
                        key=lambda x: stable_hash("methods-recording", x)), 1)}
    groups = {p: f"g{i:03}" for i, p in enumerate(sorted({r["group"] for r, _, _ in all_rows.values()},
                          key=lambda x: stable_hash("methods-group", x)), 1)}
    rows = []
    for i, ident in enumerate(sorted(all_rows, key=lambda x: stable_hash("methods-anchor", x)), 1):
        r, p, y = all_rows[ident]
        rows.append({"anchor": f"a{i:03}", "recording": recs[r["recording"]], "group": groups[r["group"]],
                     "corpus": r["corpus"], "split": r["split"], "historically_evaluated_recording": r["recording"] in seen,
                     "execution": "development-device" if ident in old_train_rows else "formal-worker",
                     "factual_history": r["factual_history"], "initial_actor_speed_m_s": r["initial_speed"],
                     "prescribed_motion_sha256": profile_digest(p["displacement"]),
                     "first_terminal": [native_event(e) for world in y["native_events"] for e in world],
                     "independent_geometry_mask": encoded_cells(y["whitebox_failure_grid"]),
                     "aliases": p["aliases"], "route_eligible": p["eligible"],
                     "render_reset_parity": [[e["w"], e["a"], e["render"], *native_event(e)] for e in y["parity_events"]],
                     "time_s": {k: y["timing_s"][k] for k in ("native_rollouts", "parity_rollouts", "whitebox_after_index", "total")}})
    data = {"schema_version": 1, "slot_names": SLOTS, "world_names": list(WORLDS), "rows": rows}
    public_provenance = {
        "schema_version": 1, "scope": private["cohort"], "gate": gate_data,
        "stages": [{k: row[k] for k in ("phase", "subphases", "node_code", "physical_devices", "completed")}
                   for row in stage_rows],
        "expected": {k: {"anchors": v["anchors"], "recordings": v["recordings"], "native_cells": v["native_calls"],
                         "phase_counts": v["phase_counts"], "execution": v["execution"]} for k, v in summaries.items()},
        "source_fingerprints": {"fully_observed_geometry": digest(STUDY / "src/hug_geometry.py"),
                                "native_terminal_oracle": digest(STUDY / "src/hug_truth.py"),
                                "native_simulator_step": summaries["test"]["native_source_sha256"][0],
                                "qwen_menu_implementation": digest(STUDY / "src/hug_candidates.py"),
                                "alpamayo_inference_driver": digest(PILOT / "src/alpa15_motion_infer.py"),
                                "validated_time_alignment": digest(PILOT / "src/alpa15_motion_inputs.py"),
                                "control_and_tracking_implementation": digest(PILOT / "src/world_pair_physics.py")}}
    private["portable_result"] = results(data, public_provenance)
    save(OUTPUT / "FORMAL_ACCEPTANCE.json", private)
    PACKAGE.mkdir(parents=True, exist_ok=True)
    save(PACKAGE / "records.json", data)
    save(PACKAGE / "provenance.json", public_provenance)
    copyfile(Path(__file__).with_name("methods_replay.py"), PACKAGE / "verify_methods.py")
    candidates = sorted(p for p in PACKAGE.iterdir() if p.is_file() and p.name != "manifest.json")
    unsafe = re.compile(r"/mnt/|/root/|dlc[a-z0-9]{10,}|m-[a-f0-9]{12}-|[\w.+-]+@[\w.-]+[.]\w+", re.I)
    check(not any(unsafe.search(p.read_text()) for p in candidates), "An internal path or identifier escaped the release projection")
    save(PACKAGE / "manifest.json", {"schema_version": 1, "sha256": {p.name: digest(p) for p in candidates}})
    print(PACKAGE.relative_to(ROOT), len(rows), "accepted anonymous records")


if __name__ == "__main__":
    main()
