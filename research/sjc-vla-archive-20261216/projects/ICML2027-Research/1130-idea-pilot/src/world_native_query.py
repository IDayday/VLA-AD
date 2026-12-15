"""Execute online exhaustive and sparse HUGSIM label queries on the frozen eight scenes."""

from time import monotonic

PROCESS_START = monotonic()

import argparse
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

from qwen_cohort import PILOT, digest, read, write_local
from world_gap_native_env import ACTIONS, BINDING as FIXED_SAMPLE, HORIZON_STEPS, arm, roster
from world_motion_inputs import WORLDS
from world_native_query_policy import TARGET_CELLS, exhaustive, get_observation, route_proof, sparse
from world_pair_physics import rollout_ego
from world_view_render import configure, start_environment


OUT = PILOT / "results/world-native-query"
REFERENCE = FIXED_SAMPLE.parent
BINDING = OUT / "binding.json"
PROTOCOL = OUT / "protocol.md"
ORDER_SALT = "hug-native-query-pair-order-v1"
STRATEGIES = ("exhaustive", "sparse")


def algorithm_hashes():
    root = Path(__file__).parent
    return {name: digest(root / name) for name in (Path(__file__).name, "world_native_query_policy.py",
            "world_gap_native_env.py", "world_view_render.py", "world_motion_env_run.py",
            "motion_label_transport.py", "motion_label_transport_extended.py")}


def freeze():
    receipt = read(FIXED_SAMPLE)
    selected = sorted(receipt["samples"], key=lambda row: sha256((ORDER_SALT + "/" + row["id"]).encode()).hexdigest())
    schedule = [{"id": s["id"], "group": s["group"], "order_sha256": sha256((ORDER_SALT + "/" + s["id"]).encode()).hexdigest(),
                 "strategies": list(STRATEGIES if i % 2 == 0 else STRATEGIES[::-1])} for i, s in enumerate(selected)]
    if len(schedule) != 8 or len({s["group"] for s in schedule}) != 8:
        raise ValueError("Online timing requires the fixed eight distinct reconstructions")
    payload = {"status": "locked_online_arm_order_and_inputs", "source_sample_sha256": digest(FIXED_SAMPLE),
               "protocol_sha256": digest(PROTOCOL), "code_sha256": algorithm_hashes(), "schedule": schedule,
               "worlds": list(WORLDS), "actions": list(ACTIONS), "target_actions": list(ACTIONS[2:]),
               "no_cross_strategy_or_prior_oracle_cache": True,
               "inputs": {item["id"]: digest(REFERENCE / "inputs" / f"{item['id']}.npz") for item in schedule}}
    if BINDING.is_file() and payload != read(BINDING):
        raise ValueError("Online query protocol, code, order or inputs changed after freeze")
    if not BINDING.is_file():
        write_local(BINDING, payload)
    return payload


def inputs(selected):
    ordered = {r["id"]: r for r in selected["schedule"]}
    source = {case["id"]: (template, case) for template, case in roster()}
    for case_id, scheduled in ordered.items():
        path = REFERENCE / "inputs" / f"{case_id}.npz"
        if digest(path) != selected["inputs"][case_id]:
            raise ValueError("Numeric control input has changed")
        with np.load(path, allow_pickle=False) as data:
            u, ego, x = data["controls"], data["ego"], data["local_xy_yaw"]
            if list(data["action"]) != list(ACTIONS) or u.shape != (7, HORIZON_STEPS, 2):
                raise ValueError("Invalid online command input")
        template, case = source[case_id]
        speed = np.array([template["speed_m_s"][w] for w in WORLDS])
        if not np.isfinite(speed).all() or not 0 < speed[0] < speed[1]:
            raise ValueError("Expected strictly ordered intervention speeds")
        yield scheduled, case, speed, u, x, ego


def public_route(cam_poses):
    poses = np.asarray(cam_poses)
    return poses[:, (2, 0), 3] * np.asarray([1., -1.])


def plan():
    """Run a CPU-only input and public route preflight before locking the treatment order."""
    from world_motion_env_run import road, static_bank

    design = freeze()
    report = []
    for schedule, case, _, u, _, ego in inputs(design):
        lookup = static_bank()[case["clear"]["scenario_id"]]
        poses, _ = road(lookup["ground_parameters"])
        xy = np.asarray([rollout_ego(ego, c)[:, :2] for c in u])
        approved, _ = route_proof(xy, public_route(poses))
        report.append({"id": schedule["id"], "ground_source_sha256": digest(Path(lookup["ground_parameters"])),
                       "no_native_success_possible": dict(zip(ACTIONS, approved.tolist(), strict=True))})
    result = {"status": "cpu_input_route_verified", "binding_sha256": digest(BINDING), "cases": report,
              "native_oracle_calls": 0}
    write_local(OUT / "cpu-preflight.json", result)
    return result


def run_case(core, schedule, case, speed, controls, paths, ego):
    start = monotonic()
    scratch = OUT / "native-scenes" / case["id"]
    wrapper, scene, _ = start_environment(core, case, scratch)
    initialized = monotonic() - start
    env = wrapper.unwrapped
    try:
        native = env.planner
        route = public_route(env.ground_model[0])
        xy = np.asarray([rollout_ego(ego, command)[:, :2] for command in controls])
        separate = {}
        for name in schedule["strategies"]:
            requests = []

            def query(w, a, reason):
                request = {"world": WORLDS[w], "action": ACTIONS[a], "reason": reason}
                for attempt in range(1, 3):
                    started = monotonic()
                    record = {**request, "attempt": attempt}
                    try:
                        raw = arm(env, case, WORLDS[w], ACTIONS[a], controls[a], native, None)
                        record["trace"] = raw
                        observed = get_observation(raw)
                    except (RuntimeError, ValueError) as exc:
                        requests.append({**record, "status": "refused", "error": f"{type(exc).__name__}: {exc}",
                                         "wall_s": monotonic() - started})
                        continue
                    requests.append({**record, "status": "answered", "observation": observed, "wall_s": monotonic() - started})
                    return observed
                return None

            strategy_start = monotonic()
            result = exhaustive(query) if name == "exhaustive" else sparse(query, paths, speed, xy, route)
            wall = monotonic() - strategy_start
            labels = [{"world": WORLDS[w], "action": ACTIONS[a], "failed": failed, "source": reason}
                      for (w, a), (failed, reason) in result.pop("labels").items()]
            oracle_s = sum(item["wall_s"] for item in requests)
            separate[name] = {**result, "cohort": "fresh_native_interactive", "strategy_wall_s": wall,
                              "oracle_call_wall_s": oracle_s, "non_oracle_strategy_wall_s": wall - oracle_s,
                              "oracle_calls": len(requests), "labels": labels, "calls": requests}
            print(case["id"], name, "native_queries", len(requests), "wall_s", round(wall, 3), flush=True)
        return {"id": case["id"], "group": schedule["group"], "strategy_order": schedule["strategies"],
                "binding_sha256": digest(BINDING), "scene_initialization_s": scene,
                "shared_scene_ready_s": initialized, "strategies": separate}
    finally:
        wrapper.close()


def run():
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Wait for a designated accelerator window")
    selected = freeze()
    existing = [s["id"] for s in selected["schedule"] if (OUT / "cases" / f"{s['id']}.json").is_file()]
    import qwen_hugsim as core
    import torch

    begin = monotonic()
    configure(core, 0, "world-native-query")
    configured = monotonic()
    for item in inputs(selected):
        schedule = item[0]
        path = OUT / "cases" / f"{schedule['id']}.json"
        if not path.is_file():
            write_local(path, run_case(core, *item))
        torch.cuda.empty_cache()
    write_local(OUT / "native-execution.json", {"status": "finished_native_execution_before_reference_check",
                "binding_sha256": digest(BINDING), "existing_case_ids_on_start": existing,
                "runtime_and_imports_before_configure_s": begin - PROCESS_START, "runtime_configure_s": configured - begin,
                "full_python_driver_wall_s": monotonic() - PROCESS_START})


def paired_interval(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    draws = np.random.default_rng(36061201).integers(0, len(left), size=(5000, len(left)))
    delta = (right - left)
    estimate = delta[draws].mean(axis=1)
    ratio = right[draws].sum(axis=1) / left[draws].sum(axis=1)
    return {"reconstruction_count": len(left), "sparse_minus_exhaustive_mean": float(delta.mean()),
            "delta_reconstruction_bootstrap_p025_p975": np.percentile(estimate, [2.5, 97.5]).tolist(),
            "sparse_over_exhaustive": float(right.sum() / left.sum()),
            "ratio_reconstruction_bootstrap_p025_p975": np.percentile(ratio, [2.5, 97.5]).tolist()}


def verify():
    """Read independent, existing target outcomes only after both fresh algorithms finish."""
    binding = freeze()
    run_receipt = read(OUT / "native-execution.json")
    if run_receipt["binding_sha256"] != digest(BINDING):
        raise ValueError("The online receipt belongs to another protocol")
    target_cells = {(WORLDS[w], ACTIONS[a]) for w, a in TARGET_CELLS}
    old = read(REFERENCE / "acceptance.json")
    if old["status"] != "accepted" or old["native_arms"] != 168:
        raise ValueError("Missing accepted independent native reference")
    rows, details = [], []
    for entry in binding["schedule"]:
        token = entry["id"]
        path = OUT / "cases" / f"{token}.json"
        native = read(path)
        if native["binding_sha256"] != digest(BINDING):
            raise ValueError("Fresh case receipt changed")
        ref_path = Path(old["receipts"][token]["path"])
        if digest(ref_path) != old["receipts"][token]["sha256"]:
            raise ValueError("Reference case receipt changed")
        prior = read(ref_path)["results"]
        reference = {(w, a): get_observation(prior[a]["arms"][w])["failed"] for w, a in target_cells}
        row = {"id": token, "group": entry["group"], "order": entry["strategies"],
               "shared_scene_initialization_s": native["scene_initialization_s"], "new_native_receipt_sha256": digest(path)}
        for name in STRATEGIES:
            assessment = native["strategies"][name]
            y = {(p["world"], p["action"]): p for p in assessment["labels"]}
            if set(y) != target_cells or len(assessment["labels"]) != len(target_cells):
                raise ValueError("An online strategy lost or duplicated a target")
            mistaken = sum(p["failed"] is not None and p["failed"] != reference[k] for k, p in y.items())
            for k, p in y.items():
                details.append({"id": token, "strategy": name, "reference_failed": reference[k], **p})
            calls = assessment["calls"]
            answered = [c for c in calls if c["status"] == "answered"]
            obs_matches = [c["observation"] == get_observation(prior[c["action"]]["arms"][c["world"]]) for c in answered]
            row[name] = {"total_calls": len(calls), "probe_calls": sum(c["reason"] == "initial_native_probe" for c in calls),
                         "answered_calls": len(answered), "oracle_refusals": len(calls) - len(answered),
                         "native_steps": sum(len(c["trace"]["steps"]) for c in calls if "trace" in c),
                         "final_unanswered_targets": sum(p["failed"] is None for p in y.values()), "target_mismatches": mistaken,
                         "new_vs_previous_observed_outcome_mismatches": len(obs_matches) - sum(obs_matches),
                         "strategy_wall_s": assessment["strategy_wall_s"], "oracle_call_wall_s": assessment["oracle_call_wall_s"],
                         "non_oracle_strategy_wall_s": assessment["non_oracle_strategy_wall_s"],
                         "strategy_plus_shared_scene_initialization_s": assessment["strategy_wall_s"] + native["shared_scene_ready_s"],
                         "geometry_and_route_proof_setup_s": assessment["setup_s"], "anomalies": assessment["anomalies"]}
        rows.append(row)
    metrics = ("total_calls", "native_steps", "strategy_wall_s", "oracle_call_wall_s", "non_oracle_strategy_wall_s",
               "strategy_plus_shared_scene_initialization_s")
    scopes = {m: paired_interval([r["exhaustive"][m] for r in rows], [r["sparse"][m] for r in rows]) for m in metrics}
    totals = {name: {m: sum(row[name][m] for row in rows) for m in (*metrics, "probe_calls", "answered_calls", "oracle_refusals",
              "final_unanswered_targets", "target_mismatches", "new_vs_previous_observed_outcome_mismatches")} for name in STRATEGIES}
    corrupted = any(totals[n][k] for n in STRATEGIES for k in (
        "final_unanswered_targets", "target_mismatches", "new_vs_previous_observed_outcome_mismatches"))
    result = {"status": "results_complete_with_disagreements" if corrupted else "accepted",
              "target_cells_per_strategy": len(rows) * len(target_cells), "strategy_totals": totals,
              "paired_reconstruction_intervals": scopes, "case_rows": rows, "timing": run_receipt,
              "shared_scene_initialization_s": sum(r["shared_scene_initialization_s"] for r in rows),
              "existing_reference_sha256": digest(REFERENCE / "acceptance.json")}
    write_local(OUT / "label-parity.json", details)
    write_local(OUT / "acceptance.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run", "verify"))
    option = parser.parse_args().stage
    if option == "preflight":
        print(plan())
    elif option == "run":
        run()
    else:
        print(verify()["status"])


if __name__ == "__main__":
    main()
