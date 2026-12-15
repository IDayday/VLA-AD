"""Run frozen recording/seed SMART acquisition controls with measured episode stopping."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import rollout as base
from official import ROOT, load_model, sha256 as file_sha
from token_bounds_r3 import EPS, TICKS, aabb_disjoint, actor_input, decode_library, ego_box, native_templates, reach_margins, simple_radius

import numpy as np
import torch
from engine_nuplan import Window, native_proposals, replay_ego, rollout, route_metrics, tracking_controller, vector_contacts, write_atomic
from nuplan.common.actor_state.oriented_box import in_collision


BASELINE = ("nuplan_idm_initial", "nuplan_simple", "nuplan_log_future")
STRATEGIES = ("consumed", "early", "first", "key", "circle", "aabb", "token")
MASKED = ("circle", "aabb", "token")
HORIZONS = (1.0, 4.0)
DRAW_IDS = (20261201, 20261202)


class KnownCollision(Exception):
    def __init__(self, outcome, tick, source):
        self.outcome, self.tick, self.source = outcome, tick, source


class FormalObserver(base.AuditSMART):
    def __init__(self, model, scene, record, seed, options, expected_ego, initial, cache):
        super().__init__(model, scene, record["token"], seed, initial=initial, one_token=True,
                         shared_input_cache=cache, skip_cached_features=True)
        self.strategy = options
        self.ego = expected_ego
        self.library = native_templates(model.smart.encoder.agent_encoder) if options in MASKED else None
        self.cert = []

    def update_observation(self, iteration, next_iteration, history):
        if self.strategy != "consumed":
            ego, others = history.current_state
            if any(in_collision(ego.car_footprint, a.box) for a in others.tracked_objects):
                raise KnownCollision(True, iteration.index, "observed_contact")
        return super().update_observation(iteration, next_iteration, history)

    def _run_smart_inference(self, features):
        remaining = len(self.ego) - self._frame_ctr
        if self.strategy not in MASKED or not 1 <= remaining <= TICKS:
            return super()._run_smart_inference(features)
        audited = base.run_audited_forward

        def terminal(network, data, infer, short, audit):
            start = perf_counter()
            actors = actor_input(network, data, self._agents, remaining)
            ego = self.ego[-remaining:]
            if self.strategy == "circle":
                clear = all(simple_radius(self.library, actor, ego) for actor in actors.values())
                answer = False if clear else None
            elif self.strategy == "aabb":
                clear = all(aabb_disjoint(decode_library(self.library, actor, remaining)[0],
                                          np.asarray(actor.current[3:5]), ego) for actor in actors.values())
                answer = False if clear else None
            else:
                clear = True
                answer = None
                for actor in actors.values():
                    predicted, _ = decode_library(self.library, actor, remaining)
                    m = reach_margins(predicted, np.asarray(actor.current[3:5]), ego)
                    clear &= bool((m > EPS).all())
                    if (m < -EPS).any(axis=1).all():
                        answer = True
                        break
                if answer is None and clear:
                    answer = False
            self.cert.append({"pre_forward_sha256": base.digest(base.record_native_input(network, data)),
                              "tick": self._frame_ctr, "actors": len(actors), "contacts_certified": answer,
                              "elapsed_s": perf_counter() - start})
            if answer is not None:
                raise KnownCollision(answer, self._frame_ctr, f"terminal_{self.strategy}")
            return audited(network, data, infer, short, audit)

        with patch.object(base, "run_audited_forward", terminal):
            return super()._run_smart_inference(features)


def actual_arm(model, scene, record, action, draw, method, expected_ego, initial, cache):
    obs = FormalObserver(model, scene, record, draw, method, expected_ego, initial, cache)
    start = perf_counter()
    source, tick, history = "completed", len(expected_ego) - 1, None
    try:
        history = rollout(scene, tracking_controller(scene), obs, action)
    except KnownCollision as stop:
        collision, tick, source = stop.outcome, stop.tick, stop.source
    wall = perf_counter() - start
    geometry = None
    hits = None
    if history is not None:
        hits = vector_contacts([s.ego_state for s in history.data],
                               [s.observation.tracked_objects for s in history.data], record["leader"], exact_devkit=True)
        collision = any(hits.values())
        geometry = base.digest(base.traced_geometry(history))
    row = {"vehicle_contact": bool(collision), "stop_reason": source, "stop_tick": tick, "outer_loop_s": wall,
           "fresh_network_calls": sum(not (r["reused_only_first_five"] or r["reused_effective_input"]) for r in obs.blocks),
           "feature_calls": obs.fresh_feature_calls,
           "feature_s": sum(obs.feature_seconds), "network_s_including_inference_audit": sum(r["elapsed_s"] for r in obs.blocks),
           "blocks": obs.blocks, "geometry_sha256": geometry, "contacts": hits, "terminal_proofs": obs.cert}
    return row, obs.initial_produced


def solve(model, case, draw, horizons, actions, methods):
    scene_full = Window(case, max(horizons))
    plans, errors = native_proposals(scene_full, max(horizons), actions)
    output = {"token": case["token"], "recording": case["recording"], "seed": draw, "errors": errors, "horizons": {},
              "action_sha256": {name: base.digest([ego_box(pose) for pose in traj.get_sampled_trajectory()])
                                for name, traj in plans.items()}}
    # Fixed actions with no viable official trajectory remain missing in the full denominator.
    for horizon in horizons:
        scene = scene_full if horizon == max(horizons) else Window(case, horizon)
        ego, route = {}, {}
        for name, traj in plans.items():
            history = replay_ego(scene, traj)
            ego[name] = np.asarray([ego_box(s) for s in history])
            route[name] = route_metrics(scene, history)
        scores = {}
        for method in methods:
            cache = {} if method in ("key", *MASKED) else None
            first = None
            results = {}
            for name, traj in plans.items():
                row, produced = actual_arm(model, scene, case, traj, draw, method, ego[name], first, cache)
                if method == "first" and first is None and produced is not None:
                    first = produced
                row["qualified"] = bool(not row["vehicle_contact"] and route[name]["drivable"] and route[name]["progress"])
                results[name] = row
            scores[method] = results
            print(f"SMART formal {case['token']} seed={draw} horizon={horizon} method={method} "
                  f"actions={len(results)} calls={sum(row['fresh_network_calls'] for row in results.values())}", flush=True)
        truth = scores["consumed"]
        parity = {}
        for method, table in scores.items():
            for name, result in table.items():
                source = truth[name]
                match = result["vehicle_contact"] == source["vehicle_contact"] and result["qualified"] == source["qualified"]
                if result["geometry_sha256"] is not None:
                    match &= result["geometry_sha256"] == source["geometry_sha256"]
                parity[f"{method}/{name}"] = match
        output["horizons"][str(horizon)] = {"route": route, "strategies": scores, "matches_exhaustive": parity}
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--rank", type=int, default=0)
    cli.add_argument("--world-size", type=int, default=1)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    if (ROOT / "results/smart") not in args.output.resolve().parents:
        cli.error("Output must stay within results/smart")
    if args.device != ("cuda" if torch.cuda.is_available() else "cpu"):
        cli.error("The current real hardware differs from the requested protocol")
    protocol = json.loads(args.protocol.read_bytes())
    if protocol.get("certificate_revision") != "r3":
        raise ValueError("r3 requires the r3 source lock")
    donor = ROOT / protocol["dataset"]
    if file_sha(donor) != protocol["dataset_sha256"]:
        raise ValueError("Frozen recording manifest changed")
    for path, digest in protocol["source_sha256"].items():
        if file_sha(ROOT / path) != digest:
            raise ValueError(f"Frozen runtime source changed: {path}")
    scenario_rows = json.loads(donor.read_bytes())["scenarios"]
    seeds = tuple(protocol["draws"])
    horizons = tuple(protocol["horizons_s"])
    actions = tuple(protocol["action_order"])
    methods = tuple(protocol["strategy_order"])
    if (seeds, horizons, actions, methods) != (DRAW_IDS, HORIZONS, BASELINE, STRATEGIES):
        raise ValueError("Changing a formal configuration requires a new locked protocol")
    if len({c["recording"] for c in scenario_rows}) != len(scenario_rows):
        raise ValueError("Multiple input scenes reuse one complete recording")
    tasks = [(case, seed) for seed in seeds for case in scenario_rows][args.rank::args.world_size]
    if not tasks:
        raise ValueError("Empty rank")
    protocol_sha = file_sha(args.protocol)
    rank_receipt = args.output / f"RANK-{args.rank:02}.json"
    if rank_receipt.exists():
        existing = json.loads(rank_receipt.read_bytes())
        expected = {f"{case['token']}-{seed}" for case, seed in tasks}
        if (existing["protocol_sha256"] != protocol_sha or existing["execution_device"] != args.device
                or set(existing["cases"]) != expected or
                any(file_sha(args.output / "rows" / f"{key}.json") != digest
                    for key, digest in existing["cases"].items())):
            raise ValueError(f"Unusable completed rank receipt {rank_receipt}")
        return
    torch.use_deterministic_algorithms(True)
    # Preserve float32 arithmetic in the native decode and reference certificate.
    torch.backends.cuda.matmul.allow_tf32 = False
    model, identity = load_model(traffic_wrapper=True)
    if args.device == "cuda":
        if torch.cuda.device_count() != 1:
            raise ValueError("Bind one card per model process")
        base.cpu_neighbor_search_for_accelerator()
    (args.output / "rows").mkdir(parents=True, exist_ok=True)
    results = {}
    for case, seed in tasks:
        key = f"{case['token']}-{seed}"
        path = args.output / "rows" / f"{key}.json"
        if path.exists():
            receipt = json.loads(path.read_bytes())
            if receipt["protocol_sha256"] != protocol_sha or receipt["model"] != {k: v for k, v in identity.items() if k != "load_seconds"}:
                raise ValueError(f"Resume receipt does not match formal inputs {key}")
        else:
            result = solve(model, case, seed, horizons, actions, methods)
            write_atomic(path, {**result, "protocol_sha256": protocol_sha,
                                "model": {k: v for k, v in identity.items() if k != "load_seconds"}})
        results[key] = file_sha(path)
    write_atomic(rank_receipt, {"protocol_sha256": protocol_sha,
                 "cases": results, "execution_device": args.device,
                 "cuda_max_allocation_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})


if __name__ == "__main__":
    main()
