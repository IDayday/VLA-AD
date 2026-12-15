"""Audit Bosch SMART on real NuPlan recordings with a fixed native five-tick refresh."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
from typing import NamedTuple
from unittest.mock import patch

from official import ROOT, install_overlay, load_model

EXECUTED_SOURCE_SHA256 = sha256(Path(__file__).read_bytes()).hexdigest()
install_overlay()

import numpy as np
import torch
from engine_nuplan import (CONTROLS, Window, comparable_pose, label, references, rollout, route_metrics,
                           tracking_controller, vector_contacts, write_atomic)
from nuplan.planning.simulation.observation.smart_agents import SMARTAgents


TICK_BLOCK = 5
MODELED_SEED = 20261201
COMPARE_MODE = ("keep", "brake")


def update_digest(h, value):
    if torch.is_tensor(value):
        array = value.detach().cpu().contiguous().numpy()
        h.update(f"tensor/{array.dtype}/{array.shape}".encode())
        h.update(array.tobytes())
    elif isinstance(value, np.ndarray):
        h.update(f"array/{value.dtype}/{value.shape}".encode())
        h.update(value.tobytes())
    elif isinstance(value, dict):
        h.update(f"dict/{len(value)}".encode())
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            update_digest(h, k)
            update_digest(h, v)
    elif isinstance(value, (list, tuple)):
        h.update(f"sequence/{len(value)}".encode())
        for row in value:
            update_digest(h, row)
    else:
        data = str(value).encode()
        h.update(f"scalar/{type(value).__name__}/{len(data)}".encode())
        h.update(data)


def digest(value):
    h = sha256()
    update_digest(h, value)
    return h.hexdigest()


def block_seed(token, draw, index):
    return int.from_bytes(sha256(f"smart/reactive/{token}/{draw}/{index}".encode()).digest()[:8], "little")


class FirstBlock(NamedTuple):
    feature_sha256: str
    seed: int
    predictions: dict
    actors: tuple
    predict_mask: np.ndarray | None
    effective_input: dict


def record_native_input(network, data):
    """Fingerprint the post-tokenizer fields read by the first autoregressive advance."""
    decoder = network.encoder.agent_encoder
    stop = (network.num_historical_steps - 1) // decoder.shift
    a = data["agent"]
    return {
        "track_ids": digest(a["id"]),
        "token_index": digest(a["token_idx"]),
        "token_pose_history_xy": digest(a["token_pos"][:, :stop]),
        "token_pose_history_heading": digest(a["token_heading"][:, :stop]),
        "token_pose_future_shape": list(a["token_pos"].shape[1:]),
        "category_type_and_shape": digest((a["category"], a["type"], a["shape"][:, network.num_historical_steps-1])),
        "current_validity": digest(a["valid_mask"][:, network.num_historical_steps-1]),
        "history_token_validity": digest(a["agent_valid_mask"][:, :stop]),
        "batch": digest((a["batch"], data["pt_token"]["batch"], data.num_graphs)),
        "predict_mask_first_five": digest(a["predict_mask"][:, :TICK_BLOCK]) if "predict_mask" in a else None,
        "map_tokens": digest(dict(data["pt_token"])),
        "map_light_and_topology": digest((data["map_polygon"]["light_type"],
                                         data[("pt_token", "to", "map_polygon")]["edge_index"])),
    }


def run_audited_forward(network, data, infer, short, audit):
    import smart.modules.map_decoder as map_module

    audit.update(record_native_input(network, data))
    decoder = network.encoder.agent_encoder

    def record_first(name, original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            if name not in audit:
                audit[name] = digest(result)
            return result
        return wrapped

    full = data["agent"]["position"]
    try:
        if short:
            # Bosch consumes one five-tick token, but upstream infers 16 by default.
            # Only this decoder's placeholder horizon is shortened; all other fields are kept.
            data["agent"]["position"] = full[:, :network.num_historical_steps + TICK_BLOCK]
        with ExitStack() as status:
            for name in ("build_temporal_edge", "build_interaction_edge", "build_map2agent_edge"):
                status.enter_context(patch.object(decoder, name, record_first(name, getattr(decoder, name))))
            status.enter_context(patch.object(map_module, "radius_graph", record_first("map_edges", map_module.radius_graph)))
            status.enter_context(patch.object(network.encoder.map_encoder, "forward",
                record_first("encoded_map_outputs", network.encoder.map_encoder.forward)))
            return infer(data)
    finally:
        data["agent"]["position"] = full


def cpu_neighbor_search_for_accelerator():
    """Reuse the verified CPU neighbor lookup when this image has no device PyG wheel."""
    import smart.modules.agent_decoder as agent_module
    import smart.modules.map_decoder as map_module

    def dispatch(original):
        def wrapped(*args, **kwargs):
            x = args[0] if args else kwargs["x"]
            if not x.is_cuda:
                return original(*args, **kwargs)
            positional = [arg.cpu() if torch.is_tensor(arg) else arg for arg in args]
            named = {key: val.cpu() if torch.is_tensor(val) else val for key, val in kwargs.items()}
            return original(*positional, **named).to(x.device)
        return wrapped

    agent_module.radius = dispatch(agent_module.radius)
    agent_module.radius_graph = dispatch(agent_module.radius_graph)
    map_module.radius_graph = dispatch(map_module.radius_graph)


class AuditSMART(SMARTAgents):
    def __init__(self, model, scenario, token, draw, initial=None, one_token=False,
                 shared_input_cache=None, skip_cached_features=False):
        super().__init__(model, scenario)
        if self._FRAMES_PER_INFER != TICK_BLOCK:
            raise ValueError("Pinned Bosch SMART refresh schedule changed")
        self.source_token = token
        self.draw = draw
        self.initial = initial
        self.one_token = one_token
        self.shared_input_cache = shared_input_cache
        self.skip_cached_features = skip_cached_features
        self.initial_produced = None
        self.blocks = []
        self.feature_seconds = []
        self.fresh_feature_calls = 0
        self.raw_feature_builder = self._model_loader.build_features
        self._model_loader.build_features = self.measure_features

    def measure_features(self, current_input, initialization):
        if self.skip_cached_features and self._cached_preds is not None and (
                self._frame_ctr + 1 - self._cache_start < TICK_BLOCK):
            self.feature_seconds.append(0.0)
            return None
        start = perf_counter()
        features = self.raw_feature_builder(current_input, initialization)
        self.feature_seconds.append(perf_counter() - start)
        self.fresh_feature_calls += 1
        return features

    def _run_smart_inference(self, features):
        idx = len(self.blocks)
        seed = block_seed(self.source_token, self.draw, idx)
        signature = digest(features["smart_input"].data.to_dict())
        start = perf_counter()
        reused = self.initial is not None and idx == 0
        reused_effective = False
        effective = {}
        if reused:
            cache = self.initial
            if (cache.feature_sha256, cache.seed) != (signature, seed):
                raise ValueError("First block cannot be reused with a different input or random seed")
            self._id_list = list(cache.actors)
            self._pred_mask_prepared = cache.predict_mask.copy() if cache.predict_mask is not None else None
            prediction = {key: tensor.clone() for key, tensor in cache.predictions.items()}
            effective = dict(cache.effective_input)
        else:
            network = self._model_loader._model.smart
            device = next(network.parameters()).device
            rng_devices = [device.index or 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(seed)
                orig = network.inference

                def audited(data):
                    nonlocal reused_effective
                    if self.shared_input_cache is None:
                        return run_audited_forward(network, data, orig, self.one_token, effective)
                    pre = record_native_input(network, data)
                    stream = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.random.get_rng_state()
                    signature = digest((pre, seed, stream))
                    prior = self.shared_input_cache.get(signature)
                    if prior is not None:
                        reused_effective = True
                        effective.update(prior["consumed_input"])
                        return {key: val.clone() for key, val in prior["consumed_predictions"].items()}
                    result = run_audited_forward(network, data, orig, self.one_token, effective)
                    self.shared_input_cache[signature] = {"consumed_input": dict(effective),
                        "consumed_predictions": {key: result[key][:, :TICK_BLOCK].detach().clone()
                                                 for key in ("pred_traj", "pred_head")}}
                    return result

                with patch.object(network, "inference", audited):
                    prediction = super()._run_smart_inference(features)
        consumed = {name: prediction[name][:, :TICK_BLOCK].detach().clone() for name in ("pred_traj", "pred_head")}
        if any(not torch.isfinite(value).all() for value in consumed.values()):
            raise ValueError("Nonfinite values in SMART's actual five-frame output")
        if idx == 0:
            mask = self._pred_mask_prepared
            self.initial_produced = FirstBlock(signature, seed, consumed, tuple(self._id_list),
                None if mask is None else mask[:, :TICK_BLOCK].copy(), effective)
        self.blocks.append({"block": idx, "frame_ctr_in_observer": self._frame_ctr, "seed": seed,
                            "feature_sha256": signature, "consumed_prediction_sha256": digest(consumed),
                            "effective": effective, "effective_input_sha256": digest(effective),
                            "prediction_steps_computed": int(prediction["pred_traj"].shape[1]),
                            "actor_count": len(self._id_list), "actor_index_sha256": digest(self._id_list),
                            "reused_only_first_five": reused, "reused_effective_input": reused_effective,
                            "elapsed_s": perf_counter() - start})
        return prediction


def traced_geometry(history):
    rows = []
    for state in history.data:
        actors = {}
        for obj in state.observation.tracked_objects:
            v = getattr(obj, "velocity", None)
            actors[obj.track_token] = [obj.center.x, obj.center.y, obj.center.heading,
                                       obj.box.length, obj.box.width,
                                       float(v.x) if v is not None else None,
                                       float(v.y) if v is not None else None]
        rows.append({"time_us": state.iteration.time_us, "ego": comparable_pose(state.ego_state), "actors": actors})
    return rows


def run_arm(model, case, window, plan, draw, initial=None, one_token=False,
            shared_input_cache=None, skip_cached_features=False):
    start = perf_counter()
    obs = AuditSMART(model, window, case["token"], draw, initial=initial, one_token=one_token,
                    shared_input_cache=shared_input_cache, skip_cached_features=skip_cached_features)
    history = rollout(window, tracking_controller(window), obs, plan)
    elapsed = perf_counter() - start
    ticks = len(history) - 1
    # Simulation writes the final history sample and skips the subsequent propagation.
    expected = list(range(1, ticks + 1, TICK_BLOCK))
    if [r["frame_ctr_in_observer"] for r in obs.blocks] != expected or len(obs.feature_seconds) != ticks:
        raise ValueError(f"SMART received a different simulator clock: {ticks}, {len(obs.feature_seconds)}, {obs.blocks}")
    trace = traced_geometry(history)
    contacts = vector_contacts([step.ego_state for step in history.data],
                               [step.observation.tracked_objects for step in history.data],
                               case["leader"], exact_devkit=True)
    route = route_metrics(window, [step.ego_state for step in history.data])
    info = {"draw": draw, "one_token_horizon": one_token, "seconds": elapsed, "time_in_features_s": sum(obs.feature_seconds),
            "time_in_smart_blocks_s": sum(b["elapsed_s"] for b in obs.blocks),
            "fresh_model_calls": sum(not (b["reused_only_first_five"] or b["reused_effective_input"]) for b in obs.blocks),
            "fresh_feature_calls": obs.fresh_feature_calls,
            "steps": ticks, "number_of_vehicle_tracks": len(trace[-1]["actors"]),
            "history_sha256": digest(trace), "executed_ego_pose_sha256": digest([r["ego"] for r in trace]),
            "reference_pose_sha256": digest([comparable_pose(s) for s in plan.get_sampled_trajectory()]),
            "raw_camera_bytes": None, "hits": contacts, "route": route,
            "binary_vehicle_safe_and_progress": label(contacts, route), "blocks": obs.blocks, "trace": trace}
    return info, obs.initial_produced


def actor_changes(first, second):
    first_change = None
    max_delta = 0.0
    changes = {}
    mismatched = []
    for i, (a, b) in enumerate(zip(first["trace"], second["trace"], strict=True)):
        if a["time_us"] != b["time_us"]:
            raise ValueError("Comparing different physics clocks")
        initial_ids = set(a["actors"]) & set(b["actors"])
        # Initial logged history can contain actor categories outside SMART's advancing set.
        missing = set(a["actors"]) ^ set(b["actors"])
        if missing:
            mismatched.append([i, sorted(missing)])
        for actor in initial_ids:
            dx = a["actors"][actor][0] - b["actors"][actor][0]
            dy = a["actors"][actor][1] - b["actors"][actor][1]
            distance = math.hypot(dx, dy)
            if distance > 1e-8:
                changes.setdefault(actor, i)
                first_change = i if first_change is None else min(first_change, i)
                max_delta = max(max_delta, distance)
    return {"first_actor_change_index": first_change, "max_displacement_m": max_delta,
            "actors_first_changed_at": changes, "actor_presence_changes": mismatched}


def solve(model, case, seconds, draw, names, repeat, one_token_check, native=None, camera_inputs=None,
          fast=False, effective_check=False):
    window = Window(case, seconds)
    if native is None:
        selected = [r for r in CONTROLS if r[0] in names]
        population = references(window, seconds, selected)
    else:
        rows = [row for row in native["actions"] if str(row["candidate_index"]) in names]
        if len(rows) != 2:
            raise ValueError(f"Two chosen native actions not found in {case['token']}")
        population = references(window, seconds, [], submitted=rows)
    a, b = names
    timing = {}
    cache = {} if effective_check else None
    timing[a], first_block = run_arm(model, case, window, population[a], draw, one_token=fast,
                                      shared_input_cache=cache, skip_cached_features=fast)
    print(f"SMART {case['token']} arm={a} wall_s={timing[a]['seconds']:.3f}", flush=True)
    timing[b], _ = run_arm(model, case, window, population[b], draw, one_token=fast, skip_cached_features=fast)
    print(f"SMART {case['token']} arm={b} wall_s={timing[b]['seconds']:.3f}", flush=True)
    timing[f"{b}_shared_first"], _ = run_arm(model, case, window, population[b], draw, first_block,
                                             one_token=fast, skip_cached_features=fast)
    if effective_check:
        timing[f"{b}_shared_effective"], _ = run_arm(model, case, window, population[b], draw, one_token=fast,
            shared_input_cache=cache, skip_cached_features=fast)
    if one_token_check:
        timing[f"{b}_one_token"], _ = run_arm(model, case, window, population[b], draw, one_token=True)
    if repeat:
        timing[f"{b}_same_seed_repeat"], _ = run_arm(model, case, window, population[b], draw)
        timing[f"{b}_independent_seed"], _ = run_arm(model, case, window, population[b], draw + 1)
    if camera_inputs is not None:
        if native is None or (native["token"], camera_inputs["token"]) != (case["token"], case["token"]):
            raise ValueError(f"Unrelated native source or raw image binding {case['token']}")
        media = {key: [row["sha256"] for row in val] for key, val in camera_inputs["images"].items()}
        for row in timing.values():
            row["raw_camera_bytes"] = media
            row["raw_camera_pose_sha256"] = digest(camera_inputs["ego"]["history"])
            row["qwen_processed_input_sha256"] = native["processed_input_sha256"]
    initial_a = timing[a]["blocks"][0]
    initial_b = timing[b]["blocks"][0]
    compared_fields = ("seed", "feature_sha256", "actor_index_sha256",
                       "effective_input_sha256", "consumed_prediction_sha256")
    first_field_match = {key: initial_a[key] == initial_b[key] for key in compared_fields}
    first_features_equal = all(first_field_match.values())
    cached_replay_equal = timing[b]["history_sha256"] == timing[f"{b}_shared_first"]["history_sha256"]
    cheap_replay_equal = (timing[b]["history_sha256"] == timing[f"{b}_one_token"]["history_sha256"]
                          if one_token_check else None)
    repeated_replay_equal = not repeat or timing[b]["history_sha256"] == timing[f"{b}_same_seed_repeat"]["history_sha256"]
    changes = actor_changes(timing[a], timing[b])
    early_change = bool(changes["first_actor_change_index"] is not None
                        and changes["first_actor_change_index"] <= TICK_BLOCK)
    parity = bool(first_features_equal and cached_replay_equal and repeated_replay_equal and not early_change)
    effective_equal = (timing[b]["history_sha256"] == timing[f"{b}_shared_effective"]["history_sha256"]
                       if effective_check else None)
    parity &= effective_equal is not False
    post_sync = [{"block": x["block"], "same_seed": x["seed"] == y["seed"],
                  "same_feature": x["feature_sha256"] == y["feature_sha256"],
                  "same_token_id": x["effective"]["token_index"] == y["effective"]["token_index"],
                  "same_effective_input": x["effective_input_sha256"] == y["effective_input_sha256"],
                  "same_actor_index": x["actor_index_sha256"] == y["actor_index_sha256"],
                  "same_actual_prediction": x["consumed_prediction_sha256"] == y["consumed_prediction_sha256"]}
                 for x, y in zip(timing[a]["blocks"], timing[b]["blocks"], strict=True)]
    return {"token": case["token"], "recording": case["recording"], "seconds": seconds,
            "verified_identical_first_features_and_predictions": first_features_equal,
            "first_block_fields_equal": first_field_match, "passed_same_run_exact_contract": parity,
            "earliest_window_actor_change": early_change,
            "verified_first_block_cache_output_equivalence": cached_replay_equal,
            "cache_geometry_delta": actor_changes(timing[b], timing[f"{b}_shared_first"]),
            "verified_early_stop_geometry_equivalence": cheap_replay_equal,
            "verified_effective_key_cache_geometry_equivalence": effective_equal,
            "verified_same_seed_replay_equivalence": repeated_replay_equal if repeat else None, "same_draw_changes": changes,
            "different_draw_changes": actor_changes(timing[b], timing[f"{b}_independent_seed"]) if repeat else None,
            "same_vehicle_collision_bit_across_ego_branches": bool(not any(timing[a]["hits"].values())) ==
                                                           bool(not any(timing[b]["hits"].values())),
            "common_randomness_block_comparison": post_sync, "arms": timing}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seconds", type=float, default=2.0)
    cli.add_argument("--seed", type=int, default=MODELED_SEED)
    cli.add_argument("--limit", type=int, default=2)
    cli.add_argument("--repeat", action="store_true")
    cli.add_argument("--one-token-check", action="store_true")
    cli.add_argument("--actions", nargs=2, default=COMPARE_MODE)
    cli.add_argument("--native-predictions", type=Path)
    cli.add_argument("--native-camera-manifest", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--deterministic", action="store_true")
    cli.add_argument("--fast-base", action="store_true")
    cli.add_argument("--effective-cache-check", action="store_true")
    args = cli.parse_args()
    actual_device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != actual_device or (actual_device == "cuda" and torch.cuda.device_count() != 1):
        cli.error(f"Expected requested single execution device, found {actual_device}")
    if (ROOT / "results/smart") not in args.output.resolve().parents:
        cli.error("Output must stay within results/smart")
    cases = json.loads(args.manifest.read_text())["scenarios"][:args.limit]
    if not cases or len({c["recording"] for c in cases}) != len(cases) or len(set(args.actions)) != 2:
        cli.error("Unique actions and at least one separate real DB recording required")
    if args.native_predictions is None and not set(args.actions) <= {r[0] for r in CONTROLS}:
        cli.error("Unknown fixed action in --actions")
    if (args.native_predictions is None) != (args.native_camera_manifest is None):
        cli.error("A native candidate menu needs its verified camera manifest")
    source_imgs = ({row["token"]: row for row in json.loads(args.native_camera_manifest.read_text())["cases"]}
                   if args.native_camera_manifest is not None else {})
    args.output.mkdir(parents=True, exist_ok=True)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    model, binding = load_model(traffic_wrapper=True)
    if actual_device == "cuda":
        cpu_neighbor_search_for_accelerator()
    write_atomic(args.output / "binding.json", {**binding,
        "manifest": str(args.manifest), "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "code_sha256": EXECUTED_SOURCE_SHA256,
        "actions": args.actions, "seed": args.seed, "seconds": args.seconds, "repeat": args.repeat,
        "one_token_check": args.one_token_check,
        "rollout_model_device": actual_device, "neighbor_search_device": "cpu",
        "deterministic_algorithms": args.deterministic,
        "fast_base": args.fast_base, "effective_cache_check": args.effective_cache_check,
        "camera_manifest_sha256": (sha256(args.native_camera_manifest.read_bytes()).hexdigest()
                                   if args.native_camera_manifest is not None else None),
        "models_only_initial_vehicles": True, "used_official_refresh_ticks": TICK_BLOCK,
        "sources": [c["token"] for c in cases]})
    summary = []
    for case in cases:
        started = perf_counter()
        native_path = args.native_predictions / f"{case['token']}.json" if args.native_predictions is not None else None
        native_row = json.loads(native_path.read_bytes()) if native_path is not None else None
        if native_row and native_row["manifest_sha256"] != sha256(args.native_camera_manifest.read_bytes()).hexdigest():
            raise ValueError("Native prediction does not use the given camera manifest")
        result = solve(model, case, args.seconds, args.seed, args.actions, args.repeat, args.one_token_check,
                       native=native_row, camera_inputs=source_imgs.get(case["token"]), fast=args.fast_base,
                       effective_check=args.effective_cache_check)
        if native_path is not None:
            result["native_prediction_sha256"] = sha256(native_path.read_bytes()).hexdigest()
        write_atomic(args.output / f"{case['token']}.json", result)
        row = {key: value for key, value in result.items() if key != "arms"}
        row["arms"] = {key: {k: v for k, v in value.items() if k != "trace"} for key, value in result["arms"].items()}
        summary.append(row)
        print(f"SMART {case['token']} seconds={perf_counter() - started:.3f}, "
              f"first_change={result['same_draw_changes']['first_actor_change_index']} "
              f"exact_contract={result['passed_same_run_exact_contract']}", flush=True)
    accepted = all(row["passed_same_run_exact_contract"] for row in summary)
    write_atomic(args.output / ("ACCEPTED.json" if accepted else "REJECTED.json"),
                 {"cases": len(summary), "paired_results": summary})
    if not accepted:
        raise ValueError("At least one SMART branch failed the exact reuse audit. The traces are preserved.")


if __name__ == "__main__":
    main()
