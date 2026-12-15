"""Run frozen held-out temporal worlds with actual 0.5-second policy decisions."""

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
from hashlib import sha256
import importlib
import inspect
import json
import os
from pathlib import Path

import numpy as np

from qwen_cohort import digest, read, write_local
from world_motion_env_inputs import ACTIONS, OUTPUT
from world_motion_env_run import PUBLIC_STATE, frame_identity, run_arm
from world_motion_inputs import MANIFEST, WORLDS, normalize
from world_motion_physics_check import DT, source_controls, steer_from_heading
from world_motion_render import native_actor
from world_view_render import check_input, configure, restore_ego, start_environment

OUT = OUTPUT / "replan"
BINDING = OUT / "sample.json"
SALT = "motion-native-replan-held-out-fold4-v1"
PROTOCOLS = ("static", "history", "threshold", "random")
HISTORY_QUOTA = 4
SLOTS = (("kitti360", "near"), ("nuscenes", "middle"), ("pandaset", "far"), ("waymo", "near"))
DECISION_STEPS = 2
HORIZON_STEPS = 16


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def frozen_digest(row):
    return sha256(SALT.encode() + b"|" + canonical(row)).hexdigest()


def freeze():
    cases = read(MANIFEST)["cases"]
    chosen = []
    for dataset, gap in SLOTS:
        options = [
            row for row in cases if row["fold"] == 4 and row["group"].startswith(dataset + "/")
            and row["gap_kind"] == gap
        ]
        row = min(options, key=frozen_digest)
        chosen.append({"id": row["id"], "group": row["group"], "pair_id": row["pair_id"],
                       "dataset": dataset, "gap_kind": gap, "input_sha256": frozen_digest(row)})
    binding = {"schema": 1, "selection_salt": SALT, "fold": 4, "samples": chosen,
               "parent_input": str(MANIFEST), "parent_input_sha256": digest(MANIFEST),
               "clock_s": DT, "decision_interval_s": DT * DECISION_STEPS,
               "horizon_s": DT * HORIZON_STEPS, "protocols": list(PROTOCOLS), "worlds": list(WORLDS)}
    if BINDING.is_file():
        if read(BINDING) != binding:
            raise ValueError("Held-out native replan sample changed")
    else:
        write_local(BINDING, binding)
    return binding


def cases_for(requested):
    binding = freeze()
    choices = {row["id"]: row for row in read(MANIFEST)["cases"]}
    available = {row["id"] for row in binding["samples"]}
    if requested and not set(requested) <= available:
        raise ValueError("Requested case outside frozen held-out replan sample")
    result = []
    for sample in binding["samples"]:
        row = choices[sample["id"]]
        if sample["input_sha256"] != frozen_digest(row):
            raise ValueError("Held-out input changed")
        if not requested or sample["id"] in requested:
            result.append((row, normalize(row)))
    return result


def public_obs(state):
    return {key: deepcopy(state[key]) for key in PUBLIC_STATE}


def public_case(case, history, archive, front_intrinsics):
    """Return an observation-only policy object, without dataset or traffic identifiers."""
    return {"id": sha256((SALT + "|public-case|" + case["id"]).encode()).hexdigest(),
            "initial_time_s": float(history[-1]["timestamp_s"]), "clock_s": DT,
            "ego_history": deepcopy(archive),
            "front_intrinsics": {key: front_intrinsics[key] for key in ("W", "H", "cx", "cy", "fovx")}}


def public_world(case, world):
    return sha256((SALT + "|public-world|" + case["id"] + "|" + world).encode()).hexdigest()


def history_digest(history):
    serial = [{"timestamp_s": item["timestamp_s"], "ego": item["ego"],
               "rgb": frame_identity({"rgb": item["rgb"]})} for item in history]
    return sha256(canonical(serial)).hexdigest()


class InferenceCache:
    """In-memory raw-model cache. Policies include exact model, decode, seed, and input identity."""

    def __init__(self):
        self._entries = {}

    @staticmethod
    def key(model_identity, decode, seed, history, extra_model_inputs=None):
        if not model_identity:
            raise ValueError("Bind raw inference cache keys to model/checkpoint/runtime identity")
        return sha256(canonical({"model_identity": model_identity, "decode": decode, "seed": seed,
                                 "history": history_digest(history), "extra": extra_model_inputs})).hexdigest()

    def get_or_compute(self, key, compute):
        if len(key) != 64 or any(chr_ not in "0123456789abcdef" for chr_ in key):
            raise ValueError("Inference cache key must be a SHA-256 string")
        if key in self._entries:
            return deepcopy(self._entries[key]), True
        value = compute()
        self._entries[key] = deepcopy(value)
        return value, False


class ReplanController:
    """Convert a world-blind menu decision into two accepted native controls."""

    def __init__(self, policy, case, world, history, archive, front_intrinsics, protocol):
        self.policy = policy
        self.protocol = protocol
        self.decisions = []
        self.current_control = None
        self.private_history = history_digest(history)
        self.ego_history = deepcopy(archive)
        self.policy.reset(public_case(case, history, archive, front_intrinsics),
                          public_world(case, world), deepcopy(history))

    def __call__(self, step, rgb, ego):
        visible = public_obs(ego)
        if step == 0:
            if visible != self.ego_history[-1]:
                raise ValueError("Archived focal ego must match the actual environment")
        else:
            if visible["timestamp"] - self.ego_history[-1]["timestamp"] != DT:
                raise ValueError("The native ego history must be contiguous at 4 Hz")
            self.ego_history.append(visible)
        if step % DECISION_STEPS == 0:
            history = deepcopy(self.ego_history[-7:])
            if len(history) != 7:
                raise ValueError("Qwen replanning requires the recent seven 4 Hz states")
            visible = {**visible, "history_4hz": history}
            decision_idx = step // DECISION_STEPS
            decision = self.policy.decision(decision_idx, rgb, visible)
            action = decision["action"]
            action = "proceed" if action == "go" else action
            called = decision["history_called"]
            cache_hit = decision.get("cache_hit", False)
            if (action not in ACTIONS or not isinstance(called, (bool, np.bool_))
                    or not isinstance(cache_hit, (bool, np.bool_)) or cache_hit and not called
                    or self.protocol == "static" and called or self.protocol == "history" and not called):
                raise ValueError(f"Invalid callback decision for {self.protocol} at tick {decision_idx}")
            self.current_control = source_controls(visible["ego_velo"], DECISION_STEPS)[ACTIONS.index(action)]
            self.decisions.append({
                "decision": decision_idx, "relative_time_s": step * DT,
                "input_sha256": history_digest([{"timestamp_s": visible["timestamp"], "rgb": rgb, "ego": visible}]),
                "public_speed_mps": float(visible["ego_velo"]), "action": action, "history_called": bool(called),
                "cache_hit": bool(cache_hit), "pending_controls": self.current_control.tolist(),
                "policy_evidence": {key: decision[key] for key in (
                    "current_rgb_id", "qwen_input_hash", "default_advantage", "history_price", "final_advantage",
                    "quota_calls_used", "gate_seconds_actual", "total_seconds_actual") if key in decision},
            })
        return self.current_control[step % DECISION_STEPS].copy()


def archive_ego_history(case, start_steering=0.0):
    prefix = case["ego_states_prefix"]
    result = []
    steering = float(start_steering)
    for i, now in enumerate(prefix):
        if i and abs(now["ego_velo"]) > .15:
            steering = steer_from_heading(prefix[i - 1], now)
        result.append(public_obs({**now, "ego_steer": steering}))
    result[-1]["ego_steer"] = case["steering"]
    return result


def replay_history(env, case, world, archive):
    actor_id, = env.planner.stats
    output = []
    prefix = case["ego_states_prefix"]
    for step in case["exposure_steps"]:
        now = prefix[step]
        restore_ego(env, now, archive[step]["ego_steer"])
        native_actor(env, actor_id, case["actor_boxes_prefix"][world][step], case["actor_asset_mount_height"])
        info = check_input(env, now)
        rgb = env._get_obs()["rgb"]
        output.append({"timestamp_s": float(info["timestamp"]), "rgb": rgb, "ego": public_obs(info)})
    if len(output) != 4 or any(b["timestamp_s"] - a["timestamp_s"] != .5
                               for a, b in zip(output[:-1], output[1:], strict=True)):
        raise ValueError("Expected the exact four 2 Hz historical RGB observations")
    return output


def policy_factory(spec):
    module, factory = spec.split(":", 1)
    fn = getattr(importlib.import_module(module), factory)
    if not callable(fn):
        raise ValueError("Policy entry must be a callable factory")
    return fn, Path(inspect.getsourcefile(fn)).resolve()


def run_case(core, case, factory, factory_path, bundle, cache):
    scratch = OUT / "native-scenes" / case["id"]
    wrapper, setup, _ = start_environment(core, case, scratch)
    env = wrapper.unwrapped
    try:
        archive = archive_ego_history(case, env.kinematic["start_steer"])
        front_intrinsics = env.cam_params["CAM_FRONT"]["intrinsic"]
        histories = {world: replay_history(env, case, world, archive) for world in WORLDS}
        focal_images = [frame_identity({"rgb": history[-1]["rgb"]}) for history in histories.values()]
        if focal_images[0] != focal_images[1]:
            raise ValueError("Focal observation must match before policy intervention")
        arms = []
        for protocol in PROTOCOLS:
            model = factory(protocol=protocol, bundle_path=bundle)
            if callable(getattr(model, "bind_cache", None)):
                model.bind_cache(cache)
            for world in WORLDS:
                route = ReplanController(model, case, world, histories[world], archive, front_intrinsics, protocol)
                arm = run_arm(env, case, world, route, HORIZON_STEPS)
                if arm["init"]["rgb"] != frame_identity({"rgb": histories[world][-1]["rgb"]}):
                    raise ValueError("Focal observation changed between history and env.step")
                decision_count = len(route.decisions)
                if decision_count != (arm["actual_steps"] + DECISION_STEPS - 1) // DECISION_STEPS:
                    raise ValueError("Native decision cadence mismatch")
                history_calls = sum(row["history_called"] for row in route.decisions)
                if protocol in ("threshold", "random") and (
                    history_calls > HISTORY_QUOTA
                    or decision_count == HORIZON_STEPS // DECISION_STEPS and history_calls != HISTORY_QUOTA
                ):
                    raise ValueError("Observed budgeted policy violated its frozen four-call quota")
                xy = np.asarray([arm["init"]["ego_state"][:2], *[r["ego_state"][:2] for r in arm["steps"]]])
                arms.append({
                    **arm, "protocol": protocol, "decisions": route.decisions,
                    "input_history_sha256": route.private_history,
                    "history_calls": history_calls,
                    "cached_history_calls": sum(row["cache_hit"] for row in route.decisions),
                    "path_m": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                })
                print(f"{case['id']} {protocol}/{world}: native steps={arm['actual_steps']} "
                      f"history calls={arms[-1]['history_calls']}", flush=True)
                del route
            del model
        audit = {(row["protocol"], row["world"]): row["decisions"] for row in arms}
        if audit["static", "slow"][0]["action"] != audit["static", "fast"][0]["action"]:
            raise ValueError("Static policy received identical focal evidence and changed its action")
        if any(a["history_called"] != b["history_called"] for a, b in zip(
            audit["random", "slow"], audit["random", "fast"],
        )):
            raise ValueError("Paired random arms used different schedules in their shared window")
        return {"status": "native_env_steps_recorded", "case_id": case["id"],
                "binding_sha256": digest(BINDING), "group": case["group"], "fold": 4,
                "shared_focal_rgb": focal_images[0], "setup_seconds": setup, "arms": arms,
                "policy_factory_path": str(factory_path), "policy_factory_sha256": digest(factory_path),
                "policy_bundle_path": str(bundle), "policy_bundle_sha256": digest(bundle)}
    finally:
        wrapper.close()


def assemble():
    required = [row["id"] for row in read(BINDING)["samples"]]
    received, missing = [], []
    for case in required:
        path = OUT / "cases" / case / "NATIVE-REPLAN.json"
        if not path.is_file():
            missing.append(case)
            continue
        receipt = read(path)
        if receipt["case_id"] != case or receipt["binding_sha256"] != digest(BINDING):
            raise ValueError("Held-out replan receipts changed identity")
        expected = {(p, w) for p in PROTOCOLS for w in WORLDS}
        if receipt["status"] != "native_env_steps_recorded" or len(receipt["arms"]) != len(expected) or {
            (a["protocol"], a["world"]) for a in receipt["arms"]
        } != expected:
            raise ValueError("Held-out replan receipt is incomplete")
        received.append((case, receipt, path))
    policies = {(row[1]["policy_factory_sha256"], row[1]["policy_bundle_sha256"]) for row in received}
    if len(policies) > 1:
        raise ValueError("Held-out replan receipts mixed policy versions")
    arms = [a for _, receipt, _ in received for a in receipt["arms"]]
    outcomes = {}
    for protocol in PROTOCOLS:
        chosen = [a for a in arms if a["protocol"] == protocol]
        outcomes[protocol] = {"native_episodes": len(chosen), "native_steps": sum(a["actual_steps"] for a in chosen),
                              "executed_decisions": sum(len(a["decisions"]) for a in chosen),
                              "history_calls": sum(a["history_calls"] for a in chosen),
                              "cached_history_calls": sum(a["cached_history_calls"] for a in chosen),
                              "stop_conditions": dict(Counter(reason for a in chosen for reason in a["stop_conditions"])),
                              "total_path_m": sum(a["path_m"] for a in chosen)}
    factory_sha, bundle_sha = next(iter(policies), (None, None))
    summary = {"status": "accepted" if not missing else "incomplete", "missing_cases": missing,
               "expected_cases": len(required), "recorded_cases": len(received), "policy_outcomes": outcomes,
               "policy_factory_sha256": factory_sha, "policy_bundle_sha256": bundle_sha,
               "receipts": {name: {"path": str(path), "sha256": digest(path)} for name, _, path in received}}
    write_local(OUT / "acceptance.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run", "assemble"))
    parser.add_argument("--factory", default="motion_runtime_policy:MotionRuntimePolicy")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    roster = cases_for(args.cases)
    if args.stage == "plan":
        print(f"{len(roster)} held-out cases; {len(roster) * 8} native arms; IDs:",
              " ".join(case["id"] for _, case in roster))
        return
    if args.stage == "assemble":
        print(assemble())
        return
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Bind the explicitly assigned device before running native replanning")
    if args.bundle is None or not args.bundle.is_file():
        raise ValueError("Pass the frozen policy bundle with --bundle")
    import qwen_hugsim as core

    configure(core, 0, "world-motion-env-replan")
    factory, source = policy_factory(args.factory)
    cache = InferenceCache()
    for _, case in roster:
        path = OUT / "cases" / case["id"] / "NATIVE-REPLAN.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                previous = read(path)
                if (previous["binding_sha256"] != digest(BINDING)
                        or previous["policy_factory_sha256"] != digest(source)
                        or previous["policy_bundle_sha256"] != digest(args.bundle)):
                    raise ValueError(f"Existing native policy receipt has a different binding: {path}")
            else:
                write_local(path, run_case(core, case, factory, source, args.bundle, cache))
    assemble()


if __name__ == "__main__":
    main()
