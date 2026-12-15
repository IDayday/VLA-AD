"""Run isolated, instrumented HUGSIM episodes with the upstream physical loop."""

import argparse
import fcntl
from hashlib import sha256
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import monotonic
import traceback
from unittest.mock import patch

from qwen_cohort import BATCH1, PILOT, QWEN, digest, read, write_local
from qwen_hugsim_protocol import MANIFEST, PREFIX, WINDOW, schedule

BASELINE = QWEN.parent / "Alpamayo/1121-first-baselines"
INTEGRATION = QWEN / "1125-qwen_drive_integration"
SIM_CODE = BASELINE / "code/hugsim"
RUNTIME = PILOT / "env/hugsim/runtime"
ROOT = PILOT / "results/qwen-hugsim-forks"
sys.path.insert(0, str(SIM_CODE))
import simulator

CAMERAS = {"camera_front_wide_120fov": "CAM_FRONT", "camera_cross_left_120fov": "CAM_FRONT_LEFT",
           "camera_cross_right_120fov": "CAM_FRONT_RIGHT"}
NATIVE_ARM = {"kind": "native", "arm_id": "native-il"}


def configure():
    import torch
    from nav_endpoint import install

    if not (torch.version.cuda or "").startswith("12."):
        raise RuntimeError(f"The isolated HUGSIM renderer expects SDK 2.0; CUDA ABI is {torch.version.cuda}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Bind exactly one DSW device for HUGSIM")
    if not (RUNTIME / "map_cache/nusc_trainval").is_dir() or (RUNTIME / "map_cache").is_symlink():
        raise FileNotFoundError("Stage the project-local writable nuScenes map cache first")
    native = RUNTIME / "native"
    native.mkdir(parents=True, exist_ok=True)
    sdk = INTEGRATION / "work"
    links = {RUNTIME / "deps": BASELINE / "work/hugsim/runtime/deps",
             native / "gsplat": sdk / "hugsim-sdk20/native/gsplat",
             native / "simple_knn": sdk / "hugsim-sdk20/native/simple_knn",
             native / "tinycudann": sdk / "alpasim-sdk20/native/tinycudann",
             native / "tinycudann_bindings": sdk / "alpasim-sdk20/native/tinycudann_bindings"}
    for link, source in links.items():
        if not source.is_dir():
            raise FileNotFoundError(source)
        if not link.exists():
            link.symlink_to(source, target_is_directory=True)
        if link.resolve() != source.resolve():
            raise ValueError(f"Wrong renderer dependency: {link}")
    simulator.RUNTIME = RUNTIME
    simulator.simulator_environment(PILOT / "tmp/hugsim/simulator")
    simulator.CAMERAS = CAMERAS
    simulator.CAMERAS_BY_MODEL = {"qwen-fork": tuple(CAMERAS)}
    simulator.policy_rgb = lambda obs, info, model: {camera: obs["rgb"][camera] for camera in CAMERAS.values()}
    install()


def array_digest(value):
    import numpy as np

    array = np.ascontiguousarray(value)
    return {"shape": list(array.shape), "dtype": str(array.dtype), "sha256": sha256(array).hexdigest()}


class Actor(simulator.Actor):
    def __init__(self, mode, log):
        parent, child = socket.socketpair()
        self.pipe = Connection(parent.detach())
        command = ["bash", str(PILOT / "src/qwen_run.sh"), str(PILOT / "src/qwen_hugsim_actor.py"),
                   mode, str(child.fileno())]
        try:
            with child, log.open("x") as output:
                self.worker = subprocess.Popen(command, pass_fds=(child.fileno(),),
                                               stdout=output, stderr=subprocess.STDOUT)
            self.device = self.receive("READY", 420)
        except BaseException:
            self.close()
            raise

    def bind(self, case, arm):
        self.case, self.arm = case, arm
        self.index = 0
        self.pending = None

    def request(self, expected, *args):
        if expected == "BEGIN":
            if args != (self.case["seed"],):
                raise ValueError("The simulator started the wrong session")
            return super().request(expected, self.case, self.arm)
        if expected != "STEP":
            return super().request(expected, *args)
        if self.pending is not None:
            raise RuntimeError("The simulator did not consume the preceding control request")
        rgb, info = args
        camera_sha = {name: array_digest(value) for name, value in rgb.items()}
        reply = super().request(expected, *args)
        evidence = reply["evidence"]
        expected_schedule = schedule(self.case, self.arm, self.index)
        actual = evidence["phase"], evidence["head"], evidence["action_seed"]
        if (actual != expected_schedule or evidence["step"] != self.index
                or evidence["request_sequence"] != reply["inference_seed"]):
            raise ValueError("The action head/seed differed from the frozen schedule")
        self.pending = {**evidence, "camera": camera_sha, "milliseconds": reply["milliseconds"]}
        self.index += 1
        return reply


def state(info):
    import numpy as np

    return {"ego_box": list(map(float, info["ego_box"])), "traffic": array_digest(np.asarray(info["obj_boxes"], dtype=float)),
            "timestamp": float(info["timestamp"]), "speed_m_s": float(info["ego_velo"]),
            "steering": float(info["ego_steer"]), "previous_acceleration": float(info["accelerate"]),
            "previous_steering_rate": float(info["steer_rate"]), "navigation": int(info["command"]),
            "collision": bool(info["collision"]) if "collision" in info else None,
            "route_completion": float(info["rc"]) if "rc" in info else None}


class InstrumentedEnvironment:
    def __init__(self, environment, actor, trace):
        self.environment, self.actor, self.trace = environment, actor, trace
        self.distance = 0.0
        self.current = None

    def reset(self, *args, **kwargs):
        result = self.environment.reset(*args, **kwargs)
        self.current = state(result[1])
        return result

    def step(self, actions):
        import numpy as np

        request = self.actor.pending
        controls = dict(self.actor.control)
        if request is None or controls["plan"] != request["control_plan_right_forward"]:
            raise ValueError("The controller plan is different from the actor submission")
        if any(float(actions[name]) != controls[name] for name in ("acc", "steer_rate")):
            raise ValueError("The physical step received different controls from the controller output")
        result = self.environment.step(actions)
        _, reward, terminated, truncated, info = result
        next_state = state(info)
        if (next_state["previous_acceleration"], next_state["previous_steering_rate"]) != (controls["acc"], controls["steer_rate"]):
            raise ValueError("The physical step applied different controls")
        previous_xy = np.asarray(self.current["ego_box"][:2])
        after_xy = np.asarray(next_state["ego_box"][:2])
        distance = float(np.linalg.norm(after_xy - previous_xy))
        self.distance += distance
        row = {**request, "controller_input": controls, "ego_before": self.current, "ego_after": next_state,
               "travel_m": distance, "total_travel_m": self.distance, "reward": float(reward),
               "terminated": bool(terminated), "truncated": bool(truncated)}
        self.trace.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self.trace.flush()
        self.actor.pending = None
        self.current = next_state
        return result

    def close(self):
        return self.environment.close()


def run_episode(actor, case, arm, directory):
    import gymnasium
    import hg_controller_diagnosis as diagnosis
    import numpy as np

    actor.bind(case, arm)
    make = gymnasium.make
    control = diagnosis.corrected_control

    def corrected_control(plan, info):
        acceleration, rate = control(plan, info)
        actor.control = {"plan": np.asarray(plan).tolist(), "acc": float(acceleration), "steer_rate": float(rate)}
        return acceleration, rate

    trace_path = directory / "fork-steps.jsonl"
    with trace_path.open("x", encoding="utf-8") as trace:
        def observed_make(*args, **kwargs):
            return InstrumentedEnvironment(make(*args, **kwargs), actor, trace)

        with patch.object(gymnasium, "make", observed_make), patch.object(diagnosis, "corrected_control", corrected_control):
            upstream = simulator.run_episode(actor, case, directory)
        actor.request("END")
    rows = trace_rows(trace_path)
    if len(rows) != upstream["frames"] or actor.index != upstream["frames"] or not rows:
        raise ValueError("Incomplete physical decision evidence")
    return {"case": case, "arm": arm, "episode_path": str(directory), "steps": len(rows),
            "prefix_terminates": len(rows) <= PREFIX, "completed_window": len(rows) >= PREFIX + WINDOW,
            "simulator_seed": upstream["simulator_seed"], "raw_official_scores": upstream["raw_official_scores"],
            "terminal": upstream["terminal"], "seconds": upstream["episode_seconds"],
            "travel_m": rows[-1]["total_travel_m"], "trace_sha256": digest(trace_path),
            "official_sha256": upstream["official_metrics_sha256"], "simulator_data_sha256": upstream["data_sha256"],
            "actor_seed_field": "fork-steps.jsonl/action_seed; the upstream inference_seed field is a request counter"}


def trace_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def compare_prefix(left, right):
    import numpy as np

    a, b = (trace_rows(Path(value["episode_path"]) / "fork-steps.jsonl") for value in (left, right))
    count = min(PREFIX, len(a), len(b))
    comparisons = []
    for before, after in zip(a[:count], b[:count], strict=True):
        comparable = {"camera_exact": before["camera"] == after["camera"],
                      "processed_input_exact": before["processed_input_sha256"] == after["processed_input_sha256"],
                      "noise_exact": before["turn"]["expert_noise_sha256"] == after["turn"]["expert_noise_sha256"],
                      "seed_exact": before["action_seed"] == after["action_seed"],
                      "state_exact": all(before[key] == after[key] for key in ("ego_before", "ego_after"))}
        numeric = {"native_max_abs_delta": float(np.max(np.abs(np.asarray(before["native_trajectory"]) - after["native_trajectory"]))),
                   "submitted_max_abs_delta": float(np.max(np.abs(np.asarray(before["control_plan_right_forward"]) - after["control_plan_right_forward"]))),
                   "ego_max_abs_delta": max(float(np.max(np.abs(np.asarray(before[key]["ego_box"]) - after[key]["ego_box"])))
                                              for key in ("ego_before", "ego_after")),
                   "acc_delta": abs(before["controller_input"]["acc"] - after["controller_input"]["acc"]),
                   "steer_rate_delta": abs(before["controller_input"]["steer_rate"] - after["controller_input"]["steer_rate"])}
        comparisons.append({"step": before["step"], "exact": comparable, "absolute_deltas": numeric})
    matches = all(all(row["exact"].values()) and max(row["absolute_deltas"].values()) <= 1e-6 for row in comparisons)
    early = count < PREFIX
    if early:
        matches = matches and len(a) == len(b) and left["terminal"] == right["terminal"]
    return {"passed": bool(matches and count and left["simulator_seed"] == right["simulator_seed"]),
            "compared_prefix_steps": count, "early_termination": early, "comparisons": comparisons}


def roll(actor, case, arm):
    output = ROOT / "episodes" / case["scenario_id"] / arm["arm_id"]
    accepted = output / "ACCEPTED.json"
    if accepted.is_file():
        result = read(accepted)
        if result["case"] != case or result["arm"] != arm or digest(Path(result["episode_path"]) / "fork-steps.jsonl") != result["trace_sha256"]:
            raise ValueError(f"Accepted HUGSIM receipt changed at {output}")
        return result
    trials = len(list(output.glob("attempt-*")))
    directory = output / f"attempt-{trials:02d}"
    directory.mkdir(parents=True)
    started = monotonic()
    print(f"started {case['scenario_id']} {arm['arm_id']}", flush=True)
    try:
        result = run_episode(actor, case, arm, directory)
    except Exception as exc:
        write_local(directory / "ERROR.json", {"type": type(exc).__name__, "message": str(exc),
                    "traceback": traceback.format_exc(), "elapsed_s": monotonic() - started, "case": case, "arm": arm})
        raise
    write_local(accepted, result)
    print(f"completed {case['scenario_id']} {arm['arm_id']} steps={result['steps']} seconds={result['seconds']:.2f}", flush=True)
    return result


def binding():
    source = Path(simulator.SOURCE)
    files = [MANIFEST, Path(__file__), PILOT / "src/qwen_hugsim_actor.py", PILOT / "src/qwen_hugsim_protocol.py",
             PILOT / "src/qwen_runtime.py", SIM_CODE / "simulator.py", SIM_CODE / "nav_endpoint.py",
             BATCH1 / "code/hug_capture.py", BATCH1 / "code/batch_hug.py", BATCH1 / "code/audit.py",
             INTEGRATION / "code/hugsim_actor.py", QWEN / "weights/Qwen-Drive-1.0-4B/manifest.json",
             source / "sim/hugsim_env/envs/hug_sim.py", source / "sim/utils/score_calculator.py",
             Path(simulator.FROZEN) / "hg_controller_diagnosis.py"]
    value = {"files_sha256": {str(path): digest(path) for path in files}, "runtime": str(RUNTIME),
             "source_differences": ["episode-scoped physics/control/RGB logging around unchanged run_episode",
                                    "single-candidate action head/noise schedule on a separate actor process"]}
    path = ROOT / "binding.json"
    if path.exists() and read(path) != value:
        raise ValueError("HUGSIM run code or frozen input changed")
    write_local(path, value)


def new_actor(mode):
    logs = ROOT / "actor-logs"
    logs.mkdir(exist_ok=True)
    return Actor(mode, logs / f"{mode}-{len(list(logs.glob('*.log'))):03}.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-only", action="store_true")
    parser.add_argument("--check-environment", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for interrupt in (signal.SIGINT, signal.SIGTERM):
            signal.signal(interrupt, simulator.stop)
        configure()
        if args.check_environment:
            import gymnasium
            import hugsim_env
            import open3d
            print("Isolated HUGSIM renderer and native simulator imports succeeded", flush=True)
            return
        manifest = read(MANIFEST)
        binding()
        scenes, arms = manifest["cases"], manifest["arms"]
        native = new_actor("native")
        try:
            baseline = roll(native, scenes[0], NATIVE_ARM)
        finally:
            native.close()
        actor = new_actor("fork")
        start = monotonic()
        try:
            first = roll(actor, scenes[0], arms[0])
            parity = compare_prefix(baseline, first)
            write_local(ROOT / "native-prefix-parity.json", {**parity, "baseline": baseline, "scheduled": first})
            if not parity["passed"]:
                raise RuntimeError("Native and scheduled controller trajectories differ before the splice")
            if args.identity_only:
                return
            results = []
            prefix_gates = {}
            for case in scenes:
                replicas = [roll(actor, case, arm) for arm in arms]
                gates = {r["arm"]["arm_id"]: compare_prefix(replicas[0], r) for r in replicas[1:]}
                prefix_gates[case["scenario_id"]] = gates
                results.extend(replicas)
                write_local(ROOT / "progress.json", {"completed": len(results), "expected": manifest["episodes_expected"],
                            "elapsed_s": monotonic() - start, "prefix_isolated": all(g["passed"] for s in prefix_gates.values() for g in s.values())})
            write_local(ROOT / "acceptance.json", {"expected": manifest["episodes_expected"], "completed": len(results),
                        "native_identity": parity["passed"], "prefix": prefix_gates, "episodes": results,
                        "prefix_terminated_arms": sum(r["prefix_terminates"] for r in results),
                        "elapsed_s": monotonic() - start})
        finally:
            actor.close()


if __name__ == "__main__":
    main()
