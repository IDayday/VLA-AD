"""Physically repeat an observed prefix, with the native timed controller after the fork."""

from contextlib import contextmanager
import fcntl
from pathlib import Path
import signal
from time import monotonic
from unittest.mock import patch

from qwen_cohort import PILOT, digest, read, write_local
import qwen_hugsim as core
from qwen_hugsim_protocol import MANIFEST, PREFIX, WINDOW

DIAGNOSTIC = core.ROOT
ROOT = PILOT / "results/qwen-hugsim-forks-replay"


def anchor(row, stop):
    path = Path(row["episode_path"]) / "fork-steps.jsonl"
    if digest(path) != row["trace_sha256"]:
        raise ValueError(f"Replay reference changed at {path}")
    return str(path), core.trace_rows(path)[:stop]


class ReplayEnvironment(core.InstrumentedEnvironment):
    def step(self, actions):
        current = self.actor.pending
        step = current["step"]
        verified = None
        if step < len(self.actor.replay_rows):
            source, reference = self.actor.replay_rows[step]
            keys = ("step", "head", "action_seed", "camera", "processed_input_sha256", "native_trajectory",
                    "control_plan_right_forward")
            if (any(current[key] != reference[key] for key in keys) or self.current != reference["ego_before"]
                    or current["turn"]["expert_noise_sha256"] != reference["turn"]["expert_noise_sha256"]):
                raise RuntimeError(f"Recomputed observation and action diverged before replayed step {step}")
            nominal = {key: float(actions[key]) for key in ("acc", "steer_rate")}
            applied = {key: reference["controller_input"][key] for key in nominal}
            current["controller_replay"] = {"trace": source, "step": step, "nominal": nominal, "applied": applied}
            self.actor.control = {**self.actor.control, **applied}
            actions = applied
            verified = reference
        outcome = super().step(actions)
        if verified is not None and (self.current != verified["ego_after"] or bool(outcome[2]) != verified["terminated"]
                                     or bool(outcome[3]) != verified["truncated"]):
            raise RuntimeError(f"Physical transition diverged after replayed step {step}")
        return outcome


@contextmanager
def with_replay(actor, reference_segments):
    from sim.ilqr.lqr import lqr

    actor.replay_rows = [(source, row) for source, rows in reference_segments for row in rows]
    if any(row["step"] != idx for idx, (_, row) in enumerate(actor.replay_rows)):
        raise ValueError("Replay references do not form a contiguous prefix from step zero")
    solve = lqr.solve

    def traced_solve(*args, **kwargs):
        solution = solve(*args, **kwargs)
        if actor.pending is not None:
            actor.pending["nominal_controller_iterations"] = len(solution) - 1
        return solution

    with patch.object(core, "InstrumentedEnvironment", ReplayEnvironment), patch.object(lqr, "solve", traced_solve):
        yield


def run():
    manifest = read(MANIFEST)
    scenes, arms = manifest["cases"], manifest["arms"]
    diagnostic = DIAGNOSTIC / "native-prefix-parity.json"
    identity = read(diagnostic)
    native = identity["baseline"]
    if native["case"] != scenes[0]:
        raise ValueError("The native diagnostic must refer to the same frozen first scene")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for interrupt in (signal.SIGINT, signal.SIGTERM):
            signal.signal(interrupt, core.simulator.stop)
        binding = {"manifest_sha256": digest(MANIFEST), "diagnostic_sha256": digest(diagnostic),
                   "replay_code_sha256": digest(Path(__file__)), "controller": "corrected_heading_v1",
                   "approach": "recompute IL or RL action; physically replay first observed prefix/window controls on matched branches"}
        target = ROOT / "replay-binding.json"
        if target.is_file() and read(target) != binding:
            raise ValueError("The replay run protocol or reference changed")
        write_local(target, binding)
        core.configure()
        with patch.object(core, "ROOT", ROOT):
            core.binding()
            actor = core.new_actor("fork")
            results = []
            prefixes = {}
            started = monotonic()
            try:
                for i, case in enumerate(scenes):
                    prefix = anchor(native, PREFIX) if i == 0 else None
                    windows = {}
                    reference_row = native if i == 0 else None
                    scene_gates = {}
                    for arm in arms:
                        head = arm["window_head"]
                        reference_segments = ([] if prefix is None else [prefix])
                        if head in windows:
                            reference_segments.append(windows[head])
                        with with_replay(actor, reference_segments):
                            row = core.roll(actor, case, arm)
                        trace_path, rows = anchor(row, PREFIX + WINDOW)
                        if prefix is None:
                            prefix = trace_path, rows[:PREFIX]
                            reference_row = row
                        if head not in windows:
                            windows[head] = trace_path, rows[PREFIX:]
                        gate = core.compare_prefix(reference_row, row)
                        scene_gates[arm["arm_id"]] = gate
                        if not gate["passed"]:
                            raise RuntimeError(f"Common physical prefix did not match for {case['scenario_id']} {arm['arm_id']}")
                        if i == 0 and len(results) == 0:
                            write_local(ROOT / "native-prefix-parity.json", {**gate, "baseline": native, "scheduled": row})
                        results.append(row)
                        write_local(ROOT / "progress.json", {"completed": len(results), "expected": manifest["episodes_expected"],
                                    "elapsed_s": monotonic() - started, "prefix_isolated": True})
                    prefixes[case["scenario_id"]] = scene_gates
            finally:
                actor.close()
            write_local(ROOT / "acceptance.json", {"expected": manifest["episodes_expected"], "completed": len(results),
                        "native_identity": read(ROOT / "native-prefix-parity.json")["passed"], "prefix": prefixes, "episodes": results,
                        "prefix_terminated_arms": sum(row["prefix_terminates"] for row in results),
                        "elapsed_s": monotonic() - started})
