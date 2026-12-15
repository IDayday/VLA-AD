"""Run a frozen three-arm streaming comparison in native HUGSIM."""

import argparse
from contextlib import ExitStack
from itertools import permutations
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, perf_counter
from unittest.mock import patch

import numpy as np

import spatial_vlm_hug_actor as baseline
import spatial_vlm_hug_run as spatial
import zero_hug_protocol as protocol
import zero_hug_run as native
from credit_inertia import FEATURES, choose, observation
from lazy_inertia import select

HERE = Path(__file__).resolve()
RUNS = protocol.TASK / "evidence/resume-1204/hug-online"
BETAS = {"tracked": 0.0, "online-001": 0.01, "online-004": 0.04}
ARMS = tuple(BETAS)
ORDERS = tuple(permutations(ARMS))
STEP_US = 250_000


def order(index, world):
    return ORDERS[(index + index // world) % len(ORDERS)]


def interpolate_overlap(previous):
    """Sample the prior 100 ms states at t=0.25,0.35,...,3.95 s."""
    left, right = previous[:, 2:-1].copy(), previous[:, 3:].copy()
    left[..., 2] = np.unwrap(left[..., 2], axis=1)
    right[..., 2] = left[..., 2] + np.arctan2(np.sin(right[..., 2] - left[..., 2]),
                                             np.cos(right[..., 2] - left[..., 2]))
    return (left + right) * 0.5


def compatible(tracker, previous, current):
    previous = interpolate_overlap(previous)
    current = current[:, :previous.shape[1]].copy()
    current[..., 2] = np.unwrap(current[..., 2], axis=1)
    clock = np.arange(current.shape[1]) * 0.1
    a = tracker.comfort.extract_features(previous, clock)
    b = tracker.comfort.extract_features(current, clock)
    return np.logical_and.reduce([
        tracker.comfort.calculate_rms(b[k] - a[k]) <= getattr(tracker.comfort, f"{k}_threshold")
        for k in FEATURES
    ])


def residual(submitted, old_pose, new_pose):
    """Rebase the literal eight old controller points in current forward/left axes."""
    def rotation(yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array(((c, -s), (s, c)))

    old_local = np.stack((submitted[:, 1], -submitted[:, 0]), axis=1)
    world = old_local @ rotation(old_pose[2]).T + old_pose[:2]
    return (world - new_pose[:2]) @ rotation(new_pose[2])


class StreamingPolicy(baseline.ActorPolicy):
    def begin(self, scenario, noise, arm):
        if arm not in BETAS:
            raise ValueError("Unexpected streaming arm")
        super().begin(scenario, noise, "tracked")
        self.online_arm = arm
        self.previous_issued = None

    def menu(self, *args, **kwargs):
        current = super().menu(*args, **kwargs)
        self.current_menu = current
        return current

    def step(self, image, info, step):
        from zero_hug_actor import to_hugsim

        result = super().step(image, info, step)
        start = perf_counter()
        now = observation(self.history.frames[-1], self.scenario)
        box = np.asarray(info["ego_box"], dtype=np.float64)
        pose = box[[0, 1, len(box)-1]]
        beta = BETAS[self.online_arm]
        changed = self.previous_issued is not None and beta > 0
        ids, values, _ = self.current_menu
        queries = 0
        dense_match = None
        if changed:
            old, old_pose, old_action, old_controller = self.previous_issued
            if now.clock_us - old.clock_us != STEP_US:
                raise ValueError("Streaming reference crossed or skipped a HUGSIM tick")
            reference = self.tracker.run(old, self.tracker.vocabulary[old_action:old_action + 1])

            def check(indices):
                commands = self.tracker.vocabulary[ids[indices]]
                return compatible(self.tracker, reference, self.tracker.run(now, commands))

            winner, queries = select(values, beta, check)
            if self.mechanical:
                dense_match = winner == choose(values, check(np.arange(len(ids))), beta)
                if not dense_match:
                    raise ValueError("Ordered and dense compatibility selected different commands")
            selection = int(ids[winner])
            command = self.tracker.vocabulary[selection]
            submitted = to_hugsim(command, "action_head", .1)
            result.update(choice=selection, native_plan=command.tolist(), submitted=submitted.tolist(),
                          reference=True, previous_action=old_action, previous_tick=step-1,
                          previous_timestamp_us=old.clock_us,
                          previous_residual_current_ego=residual(old_controller, old_pose, pose).tolist())
        if beta:
            self.previous_issued = (now, pose, result["choice"], np.asarray(result["submitted"]))
        duration = 1000 * (perf_counter()-start)
        result["actor_ms"] += duration
        result["history_ms"] += duration
        result.update(beta=beta, ego_pose=pose.tolist(), queried_tracks=queries, dense_match=dense_match)
        return result


def serve(fd, plan, runtime):
    import torch

    with Connection(fd) as pipe:
        try:
            policy = StreamingPolicy(protocol.read(plan), runtime)
            pipe.send({"status":"READY", "torch":torch.__version__, "cuda":torch.version.cuda,
                       "device":torch.cuda.get_device_name(), "planning_tick_us":STEP_US, "betas":BETAS})
            while True:
                kind, *args = pipe.recv()
                if kind == "QUIT":
                    break
                if kind == "BEGIN":
                    policy.begin(*args)
                    pipe.send({"status": kind})
                elif kind == "STEP":
                    pipe.send({"status": kind, **policy.step(*args)})
                else:
                    raise ValueError(f"Unexpected actor command {kind}")
        except Exception as exc:
            pipe.send({"status": "ERROR", "error": repr(exc)})
            raise


class StreamingActor(spatial.SpatialActor):
    def __init__(self, plan, private):
        parent, child = socket.socketpair()
        self.connection = Connection(parent.detach())
        try:
            with child, (private / "actor.log").open("a") as log:
                self.process = subprocess.Popen(
                    [sys.executable, "-B", "-u", str(HERE), "actor", "--fd", str(child.fileno()),
                     "--plan", str(plan), "--output", str(private / "actor-cache")],
                    pass_fds=(child.fileno(),), stdout=log, stderr=subprocess.STDOUT)
            self.ready = self.receive("READY", 720)
        except BaseException:
            self.close()
            raise
        self.env = None
        self.actual_camera = None


def blind(directory, row, world, plan):
    from tracking_geometry import load_vocabulary

    bank = native._get_vocabulary(load_vocabulary)
    first = set()
    support, timings = {}, {}
    assert tuple(row["execution_order"]) == order(row["index"], world)
    assert set(row["episodes"]) == set(ARMS)
    for arm, beta in BETAS.items():
        reference = row["episodes"][arm]
        location = (directory / reference["path"]).resolve()
        assert location.is_relative_to(directory) and protocol.digest(location) == reference["sha256"]
        blind_row = protocol.read(location.with_name("BLIND.json"))
        trace_file = location.with_name("DECISIONS.json")
        assert (blind_row["policy"], blind_row["case"], blind_row["controller"],
                blind_row["device"], blind_row["plan_sha256"], blind_row["traffic_seed"]) == (
                    arm, row["case"], plan["controller"], row["device"], row["plan_sha256"],
                    protocol.traffic_seed(row["case"]["scenario_id"]))
        assert any(blind_row["terminal"][key] for key in ("terminated", "truncated", "step_cap"))
        assert protocol.digest(trace_file) == blind_row["assets"]["DECISIONS.json"]
        trace = protocol.read(trace_file)
        assert 1 <= len(trace) == blind_row["frames"] <= plan["step_cap"]
        first.add(tuple(trace[0][key] for key in (
            "input_state_sha256", "camera_sha256", "prefix_sha256", "menu_score_sha256",
            "calibration_sha256", "choice")))
        for i, tick in enumerate(trace):
            expected = bool(beta and i)
            assert (tick["step"], tick["beta"], tick["reference"], tick["seed"]) == (
                i, beta, expected, protocol.action_seed(row["case"]["scenario_id"], i, row["case"]["noise"]))
            menu, chosen = tick["shortlist"], tick["choice"]
            assert len(set(menu)) == len(menu) == 64 and chosen in menu and tick["base_choice"] in menu
            np.testing.assert_array_equal(tick["native_plan"], bank[chosen])
            np.testing.assert_array_equal(tick["submitted"], bank[chosen][4::5][:, [1, 0]] * [-1, 1])
            if i:
                assert tick["timestamp_us"] - trace[i-1]["timestamp_us"] == STEP_US
            if expected:
                prior = trace[i-1]
                assert tick["previous_tick"] == i-1 and tick["previous_action"] == prior["choice"]
                assert tick["previous_timestamp_us"] == prior["timestamp_us"]
                xy = residual(np.asarray(prior["submitted"]), np.asarray(prior["ego_pose"]), np.asarray(tick["ego_pose"]))
                np.testing.assert_allclose(tick["previous_residual_current_ego"], xy, rtol=0, atol=1e-9)
                if plan["scope"] != "full":
                    assert tick["dense_match"] is True
            else:
                assert chosen == tick["base_choice"] and tick["previous_action"] == -1
        if plan["scope"] != "full":
            proj = protocol.read(location.with_name("PROJECTION.json"))
            assert "0" in proj
            pixel_error = max(row["max_error_pixels"] for row in proj.values())
            assert pixel_error <= .001
        else:
            pixel_error = None
        support[arm] = {"frames": len(trace), "prior_used": sum(t["reference"] for t in trace),
                        "changed": sum(t["choice"] != t["base_choice"] for t in trace),
                        "projection_error_pixels": pixel_error}
        timings[arm] = {k: float(np.median([t[k] for t in trace[1:] or trace]))
                        for k in ("actor_ms", "history_ms", "controller_ms", "physics_render_ms")}
    assert len(first) == 1
    return support, timings


def register():
    source = protocol.TASK / "configs/hug-spatial"
    for scope in ("single", "gate", "full"):
        path = source / f"{scope}-v2.json"
        plan = protocol.read(path)
        plan.update(frozen_parent=protocol.fingerprint(path), policies=list(ARMS), betas=BETAS,
                    sources=[*plan["sources"], protocol.fingerprint(HERE),
                             protocol.fingerprint(protocol.TASK / "src/lazy_inertia.py")])
        protocol.write(RUNS / f"{scope}-plan.json", plan, immutable=True)


def worker(args, plan, out, world):
    with ExitStack() as patches:
        for module, name, override in (
            (spatial, "POLICIES", ARMS), (spatial, "blind_episode", blind),
            (spatial, "SpatialActor", StreamingActor), (native, "policy_order", order),
        ):
            patches.enter_context(patch.object(module, name, override))
        spatial.worker(plan, out, args.rank, world, args.slot, args.wave)


def launch(args, plan, out, world):
    from dec04_node import require_pod

    scope = args.scope
    sha = protocol.digest(plan)
    config = protocol.read(plan)
    slots = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(slots)) == len(slots) == world
    if scope != "single":
        require_pod()
        prior = "single" if scope == "gate" else "gate"
        gate = protocol.read(RUNS / prior / "proof/wave-00/PASS.json")
        assert gate["plan_sha256"] == protocol.digest(RUNS / f"{prior}-plan.json")
        assert gate["scope"] == prior and gate["pairs"] == (1 if prior == "single" else 16)
    for source in config["sources"]:
        protocol.assert_file(source)
    stage = out / "proof" / f"wave-{args.wave:02d}"
    stage.mkdir(parents=True, exist_ok=True)
    tasks = []
    start = monotonic()
    for rank, slot in enumerate(slots):
        if spatial.assigned(config, rank, world, args.wave):
            path = stage / f"rank-{rank:02d}.log"
            cmd = [sys.executable, "-B", "-u", str(HERE), "worker", "--scope", scope,
                   "--wave", str(args.wave), "--rank", str(rank), "--slot", slot]
            with path.open("a") as log:
                proc = subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": slot},
                                        stdout=log, stderr=subprocess.STDOUT)
            tasks.append((rank, proc))
    errors = {rank: code for rank, proc in tasks if (code := proc.wait())}
    if errors:
        raise RuntimeError(f"HUGSIM worker status {errors}. See {stage}")
    ranks, devices, indices = [], set(), []
    for rank, _ in tasks:
        rec = protocol.read(stage / f"rank-{rank:02d}/PASS.json")
        dev = protocol.read(stage / f"rank-{rank:02d}/DEVICE.json")
        assert rec["status"] == "PASS" and rec["plan_sha256"] == dev["plan_sha256"] == sha
        assert rec["indices"] == spatial.assigned(config, rank, world, args.wave)
        ranks.append(rank)
        indices.extend(rec["indices"])
        devices.add(dev["device"]["accelerator_identity"])
    assert len(devices) == len(ranks) and len(indices) == len(set(indices))
    protocol.write(stage / "PASS.json", {
        "status": "PASS", "scope": scope, "wave": args.wave, "pairs": len(indices),
        "indices": sorted(indices), "admitted_ranks": ranks, "plan_sha256": sha,
        "wall_seconds": monotonic()-start, "outcomes_used_for_acceptance": False,
    }, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "launch", "worker", "actor"))
    parser.add_argument("--scope", choices=("single", "gate", "full"))
    parser.add_argument("--wave", type=int, default=0)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--slot")
    parser.add_argument("--fd", type=int)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "register":
        register()
    elif args.action == "actor":
        serve(args.fd, args.plan, args.output)
    else:
        assert args.scope and (1 <= args.wave <= 28 if args.scope == "full" else args.wave == 0)
        plan = RUNS / f"{args.scope}-plan.json"
        out = RUNS / args.scope
        world = 1 if args.scope == "single" else 16
        (worker if args.action == "worker" else launch)(args, plan, out, world)
