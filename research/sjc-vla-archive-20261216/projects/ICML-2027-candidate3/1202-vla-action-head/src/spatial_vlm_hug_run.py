"""Pair the frozen spatial policies in the original HUGSIM renderer and engine."""

import argparse
from contextlib import redirect_stdout
import errno
import hashlib
from multiprocessing.connection import Connection
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import sleep
from time import monotonic
from unittest.mock import patch

import zero_hug_protocol as protocol
import zero_hug_run as original
from spatial_vlm_hug_actor import BETA, POLICIES
from spatial_vlm_hug_geometry import camera_calibration, renderer_check


TASK = protocol.TASK
ROOT = TASK / "cache/hug-spatial"
CONFIG = TASK / "configs/hug-spatial"
SPECS = TASK / "configs/spatial_vlm-formal-v1/policy-specs.json"
FILES = ("spatial_vlm_hug_run.py", "spatial_vlm_hug_actor.py", "spatial_vlm_hug_geometry.py",
         "spatial_vlm_hug_run.sh", "spatial_vlm_hug_release.py", "spatial_vlm.py", "spatial_vlm_formal.py", "spatial_vlm_geometry.py",
         "spatial_vlm_head.py", "credit_inertia.py", "credit_inertia_history.py", "credit_inertia_ec.py",
         "deploy_policy.py", "policy_credit_features.py")


def preflight():
    import pickle
    import yaml

    rows = protocol.population(True)
    datasets = {}
    for case in {row["reconstruction"]: row for row in rows}.values():
        domain = case["dataset"]
        sensor = protocol.SOURCE / f"configs/sim/{domain}_camera.yaml"
        camera = yaml.safe_load(sensor.read_bytes())
        intrinsics = camera["cams"]["CAM_FRONT"]["intrinsics"]
        paths = yaml.safe_load(Path(case["source"]["path"]).read_bytes())
        asset = protocol.DATA / "scenes" / domain / paths["scene_name"] / "ground_param.pkl"
        # Ground calibration metadata only. The policy never receives the poses or route in this file.
        with asset.open("rb") as stream:
            _, height, _ = pickle.load(stream)
        if not 0 < float(height) < 10 or any(intrinsics[key] <= 0 for key in ("H", "W", "fovx", "fovy")):
            raise ValueError(f"Missing published front calibration {asset}")
        row = datasets.setdefault(domain, {"reconstructions": 0, "height_m": set(),
                                          "resolution_wh": [intrinsics["W"], intrinsics["H"]],
                                          "camera_yaml": protocol.fingerprint(sensor)})
        row["reconstructions"] += 1
        row["height_m"].add(float(height))
    for row in datasets.values():
        row["height_m"] = sorted(row["height_m"])
    return rows, datasets


def register():
    rows, calibration = preflight()
    spec = protocol.read(SPECS)
    model = next(row for row in spec["policies"] if row["name"] == "spatial_vlm-projected-ensemble")
    if model["budget"] != 64 or model["interval"] != .1 or [m["seed"] for m in model["members"]] != [1202, 1203, 1204]:
        raise ValueError("Unexpected previously frozen spatial model")
    paths = sorted(set(protocol.source_paths()) | {TASK / "src" / f for f in FILES} | {
        protocol.SOURCE / "scene/cameras.py", protocol.SOURCE / "gaussian_renderer/__init__.py", SPECS})
    for scope in ("single", "gate", "full"):
        payload = {"status": "FROZEN_HUG_SPATIAL", "scope": scope, "policies": list(POLICIES),
                   "strict_beta": BETA, "model": model, "release_calibration": calibration,
                   "engine": "HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e, r006",
                   "controller": protocol.CONTROLLER, "dt": .25, "primary": "hdscore",
                   "sources": [protocol.fingerprint(path) for path in paths],
                   "cases": protocol.cases_for(rows, scope), "case_count_in_population": 2180,
                   "step_cap": protocol.MAX_FRAMES if scope == "full" else 12}
        protocol.write(CONFIG / f"{scope}-v2.json", payload, immutable=True)


class SpatialActor(original.Actor):
    def __init__(self, plan, private):
        parent, child = socket.socketpair()
        self.connection = Connection(parent.detach())
        private.mkdir(parents=True, exist_ok=True)
        try:
            with child, (private / "actor.log").open("a") as log:
                env = {**os.environ, "PYTHONPATH": str(TASK / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
                self.process = subprocess.Popen(
                    [sys.executable, "-B", "-u", str(TASK / "src/spatial_vlm_hug_actor.py"),
                     "--fd", str(child.fileno()), "--plan", str(plan), "--runtime", str(private / "actor-cache")],
                    pass_fds=(child.fileno(),), env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            self.ready = self.receive("READY", 720)
        except BaseException:
            self.close()
            raise
        self.env = None
        self.actual_camera = None

    def request(self, kind, *args):
        if kind != "STEP":
            return super().request(kind, *args)
        image, info, step = args
        calibration, geometry = camera_calibration(self.env, image)
        if self.mechanical and step in (0, 2, 6):
            proof = renderer_check(calibration, geometry, self.actual_camera)
            self.checks[str(step)] = proof
            from PIL import Image, ImageDraw
            display = Image.fromarray(image.copy())
            draw = ImageDraw.Draw(display)
            for (u, v), (x, y) in zip(proof["ground_uv"], proof["ground_local_m"], strict=True):
                draw.ellipse((u-3, v-3, u+3, v+3), fill="#feae42")
                draw.text((u+3, v+2), f"{x:g},{y:g} m", fill="#feae42")
            display.save(self.directory / f"front-projection-{step:02d}.png")
        return super().request(kind, image, {**info, "calibration": calibration}, step)

    def episode(self, case, policy, directory, device, sha, *, simulation):
        import gymnasium
        from sim.utils import score_calculator

        make = gymnasium.make
        native_score = score_calculator.hugsim_evaluate
        self.directory = directory
        self.checks = {}
        self.mechanical = original.MAX_FRAMES == 12

        def make_calibrated(*args, **kwargs):
            wrapper = make(*args, **kwargs)
            self.env = wrapper.unwrapped
            if self.mechanical:
                render = self.env.render_fn

                def tracked_render(*args, viewpoint, **kwargs):
                    self.actual_camera = (viewpoint.K[:3, :3].detach().cpu().numpy(),
                                          viewpoint.c2w.detach().cpu().numpy())
                    return render(*args, viewpoint=viewpoint, **kwargs)

                self.env.render_fn = tracked_render
            return wrapper

        def sealed_score(*args, **kwargs):
            with (directory / "OFFICIAL_SCORER.log").open("w") as score_log, redirect_stdout(score_log):
                return native_score(*args, **kwargs)

        try:
            with patch("gymnasium.make", side_effect=make_calibrated), patch.object(
                    score_calculator, "hugsim_evaluate", side_effect=sealed_score):
                result = simulation(self, case, policy, directory, device, sha)
            if self.mechanical:
                protocol.write(directory / "PROJECTION.json", self.checks, immutable=True)
            keys = ("status", "case", "policy", "controller", "plan_sha256", "traffic_seed",
                    "device", "first_rgb_shape", "frames", "terminal", "wall_seconds", "assets")
            protocol.write(directory / "BLIND.json", {key: result[key] for key in keys}, immutable=True)
            return result
        finally:
            self.env = None


def blind_episode(directory, row, world, plan):
    import numpy as np
    from tracking_geometry import load_vocabulary
    from zero_hug_actor import half_second_commands

    bank = original._get_vocabulary(load_vocabulary)
    first = []
    timings = {}
    support = {}
    for arm in POLICIES:
        ref = row["episodes"][arm]
        receipt = (directory / ref["path"]).resolve()
        if not receipt.is_relative_to(directory) or protocol.digest(receipt) != ref["sha256"]:
            raise ValueError("Sealed HUGSIM episode identity mismatch")
        proof = protocol.read(receipt.parent / "BLIND.json")
        trace_file = receipt.parent / "DECISIONS.json"
        if (proof["case"] != row["case"] or proof["policy"] != arm or proof["controller"] != plan["controller"]
                or proof["device"] != row["device"] or proof["plan_sha256"] != row["plan_sha256"]
                or proof["traffic_seed"] != protocol.traffic_seed(row["case"]["scenario_id"])
                or proof["status"] != "COMPLETE_ZERO_HUGSIM_EPISODE"
                or not 1 <= proof["frames"] <= plan["step_cap"]
                or not any(proof["terminal"][key] for key in ("terminated", "truncated", "step_cap"))
                or (proof["terminal"]["step_cap"] and proof["frames"] != plan["step_cap"])
                or protocol.digest(trace_file) != proof["assets"]["DECISIONS.json"]):
            raise ValueError("Unexpected blind episode coverage")
        trace = protocol.read(trace_file)
        if len(trace) != proof["frames"]:
            raise ValueError("Invalid HUGSIM planning coverage")
        first.append({k: trace[0][k] for k in (
            "shortlist", "input_state_sha256", "camera_sha256", "prefix_sha256",
            "menu_score_sha256", "calibration_sha256", "choice")})
        changed = used = 0
        for i, tick in enumerate(trace):
            choice, base, menu = tick["choice"], tick["base_choice"], tick["shortlist"]
            valid_reference = arm == POLICIES[1] and i >= 6
            expected = half_second_commands(bank[choice], .1)
            if (len(menu) != 64 or len(set(menu)) != 64 or not all(0 <= k < 8192 for k in menu)
                    or choice not in menu or base not in menu or not np.array_equal(tick["native_plan"], bank[choice])
                    or not np.array_equal(tick["submitted"], np.stack([-expected[:, 1], expected[:, 0]], -1))
                    or tick["step"] != i or tick["seed"] != protocol.action_seed(
                        row["case"]["scenario_id"], i, row["case"]["noise"])
                    or (i and tick["timestamp_us"] - trace[i-1]["timestamp_us"] != 250_000)
                    or tick["reference"] != valid_reference
                    or (valid_reference and (tick["previous_tick"] != i-2
                                             or not 0 <= tick["previous_action"] < 8192))
                    or (not valid_reference and choice != base)):
                raise ValueError(f"Invalid K64, coordinate or history coverage in {receipt} at tick {i}")
            changed += choice != base
            used += valid_reference
        if plan["scope"] != "full":
            projection = protocol.read(receipt.parent / "PROJECTION.json")
            projection_error = max(item["max_error_pixels"] for item in projection.values())
            if not {"0"}.issubset(projection) or not trace[0]["mechanical_reference_parity"] == (arm == POLICIES[0]):
                raise ValueError("Front camera or shared-menu equivalence check is missing")
        else:
            projection_error = None
        timings[arm] = {key: float(np.median([tick[key] for tick in trace[1:] or trace]))
                        for key in ("actor_ms", "vlm_ms", "head_ms", "history_ms", "physics_render_ms")}
        support[arm] = {"frames":len(trace), "prior_used":used, "choice_changed":changed,
                        "projection_error_pixels":projection_error}
    if first[0] != first[1]:
        raise ValueError("Paired same-engine/same-seed first observations or K64 choices differed")
    return support, timings


def worker(plan_path, output, rank, world, slot, wave):
    import torch

    signal.signal(signal.SIGINT, original.stop)
    signal.signal(signal.SIGTERM, original.stop)
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected exactly one selected HUGSIM accelerator")
    torch.cuda.set_device(0)
    plan = protocol.read(plan_path)
    sha = protocol.digest(plan_path)
    cases = plan["cases"]
    indices = assigned(plan, rank, world, wave)
    private = output / f"rank-{rank:02d}"
    runtime = original.configure_simulator(private / "simulator", output, any(cases[i]["load_HD_map"] for i in indices))
    device = {"rank": rank, **original.gpu_identity(slot)}
    stage = output / "proof" / f"wave-{wave:02d}" / f"rank-{rank:02d}"
    # Bind each restart to the same physical GPU, simulator ABI, and closed-loop identity.
    protocol.write(stage / "DEVICE.json", {"device": device, "runtime": runtime, "plan_sha256": sha}, immutable=True)
    original.POLICIES = POLICIES
    original.MAX_FRAMES = plan["step_cap"]
    base_simulation = original.simulate_episode
    if not indices:
        raise ValueError("Unexpected empty rank allocation")
    actor = SpatialActor(plan_path, private)
    # Each pair runs the exact original engine; only actor transport gains calibration.
    try:
        started = monotonic()
        for count, index in enumerate(indices, 1):
            case = cases[index]
            for attempt in range(3):
                try:
                    with patch.object(original, "simulate_episode", side_effect=lambda *a: a[0].episode(
                            *a[1:], simulation=base_simulation)):
                        pair = original.episode_pair(actor, case, index, output, device, sha, world)
                    break
                except OSError as error:
                    if error.errno not in (errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT) or attempt == 2:
                        raise
                    sleep(.25 * 2 ** attempt)
            root = original.pair_root(output, case)
            support, timings = blind_episode(root, pair, world, plan)
            protocol.write(stage / f"pair-{index:04d}.json", {
                "index": index, "pair_sha256": protocol.digest(root / "PAIR.json"), "coverage": support,
                "latency_ms": timings}, immutable=True)
            protocol.write(stage / "LIVE.json", {"pairs": count, "expected": len(indices),
                                                 "elapsed_seconds": monotonic()-started})
    finally:
        actor.close()
    protocol.write(stage / "PASS.json", {"indices": indices, "status": "PASS", "plan_sha256": sha}, immutable=True)


def assigned(plan, rank, world, wave):
    if plan["scope"] != "full":
        return list(range(rank, len(plan["cases"]), world))
    order = sorted(range(len(plan["cases"])), key=lambda i: hashlib.sha256(
        f'hug-spatial-v1/{plan["cases"][i]["scenario_id"]}/{plan["cases"][i]["noise"]}'.encode()).digest())
    each_wave = 80
    return order[(wave-1)*each_wave:wave*each_wave][rank::world]


def launch(plan_path, output, world, wave):
    plan = protocol.read(plan_path)
    if plan["status"] != "FROZEN_HUG_SPATIAL" or world != (1 if plan["scope"] == "single" else 16):
        raise ValueError("Expected a frozen closed-loop gate or production wave")
    if not (wave == 0 if plan["scope"] != "full" else 1 <= wave <= 28):
        raise ValueError("Requested wave is outside the pre-registered partition")
    for ref in plan["sources"]:
        protocol.assert_file(ref)
    slots = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if len(slots) != world or len(set(slots)) != world:
        raise ValueError("HUGSIM physical GPU allocation differs from the wave request")
    tasks = []
    stage = output / "proof" / f"wave-{wave:02d}"
    stage.mkdir(parents=True, exist_ok=True)
    for rank, slot in enumerate(slots):
        if not assigned(plan, rank, world, wave):
            continue
        log = (stage / f"rank-{rank:02d}.log").open("a")
        cmd = [sys.executable, "-B", "-u", __file__, "worker", "--plan", str(plan_path), "--output", str(output),
               "--world", str(world), "--rank", str(rank), "--slot", slot, "--wave", str(wave)]
        proc = subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": slot}, stdout=log, stderr=subprocess.STDOUT)
        tasks.append((rank, proc, log))
    started = monotonic()
    failures = []
    for rank, proc, log in tasks:
        code = proc.wait()
        log.close()
        if code:
            failures.append((rank, code))
    if failures:
        raise RuntimeError(f"HUGSIM worker exit status {failures}; see {stage}")
    ranks = [protocol.read(stage / f"rank-{rank:02d}/PASS.json") for rank, _, _ in tasks]
    if any(row["status"] != "PASS" or row["plan_sha256"] != protocol.digest(plan_path) for row in ranks):
        raise ValueError("Worker receipt belongs to a changed plan")
    indices = sorted(i for row in ranks for i in row["indices"])
    protocol.write(stage / "PASS.json", {"status": "PASS", "wave": wave, "scope": plan["scope"], "indices": indices,
                                         "pairs": len(indices), "wall_seconds": monotonic() - started,
                                         "admitted_ranks": [rank for rank, _, _ in tasks],
                                         "plan_sha256": protocol.digest(plan_path), "outcomes_used_for_acceptance": False},
                   immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "launch", "worker"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--world", type=int)
    parser.add_argument("--wave", type=int, default=0)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--slot")
    args = parser.parse_args()
    if args.command == "register":
        register()
    else:
        output = protocol.local(args.output)
        if not output.is_relative_to(ROOT):
            parser.error("Use a task-local HUG-spatial run directory")
        if args.command == "worker":
            worker(args.plan, output, args.rank, args.world, args.slot, args.wave)
        else:
            launch(args.plan, output, args.world, args.wave)
