"""Reuse the official strict HUGSIM loop with a traceable live G2 policy."""

import argparse
from contextlib import contextmanager
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import socket
from statistics import mean
import subprocess
import sys
from time import sleep
from uuid import uuid4

import numpy as np

from contract import (ALPA_SIM_CODE, EARLY, HERE, OUT, POPULATION, SEED, SFT_PYTHON, SMOKE, TASK,
                      CONTROLLER, file_ref, protocol, read, sha)
from transfer_contract import simulator_environment, write_json


def output_path(value):
    path = value.resolve()
    if not path.is_relative_to(OUT) or path == OUT:
        raise ValueError("Choose a unique directory within runtime/edge-hugsim")
    return path


def case_rows(run):
    if sha(POPULATION) != run["population_sha256"]:
        raise ValueError("Frozen HUGSIM episode roster differs")
    rows = read(POPULATION)
    if run["engineering"]:
        rows = [row for row in rows if row["scenario_id"] == SMOKE]
    if len(rows) != run["num_scenarios"]:
        raise ValueError("Frozen HUGSIM scene count differs")
    return [{"model": "edge-single", "controller": CONTROLLER, "seed": SEED, "scenario_id": row["scenario_id"],
             "scenario": row["source"]["path"], "yaml_sha256": row["source"]["sha256"],
             "dataset": row["dataset"], "reconstruction": row["reconstruction"], "mode": row["mode"],
             "load_HD_map": row["load_HD_map"]} for row in rows]


def create_actor(parent_class, run_file, arm, log):
    class InstrumentedActor(parent_class):
        def __init__(self):
            parent, child = socket.socketpair()
            self.pipe = Connection(parent.detach())
            self.steps, self.applied = [], []
            self.scenario = None
            command = [str(SFT_PYTHON), "-u", "-B", str(HERE / "actor.py"), "--fd", str(child.fileno()),
                       "--protocol", str(run_file), "--arm", arm]
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "TOKENIZERS_PARALLELISM": "false", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            for key in ("HF_HOME", "HF_MODULES_CACHE", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                path = log.parent / key.lower()
                path.mkdir(exist_ok=True, parents=True)
                env[key] = str(path)
            try:
                with child, log.open("a") as output:
                    self.worker = subprocess.Popen(command, env=env, pass_fds=(child.fileno(),),
                                                   stdout=output, stderr=subprocess.STDOUT)
                self.device = self.receive("READY", 420)
            except BaseException:
                self.close()
                raise

        def request(self, expected, *args):
            if expected == "BEGIN":
                self.steps, self.applied = [], []
                args = (*args, self.scenario)
            elif expected == "STEP":
                rgb, info = args
                if self.steer is None:
                    raise ValueError("No causal HUGSIM steering value for current observation")
                args = (rgb, {**info, "ego_steer": self.steer})
                self.steer = None
            reply = super().request(expected, *args)
            if expected == "STEP":
                self.steps.append(reply["trace"])
            return reply

    return InstrumentedActor()


@contextmanager
def trace_simulator(simulator, actor):
    import gymnasium

    original_rgb = simulator.policy_rgb
    original_make = gymnasium.make

    def rgb(observation, info, model):
        actor.steer = float(info["ego_steer"])
        return original_rgb(observation, info, model)

    def make(*args, **kwargs):
        env = original_make(*args, **kwargs)
        original_step = env.step

        def step(action):
            result = original_step(action)
            info = result[-1]
            actor.applied.append({"acc": float(action["acc"]), "steer_rate": float(action["steer_rate"]),
                                  "timestamp": float(info["timestamp"]), "ego_box": list(map(float, info["ego_box"]))})
            return result

        env.step = step
        return env

    simulator.policy_rgb = rgb
    gymnasium.make = make
    actor.steer = None
    try:
        yield
    finally:
        gymnasium.make = original_make
        simulator.policy_rgb = original_rgb


def verify_trace(folder, case, check_case, *, accept=True):
    result = check_case(case, folder / "COMPLETE.json")
    path = folder / "EDGE_TRACE.json"
    trace = read(path)
    with (folder / "data.pkl").open("rb") as stream:
        recorded = pickle.load(stream)[0]["frames"]
    steps, actions = trace["steps"], trace["applied"]
    if not len(steps) == len(actions) == len(recorded) == result["frames"]:
        raise ValueError(f"Applied-action receipt is incomplete: {folder}")
    for index, (step, applied, frame) in enumerate(zip(steps, actions, recorded, strict=True)):
        xyh, control = np.asarray(step["native_plan"]), np.asarray(step["control_waypoints"])
        if (xyh.shape != (8, 3) or np.asarray(step["aux"]).shape != (24,)
                or len(step["camera_ids"]) != 22 or any(value > 0 for value in step["camera_capture_offsets_us"])
                or not np.isfinite([applied["acc"], applied["steer_rate"]]).all()):
            raise ValueError(f"Invalid live control input at {folder}/{index}")
        np.testing.assert_array_equal(control, np.column_stack((-xyh[:, 1], xyh[:, 0])))
        if (round(applied["timestamp"] * 10**6) - step["timestamp_us"] != 250000
                or round(float(frame["time_stamp"]) * 10**6) != round(applied["timestamp"] * 10**6)):
            raise ValueError(f"Step timestamps disagree with executed 4 Hz simulation at {folder}/{index}")
        np.testing.assert_array_equal(applied["ego_box"], frame["ego_box"])
    first = steps[0]
    if len(first["rgb_sha256"]) != 6 or len(first["capture_pixels_sha256"]) != 22:
        raise ValueError(f"Missing initial six-view identity at {folder}")
    identity = {"status": "ACCEPTED_STRICT_HUGSIM_EPISODE", "scenario_id": case["scenario_id"],
                "trace_sha256": sha(path), "official_receipt_sha256": sha(folder / "COMPLETE.json"),
                "frames": len(steps), "first": {key: first[key] for key in (
                    "rgb_sha256", "camera_ids", "camera_capture_offsets_us", "capture_pixels_sha256",
                    "aux_sha256", "ego_history_sha256", "tokenized_sha256", "command", "timestamp_us")}}
    if accept:
        write_json(folder / "accepted.json", identity)
    return result, identity


def scene_folder(root, arm, case):
    return root / "episodes" / arm / case["scenario_id"]


def worker(root, rank, world):
    run_file = root / "protocol.json"
    run = read(run_file)
    rows = case_rows(run)
    simulator_environment(root, rank, any(row["load_HD_map"] for row in rows))
    sys.path.append(str(ALPA_SIM_CODE))
    from batch import check_case
    from nav_endpoint import install
    import simulator
    sys.path.append(str(EARLY))
    from hugsim_idm_limit import install as install_idm_limit

    install()
    recovery = install_idm_limit()
    for arm in run["models"]:
        actor = create_actor(simulator.Actor, run_file, arm, root / f"worker-{rank:03d}" / f"{arm}.actor.log")
        try:
            write_json(root / f"worker-{rank:03d}" / f"{arm}.device.json", actor.device)
            for case in rows[rank::world]:
                folder = scene_folder(root, arm, case)
                if (folder / "accepted.json").exists():
                    _, audit = verify_trace(folder, case, check_case, accept=False)
                    if read(folder / "accepted.json") != audit:
                        raise ValueError(f"Accepted episode changed at {folder}")
                    continue
                if folder.exists():
                    folder.rename(folder.with_name(f"{folder.name}-incomplete-{uuid4().hex}"))
                folder.mkdir(parents=True, exist_ok=False)
                actor.scenario = case["scenario_id"]
                recovery.clear()
                with trace_simulator(simulator, actor):
                    simulator.run_episode(actor, case, folder)
                write_json(folder / "EDGE_TRACE.json", {"steps": actor.steps, "applied": actor.applied,
                                                      "idm_endpoint_events": list(recovery)})
                result, _ = verify_trace(folder, case, check_case)
                print(f"{arm} {case['scenario_id']} {result['frames']} frames", flush=True)
        finally:
            actor.close()


def collect(root, run, rows, devices):
    sys.path.append(str(ALPA_SIM_CODE))
    from batch import check_case
    records = {arm: [] for arm in run["models"]}
    paired = []
    for case in rows:
        first_states = []
        for arm in run["models"]:
            folder = scene_folder(root, arm, case)
            result, acceptance = verify_trace(folder, case, check_case, accept=False)
            if read(folder / "accepted.json") != acceptance:
                raise ValueError(f"Changed episode acceptance at {folder}")
            records[arm].append(result)
            first_states.append(acceptance["first"])
        if any(first != first_states[0] for first in first_states[1:]):
            raise ValueError(f"First actual control request differs across arms: {case['scenario_id']}")
        paired.append({"scenario": case["scenario_id"], "first": first_states[0]})
    for arm in run["models"]:
        card_ids = [read(root / f"worker-{rank:03d}" / f"{arm}.device.json")["uuid"] for rank in range(devices)]
        if len(set(card_ids)) != devices:
            raise ValueError("Physical device assignment is incomplete")
    result = {"status": "HUGSIM_ENGINEERING_INPUT_AND_EXECUTION_ACCEPTED" if run["engineering"]
              else "HUGSIM_STRICT_S0_PAIRED_NATIVE_COMPLETE", "scenarios": len(rows),
              "reconstructions": len({row["reconstruction"] for row in rows}), "devices": devices,
              "arms": {arm: len(data) for arm, data in records.items()},
              "controller": CONTROLLER, "protocol_sha256": sha(root / "protocol.json"), "S0_seed": SEED}
    if not run["engineering"]:
        metrics = ("hdscore", "pdms", "nc", "dac", "ttc", "c", "rc")
        groups, clusters = np.unique([row["reconstruction"] for row in rows], return_inverse=True)
        sample = np.random.default_rng(270995).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
        counts = sample @ np.bincount(clusters)
        native = np.asarray([row["raw_official_scores"]["hdscore"] for row in records["expert"]])
        result["metrics"] = {}
        for arm, data in records.items():
            score = np.asarray([row["raw_official_scores"]["hdscore"] for row in data])
            difference = score - native
            means = (sample @ np.bincount(clusters, weights=difference)) / counts
            result["metrics"][arm] = {key: mean(row["raw_official_scores"][key] for row in data) for key in metrics}
            result["metrics"][arm].update({"delta_native_hd": float(difference.mean()),
                                          "delta_native_hd_95CI": np.quantile(means, [.025, .975]).tolist()})
    write_json(root / "paired-inputs.json", paired)
    write_json(root / "complete.json", result)
    return result


def launch(root):
    import torch

    run = read(root / "protocol.json")
    if any(file_ref(Path(entry["path"])) != entry for entry in run["sources"]):
        raise ValueError("HUGSIM protocol source changed after binding")
    for entry in run["models"].values():
        if "weights" in entry and sha(entry["weights"]) != entry["weights_sha256"]:
            raise ValueError("HUGSIM weights changed after binding")
    rows = case_rows(run)
    count = 1 if run["engineering"] else 16
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(set(devices)) != count or torch.cuda.device_count() != count:
        raise ValueError(f"This HUGSIM plan needs {count} specifically allocated PPU cards")
    progress = None
    if os.getenv("COMPUTE_POOL_RUN_DIR"):
        sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
        from poollib.monitor import progress
    workers = []
    try:
        for rank, device in enumerate(devices):
            command = [sys.executable, "-u", "-B", __file__, "worker", "--out", str(root),
                       "--rank", str(rank), "--world", str(count)]
            with (root / f"rank-{rank:02}.log").open("a") as log:
                workers.append(subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                                stdout=log, stderr=subprocess.STDOUT))
        while True:
            status = [process.poll() for process in workers]
            if any(code not in (None, 0) for code in status):
                raise RuntimeError(f"HUGSIM workers exited with {status}, see rank logs at {root}")
            if progress:
                done = sum((scene_folder(root, arm, case) / "accepted.json").exists()
                           for arm in run["models"] for case in rows)
                progress(done, len(rows) * len(run["models"]), "hugsim-strict")
            if all(code == 0 for code in status):
                break
            sleep(5)
    finally:
        for process in workers:
            if process.poll() is None:
                process.terminate()
        for process in workers:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return collect(root, run, rows, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "launch", "worker"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engineering", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    root = output_path(args.out)
    if args.phase == "prepare":
        root.mkdir(parents=True, exist_ok=False)
        write_json(root / "protocol.json", protocol(args.engineering))
    elif args.phase == "worker":
        worker(root, args.rank, args.world)
    else:
        print(json.dumps(launch(root), sort_keys=True), flush=True)
