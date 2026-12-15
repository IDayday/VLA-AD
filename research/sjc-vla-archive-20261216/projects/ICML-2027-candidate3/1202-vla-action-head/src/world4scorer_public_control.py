"""Official and standard four-slot World4Scorer selection from released, per-frame proposals."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

from credit_inertia import TASK, identity, publish, read
from credit_inertia_agentinput_export import load_arrays, pack
from tracking_geometry import activate_runtime
from world4scorer_public import EVIDENCE, ROOT, UPSTREAM


POLICIES = ("base", "online", "window-1", "window-2", "window-3")
OBSERVED_SECONDS = .5
TRACKED_SECONDS = .1
LAMBDA = 1.


def risk(score, bits):
    return np.asarray(score, dtype=np.float64) + LAMBDA * np.log(.99 * bits.astype(np.float64) + .01)


class Rollout:
    def __init__(self):
        from navsim.common.dataclasses import Trajectory
        from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

        self.track = TrajectorySampling(num_poses=40, interval_length=TRACKED_SECONDS)
        self.sam = TrajectorySampling(num_poses=8, time_horizon=4., interval_length=OBSERVED_SECONDS)
        self.simulate = PDMSimulator(self.track)
        self.trajectory = Trajectory
        self.absolute = transform_trajectory
        self.sample = get_trajectory_as_array
        self.ec = ego_is_two_frame_extended_comfort

    def commands(self, ego, proposals, reference=None):
        rows = [self.sample(self.absolute(self.trajectory(np.asarray(path, dtype=np.float32), self.sam), ego),
                            self.track, ego.time_point) for path in proposals]
        if reference is None:
            return self.simulate.simulate_proposals(np.stack(rows), ego)
        initial = self.sample(reference, self.track, ego.time_point)
        return self.simulate.simulate_proposals(np.stack([initial, *rows]), ego)[1:]

    def comparison(self, previous, current, steps):
        if not 1 <= steps < current.shape[1]:
            raise ValueError("Native EC needs a positive overlapping temporal interval")
        current = current[:, :-steps]
        previous = np.repeat(previous[None, steps:], len(current), axis=0)
        return self.ec(current, previous, np.arange(current.shape[1]) * TRACKED_SECONDS)

    def local(self, observations, available, proposals):
        from navsim.common.dataclasses import EgoStatus
        from navsim.planning.scenario_builder.navsim_scenario_utils import ego_status_to_ego_state
        from nuplan.common.actor_state.state_representation import TimePoint
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

        choices = {}
        for slot in np.flatnonzero(available):
            state = observations[slot]
            ego = EgoStatus(state[:3].astype(np.float64), state[3:5], state[5:7], state[7:11], True)
            initial = ego_status_to_ego_state(ego, get_pacifica_parameters(), TimePoint(int(slot) * 500_000))
            choices[slot] = self.commands(initial, proposals[slot])
        return choices


def window_choices(rollout, local, available, proposals, base, chosen):
    states = rollout.local(local, available, proposals)
    # Each depth starts with the frozen base choice at the earliest contiguous observed slot.
    first = 3
    while first > 0 and available[first - 1]:
        first -= 1
    output, depth_used = [], []
    passes = np.ones((3, 64), dtype=bool)
    for depth in (1, 2, 3):
        start = max(first, 3 - depth)
        action = chosen[start]
        for slot in range(start + 1, 4):
            bits = rollout.comparison(states[slot - 1][action], states[slot], steps=5)
            action = int(risk(base[slot], bits).argmax())
            if slot == 3:
                passes[depth - 1] = bits
        output.append(action)
        depth_used.append(3 - start)
    return output, depth_used, passes


def initialize():
    global ROLLOUT
    ROLLOUT = Rollout()


def native_chain(ids):
    import pandas as pd
    from navsim.common.enums import SceneFrameType
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    from score import load_cache, verify_cache_identity

    sims, records, stock = {}, {}, {}
    tokens = MENU["token"]
    report = {}
    for k in ids:
        token = tokens[k]
        log_name, location = PATHS[token]
        cache = load_cache(location)
        verify_cache_identity(cache, "v2.2", log_name, token)
        observed, available, candidates, base, chosen = (MENU[field][k] for field in
                                                        ("local", "available", "proposals", "base", "chosen"))
        sims[k] = ROLLOUT.commands(cache.ego_state, candidates[3], cache.trajectory)
        is_original = cache.scene_type == SceneFrameType.ORIGINAL
        clock = float(cache.timepoint.time_s)
        records[k] = (str(token), cache.log_name, clock, cache.scene_type)
        old, used, ec = window_choices(ROLLOUT, observed, available, candidates, base, chosen)
        baseline = int(chosen[3])
        report[k] = {"selected": [baseline, baseline, *old], "depth": used, "window_ec": ec,
                     "online_available": False, "official_max_state_error": None}
        if k < 4:
            check = ROLLOUT.commands(cache.ego_state, candidates[3, baseline:baseline + 1], cache.trajectory)
            error = float(np.abs(check[0] - sims[k][baseline]).max())
            if error > 1e-9:
                raise ValueError("World4Scorer has different official simulated single and menu execution")
            report[k]["official_max_state_error"] = error
        if AUDIT:
            stock[str(token)] = {"log_name": cache.log_name, "time_s": clock, "orig": bool(is_original), "cand_sims": sims[k]}
    table = pd.DataFrame(records.values(), columns=("token", "log_name", "start_time", "frame_type"))
    pair = infer_start_adjacent_mapping(table)
    inverse = {item: k for k, (item, *_others) in records.items()}
    for i in sorted(ids, key=lambda j: (records[j][1], records[j][2])):
        previous_token = pair.get(records[i][0])
        if previous_token is None:
            continue
        old = inverse[previous_token]
        steps = round((records[i][2] - records[old][2]) / TRACKED_SECONDS)
        past_choice = report[old]["selected"][1]
        passes = ROLLOUT.comparison(sims[old][past_choice], sims[i], steps)
        report[i]["selected"][1] = int(risk(MENU["base"][i, 3], passes).argmax())
        report[i]["online_available"] = True
    return report, stock


def reference_replay(folder, menu, sims, selected):
    """Invoke the untouched author reranker on the same audit rows and compare both policies independently."""
    stock = folder / "stock-audit"
    stock.mkdir(exist_ok=True)
    dump, sim_folder = stock / "pool.pkl", stock / "sims"
    sim_folder.mkdir(exist_ok=True)
    with dump.open("wb") as out:
        pickle.dump({token: {"proposals": menu["proposals"][i, 3], "pdm_score": menu["base"][i, 3],
                              "chosen_idx": int(menu["chosen"][i, 3])}
                     for i, token in enumerate(menu["token"].tolist())}, out)
    with (sim_folder / "shard_0.pkl").open("wb") as out:
        pickle.dump(sims, out)
    native = Path(sys.modules["navsim"].__file__).resolve().parents[1]
    nuplan = Path(sys.modules["nuplan"].__file__).resolve().parents[1]
    search = [str(native), str(nuplan), *sys.path]
    import os

    subprocess.run([sys.executable, "-B", str(UPSTREAM / "tools/inertial_reranking/rerank.py"),
                    "--pool", str(dump), "--sims-dir", str(sim_folder), "--out-dir", str(stock)],
                   env={**os.environ, "PYTHONPATH": ":".join(search)}, check=True)
    for j in (0, 1):
        with (stock / f"sub_lam{j}.pkl").open("rb") as source:
            prediction, = pickle.load(source)["predictions"]
        for i, token in enumerate(menu["token"]):
            np.testing.assert_array_equal(prediction[token].poses, menu["proposals"][i, 3, selected[i, j]])


def run(scope, workers):
    global PATHS, MENU, AUDIT

    activate_runtime("v2.2", ROOT / "score-runtime")
    sys.path.insert(0, str(TASK / "src/native"))
    from score import population

    folder = ROOT / scope
    source = folder / "requests.npz"
    receipt = read(folder / "PASS.json")
    if receipt["status"] != "PASS" or receipt["scope"] != scope or receipt["data_sha256"] != identity(source):
        raise ValueError("World4Scorer must use each verified independent current observation")
    MENU = load_arrays(source)
    PATHS, _, _ = population("TEST", "v2.2")
    AUDIT = scope in ("fixture", "gate")
    by_log = defaultdict(list)
    for i, token in enumerate(MENU["token"]):
        by_log[PATHS[token][0]].append(i)
    if workers == 1:
        initialize()
        output = list(map(native_chain, by_log.values()))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(by_log)), initializer=initialize,
                                 mp_context=multiprocessing.get_context("fork")) as pool:
            output = list(pool.map(native_chain, by_log.values()))
    joined = {i: value for records, _ in output for i, value in records.items()}
    if set(joined) != set(range(receipt["rows"])):
        raise ValueError("Unmatched original source membership during physical replay")
    items = [joined[i] for i in range(len(joined))]
    actions = np.stack([one["selected"] for one in items]).astype(np.int16)
    np.testing.assert_array_equal(actions[:, 0], MENU["chosen"][:, 3])
    window_depths = np.stack([one["depth"] for one in items])
    old_support = np.asarray([one["online_available"] for one in items])
    valid = np.abs(window_depths).max(axis=0) > 0
    if not valid.all():
        raise ValueError("Fixture has no physically valid history slot")
    if AUDIT:
        reference_replay(folder, MENU, {k: v for _, rows in output for k, v in rows.items()}, actions)
    destination = folder / "predictions"
    destination.mkdir(exist_ok=True)
    manifest = []
    for j, name in enumerate(POLICIES):
        path = destination / f"{name}.npz"
        poses = MENU["proposals"][np.arange(len(actions)), 3, actions[:, j]]
        pack(path, token=MENU["token"], poses=poses, action_id=actions[:, j], interval=OBSERVED_SECONDS)
        manifest.append({"name": name, "path": str(path), "interval": OBSERVED_SECONDS})
    publish(destination / "POLICIES.json", {"policies": manifest})
    debug = destination / "routing.npz"
    pack(debug, token=MENU["token"], action_id=actions, names=np.array(POLICIES), online_has_reference=old_support,
         window_depth=window_depths, window_ec=np.stack([item["window_ec"] for item in items]),
         sensor_availability=MENU["available"])
    report = {"status": "PASS", "scope": scope, "rows": len(joined), "online_refs": int(old_support.sum()),
              "expected_shape": [64, 8, 3], "lambda": LAMBDA, "command_dt_s": OBSERVED_SECONDS,
              "tracker_dt_s": TRACKED_SECONDS, "changes_from_base": dict(zip(POLICIES,
              (actions != actions[:, :1]).sum(axis=0).tolist(), strict=True)),
              "full_support_depths": [int((window_depths[:, i] == i + 1).sum()) for i in range(3)],
              "stock_original_lam0_lam1_actions_exact": AUDIT,
              "max_checked_native_state_error": max(item["official_max_state_error"] or 0 for item in items),
              "checked_native_replays": sum(item["official_max_state_error"] is not None for item in items),
              "routing_sha256": identity(debug), "source_sha256": receipt["data_sha256"],
              "policy_manifest_sha256": identity(destination / "POLICIES.json"),
              "strict_local_inputs": "four-camera slots, local SE2 poses, observed body dynamics, fixed cadence",
              "original_online_private_inputs": "true native start-state and same-log official timepoint only"}
    publish(destination / "PASS.json", report)
    print(f"World4Scorer {scope}: validated {len(items)} menus, {old_support.sum()} online references", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=("fixture", "gate", "full"), required=True)
    p.add_argument("--workers", type=int, default=40)
    a = p.parse_args()
    if not 1 <= a.workers <= 56:
        p.error("Use at most 56 allocated CPU workers")
    run(a.scope, a.workers)
