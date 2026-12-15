"""Export fixed TUNE-dev policies from visible ego, a frozen K64 menu and optional history VLA."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np

from credit_inertia import (CACHE, DEV, GRID, MODES, Tracker, choose, ctra_reference, identity,
                            load_menu, metadata, publish, read, shift, visible_history)


BETA_NAMES = tuple(f"b{round(beta * 10000):04d}" for beta in GRID)


def worker_init():
    global TRACKER
    TRACKER = Tracker()


def policy_names(modes):
    return ("base", *(f"{mode}-{label}" for mode in modes for label in BETA_NAMES[1:]))


def run_log(indexes):
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

    result = []
    history_state = None
    for i in indexes:
        tick = visible_history(ROWS[i])
        now, previous = tick[-1], tick[-2]
        choices = MENU["ids"][i]
        base = MENU["base"][i]
        states = TRACKER.run(now, TRACKER.vocabulary[choices])
        baseline = choose(base, None, 0)
        alpha = np.full(len(GRID) - 1, baseline, dtype=np.int16)
        picked = {mode: alpha.copy() for mode in ACTIVE_MODES}
        for mode in ACTIVE_MODES:
            if mode == "online-memory":
                if history_state is None or history_state[0].token != previous.token:
                    continue
                old, old_states, old_selected = history_state
                delta = shift(old, now)
                if not delta:
                    continue
                old_idx, inverse = np.unique(old_selected, return_inverse=True)
                matrix = TRACKER.comfort_matrix(old_states[old_idx], states, delta)
                picked[mode] = [choose(base, matrix[j], beta) for j, beta in zip(inverse, GRID[1:], strict=True)]
            else:
                delta = shift(previous, now)
                if not delta or not shift(tick[-3], previous):
                    continue
                if mode == "history-ctra":
                    reference = ctra_reference(tick)
                else:
                    token, action = PAST[VLA_KEYS[i]]
                    if token != previous.token or not 0 <= action < len(TRACKER.vocabulary):
                        raise ValueError("Predicted prior does not belong to the permitted earlier observation")
                    reference = TRACKER.vocabulary[action]
                previous_states = TRACKER.run(previous, reference[None])
                passes = TRACKER.comfort_matrix(previous_states, states, delta)[0]
                picked[mode] = [choose(base, passes, beta) for beta in GRID[1:]]
        if "online-memory" in picked:
            history_state = (now, states, picked["online-memory"])
        locations = np.asarray([baseline, *(j for mode in ACTIVE_MODES for j in picked[mode])])
        plans = choices[locations]
        braking = states[locations, 1:11, StateIndex.ACCELERATION_X].min(axis=1)
        distance = np.linalg.norm(np.diff(states[locations, :, :2], axis=1), axis=-1).sum(axis=1)
        result.append((i, plans, braking, distance, float(now.dynamics[2])))
    return result


def run(args):
    global ROWS, MENU, ACTIVE_MODES, PAST, VLA_KEYS

    ACTIVE_MODES = tuple(mode for mode in MODES if mode in args.mode)
    if not ACTIVE_MODES or len(ACTIVE_MODES) != len(args.mode):
        raise ValueError("Choose non-duplicated registered protocols")
    MENU = load_menu(args.menu)
    data = metadata("TUNE-dev")
    roster = read(DEV)
    tokens = MENU["token"].tolist()
    if tokens != roster["tokens"] or len(tokens) != 1577 or not np.array_equal(MENU["indices"], np.arange(len(tokens))):
        raise ValueError("The frozen full TUNE-dev menu is required")
    ROWS = [data[k] for k in tokens]
    if "history-previous-vla" in ACTIVE_MODES:
        if args.previous_vla is None:
            raise ValueError("Provide the separately accepted history-only previous VLA")
        provenance = read(args.previous_vla / "PASS.json")
        table = args.previous_vla / "previous.npz"
        if (provenance["status"] != "PASS" or provenance["sha256"] != identity(table) or
                provenance["scope"] != "TUNE-dev" or provenance["uses_older_than_current_history"]):
            raise ValueError("The previous plan does not have a complete causal input receipt")
        with np.load(table, allow_pickle=False) as source:
            if source["token"].tolist() != tokens or len(set(source["token"])) != len(tokens):
                raise ValueError("Previous policy menu and current roster differ")
            PAST = {token: (prev, int(action)) for token, prev, action in zip(
                source["token"], source["previous_token"], source["action_id"], strict=True,
            )}
        VLA_KEYS = tokens
    logs = defaultdict(list)
    for i, row in enumerate(ROWS):
        logs[row["log_name"]].append(i)
    groups = [sorted(items, key=lambda i: ROWS[i]["frame_index"]) for items in logs.values()]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(groups)),
                             mp_context=multiprocessing.get_context("fork"), initializer=worker_init) as pool:
        results = [record for block in pool.map(run_log, groups) for record in block]
    results.sort(key=lambda record: record[0])
    if [row[0] for row in results] != list(range(len(tokens))):
        raise ValueError("Missing or duplicated TUNE-dev predictions")
    action = np.stack([r[1] for r in results])
    brake = np.stack([r[2] for r in results])
    distance = np.stack([r[3] for r in results])
    observed_ax = np.asarray([r[4] for r in results])
    names = policy_names(ACTIVE_MODES)
    if action.shape != (len(tokens), len(names)) or not (action[:, :, None] == MENU["ids"][:, None, :]).any(axis=-1).all():
        raise ValueError("A re-ranker proposed a command outside the actual K64")
    np.testing.assert_array_equal(action[:, 0], MENU["chosen"])
    args.output.mkdir(parents=True, exist_ok=True)
    tracker = Tracker()
    spec = []
    for j, name in enumerate(names):
        prediction = args.output / f"{name}.npz"
        np.savez_compressed(prediction, token=np.asarray(tokens), action_id=action[:, j],
                            poses=tracker.vocabulary[action[:, j]].astype(np.float32), interval=0.1)
        spec.append({"name": name, "path": str(prediction), "interval": 0.1})
    publish(args.output / "POLICIES.json", {"policies": spec})
    motion = args.output / "motion.npz"
    np.savez_compressed(motion, token=np.asarray(tokens), name=np.asarray(names), action_id=action,
                        min_ax_first_second=brake, executed_arc_m_4s=distance, observed_ax=observed_ax)
    publish(args.output / "PASS.json", {
        "status": "PASS", "scope": "TUNE-dev", "grid": list(GRID), "modes": list(ACTIVE_MODES),
        "policies": len(names), "token_count": len(tokens), "motion_sha256": identity(motion),
        "base_menu_sha256": identity(args.menu / "menu.npz"), "observation_only": True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--previous-vla", type=Path)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--mode", action="append", required=True, choices=MODES)
    parser.add_argument("--output", type=Path, default=CACHE / "TUNE-dev/predictions")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(CACHE) or args.workers < 1:
        parser.error("Use positive workers and the study's task-local output path")
    run(args)
