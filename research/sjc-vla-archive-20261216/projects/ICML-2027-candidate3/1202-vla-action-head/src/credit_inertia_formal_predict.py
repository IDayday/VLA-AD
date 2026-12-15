"""Apply fixed development weights to the complete confirmation and formal targets."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np

from credit_inertia import CACHE, MODES, SOURCE, Tracker, choose, ctra_reference, identity, load_menu, publish, read, shift
from credit_inertia_ec import strict_mask, write as write_ec
from credit_inertia_formal_data import SCOPES, SELECTED, frame_window, locked, population, vehicle_schedule


POLICIES = ("base", *MODES)


def initialize():
    global TRACKER
    TRACKER = Tracker()


def chain(work):
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

    records = []
    previous_online = None
    for i in work:
        row = ROWS[i]
        _, frames = frame_window(row)
        ticks, history_ready = vehicle_schedule(row, frames)
        prior, current = ticks[-2:]
        scores, proposals = MENU["base"][i], MENU["ids"][i]
        states = TRACKER.run(current, TRACKER.vocabulary[proposals])
        base = choose(scores, None, 0.0)
        index = [base, base, base, base]
        references = [False] * len(POLICIES)
        if BETAS["online-memory"] and previous_online is not None:
            earlier, plan = previous_online
            expected = row.get("allowed_memory_predecessor", prior.token)
            k = shift(earlier, current) if earlier.token == prior.token == expected else 0
            if k:
                compatibility = TRACKER.comfort_matrix(plan[None], states, k)[0]
                index[1] = choose(scores, compatibility, BETAS["online-memory"])
                references[1] = True
        previous_online = (current, states[index[1]])
        passes, valid = strict_mask(TRACKER, ticks, states, int(PREVIOUS[i]), PREVIOUS_TOKENS[i], history_ready)
        if history_ready:
            k = shift(prior, current)
            if BETAS["history-ctra"]:
                ref = TRACKER.run(prior, ctra_reference(ticks)[None])
                index[2] = choose(scores, TRACKER.comfort_matrix(ref, states, k)[0], BETAS["history-ctra"])
                references[2] = True
            if BETAS["history-previous-vla"] and valid:
                index[3] = choose(scores, passes, BETAS["history-previous-vla"])
                references[3] = True
        trajectory = states[index]
        acceleration = trajectory[:, 1:11, StateIndex.ACCELERATION_X].min(axis=1)
        motion = np.linalg.norm(np.diff(trajectory[:, :, :2], axis=1), axis=-1).sum(axis=1)
        records.append((i, proposals[index], acceleration, motion, current.dynamics[2], references, passes, valid))
    return records


def prepare(args):
    global MENU, ROWS, BETAS, PREVIOUS, PREVIOUS_TOKENS

    rule, selection = locked()
    ROWS = population(args.scope)
    BETAS = {mode: selection["policies"][mode]["beta"] for mode in MODES}
    menu_dir = SOURCE / args.scope
    MENU = load_menu(menu_dir)
    tokens = [row["token"] for row in ROWS]
    if MENU["token"].tolist() != tokens or not np.array_equal(MENU["indices"], np.arange(len(tokens))):
        raise ValueError("Actual K64 menu row order differs from the registered official population")
    previous_dir = args.output.parent / "previous"
    record = read(previous_dir / "PASS.json")
    previous = previous_dir / "previous.npz"
    if (record["status"], record["scope"], record["sha256"], record["formal_weights_sha256"],
            record["history_only"], record["fixture"]) != (
            "PASS", args.scope, identity(previous), identity(SELECTED), True, False):
        raise ValueError("Historical read-only predictions differ from the pre-registered cue contract")
    with np.load(previous, allow_pickle=False) as src:
        if src["token"].tolist() != tokens or np.any((src["action_id"] < -1) | (src["action_id"] >= 8192)):
            raise ValueError("Malformed historical proposal archive")
        PREVIOUS, PREVIOUS_TOKENS = src["action_id"], src["previous_token"]
    groups = defaultdict(list)
    for i, row in enumerate(ROWS):
        groups[row["chain"]].append(i)
    ordered = [sorted(indexes, key=lambda i: ROWS[i]["step"]) for indexes in groups.values()]
    if args.scope == "NAVHARD" and (len(ordered) != 2956 or any(len(i) != 2 for i in ordered)):
        raise ValueError("NavHard memory was not explicitly reset at each official branch")
    with ProcessPoolExecutor(max_workers=min(args.workers, len(ordered)), initializer=initialize,
                             mp_context=multiprocessing.get_context("fork")) as pool:
        results = sorted((row for group in pool.map(chain, ordered, chunksize=4) for row in group), key=lambda row: row[0])
    if [row[0] for row in results] != list(range(len(tokens))):
        raise ValueError("Missing or duplicated official K64 commands")
    action = np.stack([row[1] for row in results])
    accel = np.stack([row[2] for row in results])
    motion = np.stack([row[3] for row in results])
    obs = np.asarray([row[4] for row in results])
    refs = np.stack([row[5] for row in results])
    passes = np.stack([row[6] for row in results])
    support = np.asarray([row[7] for row in results])
    np.testing.assert_array_equal(action[:, 0], MENU["chosen"])
    if not (MENU["ids"][:, None, :] == action[:, :, None]).any(axis=2).all():
        raise ValueError("Inertial re-ranking changed the fixed K64 action budget")
    args.output.mkdir(parents=True, exist_ok=True)
    tracker = Tracker()
    policies = []
    for j, name in enumerate(POLICIES):
        path = args.output / f"{name}.npz"
        np.savez_compressed(path, token=np.asarray(tokens), action_id=action[:, j],
                            poses=tracker.vocabulary[action[:, j]].astype(np.float32), interval=0.1)
        policies.append({"name": name, "path": str(path), "interval": 0.1})
    publish(args.output / "POLICIES.json", {"policies": policies})
    diag = args.output / "motion.npz"
    np.savez_compressed(diag, token=np.asarray(tokens), policy=np.asarray(POLICIES), action_id=action,
                        min_ax_first_second=accel, executed_arc_m_4s=motion, observed_ax=obs, used_reference=refs)
    ec_folder = args.output.parent / "strict-ec"
    write_ec(ec_folder, args.scope, MENU["ids"], passes, support, tokens, PREVIOUS_TOKENS,
             PREVIOUS, menu_dir / "menu.npz", previous)
    report = {"status": "PASS", "scope": args.scope, "rows": len(tokens), "chains": len(groups),
              "formal_weights_sha256": identity(SELECTED), "protocol_manifest_sha256": rule["panels"][args.scope]["manifest_sha256"],
              "motion_sha256": identity(diag), "menu_sha256": identity(menu_dir / "menu.npz"),
              "history_receipt_sha256": identity(previous_dir / "PASS.json"),
              "strict_ec_receipt_sha256": identity(ec_folder / "PASS.json"),
              "reference_support": dict(zip(POLICIES, refs.sum(axis=0).tolist(), strict=True))}
    publish(args.output / "PASS.json", report)
    print(f"{args.scope} accepted {len(tokens)} exact K64 choices from {len(groups)} isolated observation chains", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=SCOPES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=36)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(CACHE) or not 1 <= args.workers <= 56:
        parser.error("Use task-local output and at most 56 CPU workers")
    prepare(args)
