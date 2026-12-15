"""Build an independent TRAIN-only 256-action bank and matched candidate menus."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import sklearn
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from features_data import NAVSIM_INDEX, read_json
from features_targets import ROOT as HISTORICAL_ROOT, HistoricalTrainTargets
from matched_data import command_keys, eligible_actions, observed_state, scene_matches
from score_navsim import BINDING, TASK, load_cohort
from score_pack import atomic, digest, encode, read, write_bytes


SEED = 270417
ACTIONS = 256
MENU = 64
HEADING_WEIGHT = 3.0
CONTROL_ACTIONS = 4
CONTROL_CASES = 16


def archive(path, **arrays):
    atomic(path, lambda sink: np.savez(sink, **arrays))


def strata(source, split):
    population = defaultdict(list)
    for index in source.metadata["indices"][split]:
        row = source.metadata["rows"][index]
        if row["global_index"] != index or row["population"] != split:
            raise ValueError(f"Historical source does not match {split} at {index}")
        population[row["session"]].append(index)
    return population


def round_robin(groups, rng, limit, per_group=None):
    orders = [rng.permutation(groups[key])[:per_group] for key in sorted(groups)]
    orders = [orders[index] for index in rng.permutation(len(orders))]
    chosen = [array[rank] for rank in range(max(map(len, orders))) for array in orders if rank < len(array)]
    return np.asarray(chosen[:limit], dtype=np.int64)


def past_state(source, indices):
    """Retrieve aux only, including for TUNE. This path never opens stored GT arrays."""
    indices = np.asarray(indices, dtype=np.int64)
    locations = source.mapping[indices]
    aux = np.empty((len(indices), 24), dtype=np.float32)
    for rank in np.unique(locations[:, 0]):
        if rank < 0:
            raise ValueError("Missing historical aux location")
        folder = HISTORICAL_ROOT / f"rank{rank:03d}"
        proof = read_json(folder / "COMPLETE.json")
        order = np.asarray(proof["indices"], dtype=np.int64)
        values = np.load(folder / "aux.npy", mmap_mode="r", allow_pickle=False)
        selected = locations[:, 0] == rank
        offsets = locations[selected, 1]
        if proof["rank"] != rank or values.shape != (len(order), 24) or not np.array_equal(order[offsets], indices[selected]):
            raise ValueError(f"Historical state and scene indices disagree at {folder}")
        aux[selected] = values[offsets]
    return aux


def embedded(poses):
    heading = poses[..., 2]
    return np.concatenate((poses[..., :2], HEADING_WEIGHT * np.sin(heading)[..., None],
                           HEADING_WEIGHT * (np.cos(heading) - 1)[..., None]), axis=-1).reshape(-1, 32)


def trained_bank(source, groups, seed, fit_per_session):
    fit_indices = round_robin(groups, np.random.default_rng(seed), None, fit_per_session)
    fit = source.batch(fit_indices)
    if not np.isfinite(fit["gt"]).all() or not np.isfinite(fit["aux"]).all():
        raise ValueError("Nonfinite TRAIN data in action vocabulary fit")
    positions = embedded(fit["gt"])
    algorithm = MiniBatchKMeans(n_clusters=ACTIONS, random_state=seed, n_init=3, max_iter=100, batch_size=1024)
    with threadpool_limits(limits=1):
        algorithm.fit(positions)
        assigned = algorithm.predict(positions)
    medoids = []
    used = set()
    fallback = []
    for cluster, center in enumerate(algorithm.cluster_centers_):
        scoped = np.flatnonzero(assigned == cluster)
        for pool in (scoped, np.arange(len(positions))):
            distances = np.square(positions[pool] - center).sum(axis=1)
            for candidate in pool[np.argsort(distances, kind="stable")]:
                key = fit["gt"][candidate].tobytes()
                if key not in used:
                    medoids.append(candidate)
                    used.add(key)
                    break
            if len(medoids) > cluster:
                if pool is not scoped:
                    fallback.append(cluster)
                break
    if len(medoids) != ACTIONS:
        raise ValueError("Failed to find 256 distinct real TRAIN exemplars")
    indices = fit_indices[medoids]
    poses = fit["gt"][medoids]
    bank = {"poses": poses, "expert_indices": indices,
            "expert_tokens": np.asarray([source.metadata["rows"][i]["token"] for i in indices], dtype="U16"),
            "expert_aux": fit["aux"][medoids], "fit_indices": fit_indices,
            "cluster_count": np.bincount(assigned, minlength=ACTIONS), "interval": np.asarray(0.5)}
    nearest = cdist(positions, embedded(poses)).argmin(axis=1)
    ade = np.linalg.norm(fit["gt"][..., :2] - poses[nearest, :, :2], axis=-1).mean(axis=-1)
    receipt = {"seed": seed, "sklearn": sklearn.__version__, "numpy": np.__version__,
               "algorithm": "MiniBatchKMeans followed by nearest distinct real expert per cluster",
               "kmeans_parameters": algorithm.get_params(), "fit_scenes": len(fit_indices), "fit_sessions": len(groups),
               "fit_per_session_cap": fit_per_session, "fallback_clusters": fallback, "heading_weight_m": HEADING_WEIGHT,
               "fit_indices_sha256": sha256(fit_indices.tobytes()).hexdigest(), "fit_gt_sha256": sha256(fit["gt"].tobytes()).hexdigest(),
               "fit_xy_ade_m_percentiles_50_95_99": np.percentile(ade, [50, 95, 99]).tolist()}
    return bank, receipt


def matched_panel(source, groups, pair_count, seed):
    candidates = round_robin(groups, np.random.default_rng(seed + 1), min(source.indices.size, pair_count * 12))
    aux = past_state(source, candidates)
    sessions = np.asarray([source.metadata["rows"][i]["session"] for i in candidates])
    matches, distances = scene_matches(aux, sessions, count=32)
    used = np.zeros(len(candidates), dtype=bool)
    pairs = []
    residuals = []
    for left, ranking in enumerate(matches):
        if used[left]:
            continue
        for rank, right in enumerate(ranking):
            if right >= 0 and not used[right]:
                used[[left, right]] = True
                pairs.append((left, right))
                residuals.append(distances[left, rank])
                break
        if len(pairs) == pair_count:
            break
    if len(pairs) != pair_count:
        raise ValueError(f"Found only {len(pairs)} distinct cross-session pairs out of {pair_count}")
    endpoints = np.asarray(pairs)
    if np.any(sessions[endpoints[:, 0]] == sessions[endpoints[:, 1]]):
        raise ValueError("Paired training scenes share a recording")
    commands = command_keys(aux)
    if np.any(commands[endpoints[:, 0]] != commands[endpoints[:, 1]]):
        raise ValueError("Paired training scenes have incompatible route commands")
    indices = candidates[endpoints].reshape(-1)
    panels = source.batch(indices)
    return panels["index"], panels["aux"], panels["gt"], np.asarray(residuals, dtype=np.float32)


def global_coverage(selected, distances, count):
    minimum = distances[selected].min(axis=0)
    minimum[selected] = -np.inf
    covered = []
    for _ in range(count):
        new = int(np.argmax(minimum))
        covered.append(new)
        minimum = np.minimum(minimum, distances[new])
        minimum[new] = -np.inf
    return covered


def menus(train_aux, train_gt, tune_aux, poses):
    action_id = np.arange(len(poses))
    shape = embedded(poses)
    distance = cdist(shape, shape)
    train_orders = eligible_actions(train_aux, poses, len(poses))
    tune_orders = eligible_actions(tune_aux, poses, len(poses))
    expert_orders = cdist(embedded(train_gt), shape).argsort(axis=-1, kind="stable")
    train_menus = []
    train_origin = []
    for first in range(0, len(train_aux), 2):
        last = first + 1
        ranks = np.argsort(train_orders[[first, last]], axis=-1)
        near = np.lexsort((action_id, ranks.sum(axis=0), ranks.max(axis=0)))[:32].tolist()
        coverage = global_coverage(near, distance, 16)
        chosen = set(near + coverage)
        expert = []
        sides = []
        for _ in range(8):
            for side, order in enumerate(expert_orders[[first, last]]):
                candidate = next(int(i) for i in order if i not in chosen)
                chosen.add(candidate)
                expert.append(candidate)
                sides.append(2 + side)
        ids = near + coverage + expert
        train_menus.extend((ids, ids))
        origins = [0] * 32 + [1] * 16 + sides
        train_origin.extend((origins, origins))
    tune_menus = []
    for order in tune_orders:
        near = order[:32].tolist()
        coverage = global_coverage(near, distance, 16)
        unseen = set(near + coverage)
        extra = [int(i) for i in order if i not in unseen][:16]
        tune_menus.append(near + coverage + extra)
    ids = {"TRAIN": np.asarray(train_menus, dtype=np.int32), "TUNE": np.asarray(tune_menus, dtype=np.int32)}
    if any(array.shape[1] != MENU or any(len(set(row)) != MENU for row in array) for array in ids.values()):
        raise ValueError("Bad candidate menu shape or duplicates")
    if not np.array_equal(ids["TRAIN"][::2], ids["TRAIN"][1::2]):
        raise ValueError("Actual TRAIN pair endpoints do not have the same menu")
    origin = {"TRAIN": np.asarray(train_origin, dtype=np.int8),
              "TUNE": np.tile([0] * 32 + [1] * 16 + [4] * 16, (len(tune_menus), 1)).astype(np.int8)}
    return ids, origin


def make_controls(train_tokens, train_sessions, train_aux, train_menus):
    commands = command_keys(train_aux)[::2]
    state = observed_state(train_aux)[::2]
    pair_count = len(train_tokens) // 2
    rows = []
    quartet = []
    shared_ids = []
    used = set()
    for a in range(pair_count):
        if a in used:
            continue
        alternatives = np.flatnonzero(commands == commands[a])
        alternatives = alternatives[np.argsort(np.linalg.norm(state[alternatives] - state[a], axis=-1), kind="stable")]
        for b in alternatives:
            physical = (2*a, 2*a+1, 2*int(b), 2*int(b)+1)
            if b == a or b in used or len(set(train_sessions[list(physical)])) != 4:
                continue
            shared = np.intersect1d(train_menus[2*a, :48], train_menus[2*b, :48])
            if len(shared) < CONTROL_ACTIONS:
                continue
            selected = shared[np.linspace(0, len(shared)-1, num=CONTROL_ACTIONS, dtype=int)][::-1]
            for row in physical:
                rows.append(row)
                shared_ids.append(selected)
            quartet.append(physical)
            used.update((a, int(b)))
            break
        if len(rows) >= CONTROL_CASES * 2:
            break
    if not quartet:
        raise ValueError("No eligible four-recording mismatch controls with four shared actions")
    return {"tokens": train_tokens[rows], "candidate_ids": np.asarray(shared_ids, dtype=np.int32),
            "rows": np.asarray(rows), "quartets": np.asarray(quartet)}


def panel_identity(source, indices, split, cohort):
    rows = [source.metadata["rows"][i] for i in indices]
    tokens = np.asarray([r["token"] for r in rows], dtype="U16")
    if len(set(tokens)) != len(tokens) or any(r["population"] != split or r["token"] not in cohort for r in rows):
        raise ValueError(f"Bad panel identity for {split}")
    return tokens, np.asarray([r["session"] for r in rows]), np.asarray([r["log_name"] for r in rows])


def prep(args):
    target = args.output.resolve()
    if not target.is_relative_to(TASK) or target == TASK or target.exists():
        raise ValueError("Choose a new output directory under this task")
    source = HistoricalTrainTargets()
    groups = {split: strata(source, split) for split in ("TRAIN", "TUNE")}
    if groups["TRAIN"].keys() & groups["TUNE"].keys():
        raise ValueError("TRAIN/TUNE recording sessions overlap")
    bank, fit = trained_bank(source, groups["TRAIN"], args.seed, args.fit_per_session)
    train_index, train_aux, train_gt, pair_distance = matched_panel(source, groups["TRAIN"], args.train_pairs, args.seed)
    tune_index = round_robin(groups["TUNE"], np.random.default_rng(args.seed + 2), args.tune_scenes)
    if len(tune_index) != args.tune_scenes:
        raise ValueError("Requested TUNE panel exceeds the frozen split")
    tune_aux = past_state(source, tune_index)
    binding = read(BINDING)
    panels = {}
    for split, indices, aux in (("TRAIN", train_index, train_aux), ("TUNE", tune_index, tune_aux)):
        tokens, sessions, logs = panel_identity(source, indices, split, load_cohort(binding, split))
        panels[split] = dict(tokens=tokens, sessions=sessions, logs=logs, indices=indices, aux=aux)
    ids, origin = menus(train_aux, train_gt, tune_aux, bank["poses"])
    for split in panels:
        panels[split].update(candidate_ids=ids[split], menu_origin=origin[split])
    panels["TRAIN"].update(gt=train_gt, pair_id=np.repeat(np.arange(args.train_pairs), 2),
                           pair_side=np.tile([0, 1], args.train_pairs), pair_distance=np.repeat(pair_distance, 2))
    train_control = make_controls(panels["TRAIN"]["tokens"], panels["TRAIN"]["sessions"], train_aux, ids["TRAIN"])
    tune_control_rows = np.arange(min(CONTROL_CASES, len(tune_aux)))
    tune_control = {"tokens": panels["TUNE"]["tokens"][tune_control_rows], "rows": tune_control_rows,
                    "candidate_ids": ids["TUNE"][tune_control_rows][:, [63, 48, 32, 0]]}

    target.mkdir(parents=True, exist_ok=False)
    archive(target / "BANK.npz", **bank)
    files = {}
    shards = {}
    for split, parts in (("TRAIN", args.train_shards), ("TUNE", args.tune_shards)):
        p = panels[split]
        archive(target / f"{split}.npz", **p)
        control = train_control if split == "TRAIN" else tune_control
        archive(target / f"{split}-controls.npz", **control)
        groups = np.arange(len(p["tokens"])) if split == "TUNE" else np.arange(len(p["tokens"]) // 2)
        names = []
        for shard_id, selection in enumerate(np.array_split(groups, parts)):
            rows = selection if split == "TUNE" else np.column_stack((2 * selection, 2 * selection + 1)).reshape(-1)
            name = f"{split}-{shard_id:02d}.npz"
            archive(target / name, tokens=p["tokens"][rows], candidate_ids=p["candidate_ids"][rows])
            names.append({"name": name, "count": len(rows), "row_start": int(rows[0]), "row_stop": int(rows[-1]) + 1})
        shards[split] = names
    for item in target.glob("*.npz"):
        files[item.name] = digest(item)
    states = observed_state(train_aux).reshape(-1, 2, 8)
    residuals = np.abs(states[:, 0] - states[:, 1])
    summary = {
        "status": "prepared", "bank": fit, "files_sha256": files, "score_shards": shards,
        "train_pairs": args.train_pairs, "train_sessions": len(set(panels["TRAIN"]["sessions"])),
        "tune_scenes": args.tune_scenes, "tune_sessions": len(set(panels["TUNE"]["sessions"])),
        "train_pair_distance_percentiles_50_95_99": np.percentile(pair_distance, [50, 95, 99]).tolist(),
        "train_pair_speed_gap_m_s_percentiles_50_95_99": np.percentile(residuals[:, 0], [50, 95, 99]).tolist(),
        "train_pair_yaw_rate_gap_rad_s_percentiles_50_95_99": np.percentile(residuals[:, 4], [50, 95, 99]).tolist(),
        "menu_origin": {"0": "observed kinematics", "1": "farthest-first global geometry", "2": "TRAIN first expert", "3": "TRAIN second expert", "4": "extra observed kinematics"},
        "train_control_quartets": len(train_control["quartets"]), "tune_control_rows": len(tune_control_rows),
        "control_actions_per_scene": CONTROL_ACTIONS, "binding_sha256": sha256(binding).hexdigest(),
        "source_files_sha256": {str(p): digest(p) for p in (NAVSIM_INDEX, HISTORICAL_ROOT / "COMPLETE.json",
                                 HISTORICAL_ROOT / "mapping.npy", Path(__file__), TASK / "src/matched_data.py",
                                 TASK / "src/features_targets.py", TASK / "src/score_candidates.py")},
    }
    write_bytes(target / "complete.json", encode(summary))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--fit-per-session", type=int, default=128)
    parser.add_argument("--train-pairs", type=int, default=2048)
    parser.add_argument("--tune-scenes", type=int, default=512)
    parser.add_argument("--train-shards", type=int, default=2)
    parser.add_argument("--tune-shards", type=int, default=1)
    args = parser.parse_args()
    if args.fit_per_session < 4 or not 1 <= args.train_shards <= args.train_pairs or not 1 <= args.tune_shards <= args.tune_scenes:
        parser.error("Invalid fit, support panel or shard size")
    prep(args)


if __name__ == "__main__":
    main()
