"""Build TRAIN-only direct-policy direction menus without consulting any score."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys
from time import monotonic
from uuid import uuid4

import numpy as np
from scipy.spatial import cKDTree
import torch

from alpasim_contract import digest, read, write
from corpus import digest_strings
from direction_probe_geometry import AXES, FrozenActor, candidate_names, build_menus, dynamics, geometry, historical_curvature
from features_data import NAVSIM_INDEX, TASK
from matched_data import command_keys, observed_state


FULL = TASK / "runtime/corpus-full/TRAIN"
FIT_ORIGIN = TASK / "runtime/corpus-pilot/TRAIN"
RUN = TASK / "runs/pilot-v1/within-s1"
PAIR_SCALES = np.array([1.5, .7, 1.3, 1.3, .12, .6, 1.6, .14])
HISTORY_BIN = np.array([-.06, -.025, -.01, .01, .025, .06])
NOMINAL_SCALES = np.array([1.0, 1.0, 1.2, .025, .025, .025, 3.0, .02])


def local(path, prefix="runtime"):
    path = Path(path).resolve()
    root = TASK / prefix
    if not path.is_relative_to(root) or path == root or not path.relative_to(root).parts[0].startswith("direction_probe"):
        raise ValueError(f"Use {prefix}/direction_probe* inside this task")
    return path


def shape_stats(values):
    flat = np.asarray(values).ravel()
    if not len(flat) or not np.isfinite(flat).all():
        raise ValueError("Cannot summarize empty/nonfinite observations")
    points = np.quantile(flat, [0, .5, .9, 1])
    return {"count": len(flat), "mean": float(flat.mean()), "min": float(points[0]), "median": float(points[1]),
            "p90": float(points[2]), "max": float(points[3])}


def load_observations():
    full = {k: np.load(FULL / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in ("session", "log", "frame", "token", "index", "aux", "z", "mask")}
    pilot = {k: np.load(FIT_ORIGIN / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in ("session", "log", "token", "index")}
    cap = read(RUN / "complete.json")
    current, trained = read(FULL / "complete.json"), read(FIT_ORIGIN / "complete.json")
    if (cap["status"] != "complete" or cap["config"]["corpus"] != "runtime/corpus-pilot" or cap["training"] != trained
            or cap["config"]["init"] is not None or cap["training"]["rows"] != 12288 or not current["is_full"]
            or current["plan_sha256"] != trained["plan_sha256"]):
        raise ValueError("The frozen pilot training exposure is not the declared 12288-row TRAIN snapshot")
    for info, table in ((current, full), (trained, pilot)):
        if info["split"] != "TRAIN" or len(set(table["token"])) != info["rows"] or digest_strings(table["token"]) != info["token_sha256"]:
            raise ValueError("Unexpected TRAIN snapshot or duplicate token")
    rows = np.searchsorted(full["index"], pilot["index"])
    for name in pilot:
        if not np.array_equal(full[name][rows], pilot[name]):
            raise ValueError("Pilot and full TRAIN snapshots disagree on exact scene identity")
    for name in ("direct_actor.py", "action_head.py"):
        if cap["sources"][name] != digest(TASK / "src" / name):
            raise ValueError(f"Actor implementation changed since the frozen pilot: {name}")
    if (full["z"].shape != (current["rows"], 64, 384) or full["z"].dtype != np.uint16
            or full["aux"].shape != (current["rows"], 24) or full["mask"].shape != (current["rows"], 64)):
        raise ValueError("Unexpected direct policy feature dimensions")
    return full, pilot


def split_sessions(full, pilot, conf, rng):
    allowed = np.flatnonzero(~np.isin(full["session"], pilot["session"]) & ~np.isin(full["log"], pilot["log"]))
    sessions = rng.permutation(np.unique(full["session"][allowed]))
    count = conf["fit_sessions"]
    fit = allowed[np.isin(full["session"][allowed], sessions[:count])]
    evaluation = allowed[np.isin(full["session"][allowed], sessions[count:])]
    if count < 4 or len(sessions) - count < 4 or set(full["log"][fit]) & set(full["log"][evaluation]):
        raise ValueError("Independent fitting and mechanism holdout require disjoint sessions AND logs")
    groups = {"pilot_sessions_excluded": np.unique(pilot["session"]).tolist(), "available_rows": len(allowed),
              "fit_sessions": sorted(sessions[:count].tolist()), "probe_sessions": sorted(sessions[count:].tolist()),
              "fit_rows_before_sampling": len(fit), "probe_rows_before_sampling": len(evaluation)}
    return fit, evaluation, groups


def pair_rows(rows, full, conf, rng, desired):
    aux, sessions = full["aux"][rows], full["session"][rows]
    state, cmd = observed_state(aux) / PAIR_SCALES, command_keys(aux)
    neigh = {}
    for command in np.unique(cmd):
        group = np.flatnonzero(cmd == command)
        tree = cKDTree(state[group])
        k = min(len(group), conf["pair_neighbors"])
        for pos, dist, index in zip(group, *tree.query(state[group], k=range(1, k + 1), workers=1), strict=True):
            neigh[pos] = group[index[dist <= conf["pair_distance_max"]]]
    used = np.zeros(len(rows), dtype=bool)
    pairs, hits = [], Counter()
    for a in rng.permutation(len(rows)):
        if used[a] or hits[sessions[a]] >= conf["max_rows_per_session"]:
            continue
        for b in neigh[a]:
            if (used[b] or sessions[a] == sessions[b] or hits[sessions[b]] >= conf["max_rows_per_session"]
                    or abs(aux[a, 16] - aux[b, 16]) > conf["within_pair_speed_max_m_s"]):
                continue
            pairs.append((rows[a], rows[b]))
            used[[a, b]] = True
            hits.update((sessions[a], sessions[b]))
            break
        if len(pairs) == desired:
            break
    if len(pairs) != desired:
        raise ValueError(f"Fixed within-pair calipers produced only {len(pairs)} of {desired} candidate pairs")
    return np.asarray(pairs, dtype=np.int64)


def nominal(aux, controls):
    accel, curv, _, _, distance, _, _ = dynamics(aux, controls)
    return np.column_stack((accel[:, :2].mean(1), accel.mean(1), accel[:, -2:].mean(1),
                            curv[:, :2].mean(1), curv.mean(1), curv[:, -2:].mean(1),
                            distance.sum(axis=1), historical_curvature(aux)))


def gather_actor(full, actor, tokens, donors=None):
    if donors is None:
        donors = tokens
    outputs = []
    for token, donor in zip(tokens, donors, strict=True):
        image, mask = full["z"][token], full["mask"][token]
        if token != donor:
            # Slots 0:52 are the causal visual tokens consumed by DirectActor.
            image, mask = image.copy(), mask.copy()
            image[:52] = full["z"][donor, :52]
            mask[:52] = full["mask"][donor, :52]
        outputs.append(actor.run(image, mask, full["aux"][token]))
    return tuple(np.stack(values) for values in zip(*outputs, strict=True))


def cross_match(pairs, full, descriptors, poses, conf, rng):
    """Pair two independent pairs, preserving command and matching nominal controls in both roles."""
    aux, sessions = full["aux"][pairs], full["session"][pairs]
    cmd = command_keys(aux[:, 0])
    scaled = descriptors.reshape(-1, 2, descriptors.shape[-1]) / NOMINAL_SCALES
    nominal_pose = poses.reshape(-1, 2, 8, 3)
    curvature = descriptors[:, 4].reshape(-1, 2)
    speed = aux[:, :, 16]
    unused = np.ones(len(pairs), dtype=bool)
    blocks, orientations = [], []
    for a in rng.permutation(len(pairs)):
        if not unused[a]:
            continue
        candidates = np.flatnonzero(unused & (cmd == cmd[a]) & ~(sessions == sessions[a, :1]).any(axis=1)
                                    & ~(sessions == sessions[a, 1:]).any(axis=1))
        if not len(candidates):
            continue
        reverse_speed = speed[candidates][:, ::-1]
        da = np.stack((speed[candidates] - speed[a], reverse_speed - speed[a]))
        dc = np.stack((scaled[candidates] - scaled[a], scaled[candidates][:, ::-1] - scaled[a]))
        dz = np.sqrt(np.mean(dc**2, axis=(2, 3)))
        pose_pairs = np.stack((nominal_pose[candidates], nominal_pose[candidates][:, ::-1]))
        xy = geometry(pose_pairs, nominal_pose[a])[1]
        turns = np.stack((curvature[candidates], curvature[candidates][:, ::-1])) - curvature[a]
        distance = np.sqrt(dz**2 + np.mean((da / conf["cross_speed_max_m_s"])**2, axis=-1)
                           + np.mean((xy / conf["cross_nominal_plan_xy_rms_max_m"])**2, axis=-1))
        okay = ((np.abs(da).max(axis=-1) <= conf["cross_speed_max_m_s"]) & (dz <= conf["cross_nominal_rms_max"])
                & (xy.max(axis=-1) <= conf["cross_nominal_plan_xy_rms_max_m"])
                & (np.abs(turns).max(axis=-1) <= conf["cross_nominal_mean_curvature_max_per_m"]))
        distance[~okay] = np.inf
        orientation, offset = np.unravel_index(distance.argmin(), distance.shape)
        if np.isfinite(distance[orientation, offset]):
            b = candidates[offset]
            blocks.append((a, b))
            orientations.append(bool(orientation))
            unused[[a, b]] = False
        if 2 * len(blocks) == conf["probe_pairs"]:
            break
    if 2 * len(blocks) != conf["probe_pairs"]:
        raise ValueError(f"Fixed cross-pair calipers produced only {2 * len(blocks)} of {conf['probe_pairs']} pairs")
    order = np.asarray(blocks).reshape(-1, 2, 1) * 2 + np.tile(np.array([0, 1]), (len(blocks), 2, 1))
    order[np.asarray(orientations), 1] = order[np.asarray(orientations), 1, ::-1]
    return order.reshape(-1)


def conditioning(aux, descriptor, fit_aux, fit_desc, fit_u, fit_directions, conf, rng):
    """Fit a layer-local mean and regularized direction covariance on independent sessions."""
    command, fit_command = command_keys(aux), command_keys(fit_aux)
    speed = np.floor(aux[:, 16] / conf["speed_layer_m_s"]).astype(int)
    fit_speed = np.floor(fit_aux[:, 16] / conf["speed_layer_m_s"]).astype(int)
    hist = np.digitize(historical_curvature(aux), HISTORY_BIN)
    fit_hist = np.digitize(historical_curvature(fit_aux), HISTORY_BIN)
    covariance, means, selected, fallback, scales = [], [], [], [], []
    independent_count = conf["conditional_neighbors"]
    for i in range(len(aux)):
        same = fit_command == command[i]
        speed_gap, history_gap = np.abs(fit_speed - speed[i]), np.abs(fit_hist - hist[i])
        layers = (same & (speed_gap == 0) & (history_gap == 0),
                  same & (speed_gap <= 1) & (history_gap <= 1), same)
        for level, layer in enumerate(layers):
            candidates = np.flatnonzero(layer)
            if len(candidates) >= independent_count:
                break
        if len(candidates) < independent_count:
            raise ValueError(f"Insufficient independent TRAIN fit directions for command {command[i]}")
        delta = (fit_desc[candidates] - descriptor[i]) / NOMINAL_SCALES
        vel = (fit_aux[candidates, 16] - aux[i, 16]) / conf["speed_layer_m_s"]
        take = candidates[np.argsort(np.mean(delta**2, axis=1) + vel**2, kind="stable")[:independent_count]]
        shift = fit_directions[take].reshape(independent_count, -1).astype(np.float64)
        cov = np.cov(shift, rowvar=False)
        tau = np.trace(cov) / cov.shape[0]
        shrink = conf["covariance_diagonal_shrinkage"]
        cov = (1 - shrink) * cov + shrink * tau * np.eye(cov.shape[0])
        eigenvalue, basis = np.linalg.eigh(cov)
        random_vector = (basis * np.sqrt(np.maximum(eigenvalue, 0))) @ rng.standard_normal(cov.shape[0])
        covariance.append(random_vector.reshape(8, 2))
        means.append(fit_u[take].mean(axis=0, dtype=np.float64))
        selected.append(take)
        fallback.append(level)
        scales.append(eigenvalue)
    return tuple(np.asarray(values) for values in (covariance, means, selected, fallback, scales))


def save_npz(path, **arrays):
    with path.open("wb") as file:
        np.savez(file, **arrays)


def source_refs(conf):
    paths = [conf, RUN / "weights.pt", RUN / "complete.json", FIT_ORIGIN / "complete.json", FULL / "complete.json", NAVSIM_INDEX]
    paths += sorted((TASK / "src").glob("direction_probe*.py"))
    paths += [TASK / "src" / name for name in ("direct_actor.py", "action_head.py", "policy.py", "score_candidates.py", "score_navsim.py")]
    return {str(path): digest(path) for path in paths}


def selected_features_hash(full, rows):
    sha = hashlib.sha256()
    for row in np.unique(rows):
        sha.update(np.asarray(row, dtype="<i8").tobytes())
        for name in ("z", "mask", "aux"):
            sha.update(np.ascontiguousarray(full[name][row]).tobytes())
    return sha.hexdigest()


def match_residuals(aux, descriptor, p):
    own = np.arange(len(aux)) ^ 1
    other = np.arange(len(aux)) ^ 2
    speed, history, state = aux[:, 16], historical_curvature(aux), observed_state(aux)
    cross_nominal = np.sqrt(np.mean(((descriptor - descriptor[other]) / NOMINAL_SCALES)**2, axis=1))
    _, xy, yaw = geometry(p, p[other])
    return {"within_pair_speed_m_s": shape_stats(np.abs(speed - speed[own])),
            "within_pair_state_distance": shape_stats(np.linalg.norm((state - state[own])/PAIR_SCALES, axis=1)),
            "cross_pair_speed_m_s": shape_stats(np.abs(speed - speed[other])),
            "cross_pair_historical_curvature_per_m": shape_stats(np.abs(history - history[other])),
            "cross_pair_nominal_control_scaled_rms": shape_stats(cross_nominal),
            "cross_pair_nominal_plan_xy_rms_m": shape_stats(xy), "cross_pair_nominal_plan_yaw_max_rad": shape_stats(yaw),
            "cross_pair_nominal_mean_curvature_per_m": shape_stats(np.abs(descriptor[:, 4] - descriptor[other, 4]))}


def prepare(args):
    begin = monotonic()
    output = local(args.output, prefix="records" if args.nominal_preflight else "runtime")
    if output.exists():
        raise FileExistsError(output)
    conf = read(args.config)
    if conf["probe_pairs"] % 2 or conf["probe_pairs"] < 2 or conf["probe_pair_pool"] < conf["probe_pairs"]:
        raise ValueError("The mechanism cohort requires an even number of pairs and a larger match pool")
    rng = np.random.default_rng(conf["seed"])
    full, pilot = load_observations()
    fit, evaluation, groups = split_sessions(full, pilot, conf, rng)
    fit_pool = rng.choice(fit, conf["fit_sample_rows"], replace=False)
    eval_pool = rng.choice(evaluation, conf["probe_sample_rows"], replace=False)
    fit_pairs = pair_rows(fit_pool, full, conf, rng, conf["fit_pairs"]).ravel()
    pairs = pair_rows(eval_pool, full, conf, rng, conf["probe_pair_pool"])
    metadata = read(NAVSIM_INDEX)["rows"]
    for row in np.concatenate((fit_pairs, pairs.ravel())):
        original = metadata[full["index"][row]]
        if (original["population"], original["token"], original["session"], original["log_name"]) != (
                "TRAIN", full["token"][row], full["session"][row], full["log"][row]):
            raise ValueError("TRAIN identity disagrees with raw manifest")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    actor = FrozenActor(RUN / "weights.pt", args.device)
    try:
        p, raw_p, base_u = gather_actor(full, actor, pairs.ravel())
        descriptor = nominal(full["aux"][pairs.ravel()], base_u)
        chosen = cross_match(pairs, full, descriptor, p, conf, rng)
        recipients = pairs.ravel()[chosen]
        donor = recipients[np.arange(len(recipients)) ^ 1]
        other = np.arange(len(recipients)) ^ 2
        p, raw_p, base_u, descriptor = (array[chosen] for array in (p, raw_p, base_u, descriptor))
        if args.nominal_preflight:
            write(output, {"status": "nominal_match_preflight", "split": "TRAIN", "scores_read": False,
                           "swapped_images_run": False, "pairs": len(recipients)//2, "scenes": len(recipients),
                           "selection_token_sha256": digest_strings(full["token"][recipients]), "population": groups,
                           "fit_pair_pool": len(fit_pairs)//2, "probe_pair_pool": len(pairs), "device": args.device,
                           "config_sha256": digest(args.config), "selected_sessions": len(np.unique(full["session"][recipients])),
                           "bit_replay": actor.parity, **match_residuals(full["aux"][recipients], descriptor, p),
                           "elapsed_s": monotonic() - begin})
            return
        _, fit_raw_p, fit_u = gather_actor(full, actor, fit_pairs)
        _, fit_raw_v, fit_v = gather_actor(full, actor, fit_pairs, fit_pairs[np.arange(len(fit_pairs)) ^ 1])
        v, raw_v, swap_u = gather_actor(full, actor, recipients, donor)
    finally:
        actor.close()
    aux, fit_aux = full["aux"][recipients], full["aux"][fit_pairs]
    fit_desc = nominal(fit_aux, fit_u)
    visual = swap_u.astype(np.float64) - base_u
    shuffle_index = np.asarray([[rng.permutation(8), rng.permutation(8)] for _ in visual])
    shuffled = np.take_along_axis(visual, shuffle_index.swapaxes(1, 2), axis=1)
    covariance, mean, fit_neighbors, fallback, eigenvalues = conditioning(aux, descriptor, fit_aux, fit_desc, fit_u, fit_v - fit_u, conf, rng)
    directions = np.stack((visual, shuffled, visual[other], covariance, mean - base_u), axis=1)
    menus, audit = build_menus(aux, p, v, base_u, directions)
    names = candidate_names()
    if (not np.isfinite(menus).all() or len(set(recipients)) != len(recipients)
            or any(len(set(s)) != 4 for s in full["session"][recipients].reshape(-1, 4))):
        raise ValueError("Invalid trajectories or cross-pair recipient identities")
    speed = aux[:, 16]
    history = historical_curvature(aux)
    true_vision_distance = geometry(v, p)[0]
    report = {"status": "complete", "split": "TRAIN", "model": "within-s1", "pairs": len(recipients)//2,
              "scenes": len(recipients), "candidates_per_scene": len(names), "config": conf,
              "bindings_sha256": source_refs(args.config.resolve()), "population": groups,
              "selected_sessions": len(np.unique(full["session"][recipients])),
              "selected_traffic_commands": dict(Counter(map(str, command_keys(aux)))),
              "policy_device": args.device, "torch": torch.__version__, "bit_replay": actor.parity,
              **match_residuals(aux, descriptor, p),
              "within_pair_visual_swap_geometry": shape_stats(true_vision_distance),
              "conditional_fallback_tier_counts": dict(Counter(map(str, fallback))),
              "conditional_neighbor_speed_gap_m_s": shape_stats(np.abs(speed[:, None] - fit_aux[fit_neighbors, 16])),
              "conditional_neighbor_history_curvature_gap_per_m": shape_stats(np.abs(history[:, None] - historical_curvature(fit_aux)[fit_neighbors])),
              "control_spread_max": float(audit["control_spread"].max()), "geometry_spread_max": float(audit["geometry_spread"].max()),
              "donor_replay_max_abs_pose": float(audit["donor_error"].max()) if audit["donor_error"].size else None,
              "feasibility_radius": shape_stats(audit["feasibility_radius"]), "degenerate_scenes": int((~audit["valid"]).sum()),
              "unshrunk_scenes": int((audit["feasibility_radius"] == 1).sum()),
              "selected_feature_rows_sha256": selected_features_hash(full, np.concatenate((fit_pairs, pairs.ravel()))),
              "elapsed_s": monotonic() - begin}
    temp = output.with_name(f"direction_probe-stage-{uuid4().hex}")
    temp.mkdir(parents=True)
    save_npz(temp / "menus.npz", tokens=full["token"][recipients], candidate_ids=np.tile(names, (len(recipients), 1)), poses=menus)
    save_npz(temp / "cohort.npz", rows=recipients, other_rows=recipients[other], donor_rows=donor, indices=full["index"][recipients],
             tokens=full["token"][recipients], sessions=full["session"][recipients], logs=full["log"][recipients],
             aux=aux, raw_p=raw_p, raw_v=raw_v, p=p, v=v, nominal=descriptor, directions=directions, shuffle_index=shuffle_index,
             fit_rows=fit_pairs, fit_tokens=full["token"][fit_pairs], fit_sessions=full["session"][fit_pairs], fit_aux=fit_aux,
             fit_raw_p=fit_raw_p, fit_raw_v=fit_raw_v, fit_nominal=fit_desc, conditional_fit_indices=fit_neighbors,
             conditional_covariance_eigenvalues=eigenvalues, conditional_mean=mean, conditional_fallback=fallback,
             match_pool_rows=pairs)
    save_npz(temp / "geometry.npz", **audit)
    report["selection_token_sha256"] = digest_strings(full["token"][recipients])
    report["files_sha256"] = {name: digest(temp / name) for name in ("menus.npz", "cohort.npz", "geometry.npz")}
    write(temp / "complete.json", report)
    temp.rename(output)
    print(f"TRAIN scenes={len(recipients)} candidates={len(names)} device={args.device} seconds={report['elapsed_s']:.2f}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--nominal-preflight", action="store_true", help="Record eligible matched cohort on CPU without swaps or scorer")
    prepare(parser.parse_args())
