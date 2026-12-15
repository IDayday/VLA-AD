"""TRAIN-only preference halfspace audit with independent E, W and V action ids."""

import argparse
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from alpasim_contract import digest, read, write
from clean_actor_data import LABELS, MENU, clean_labels, cohort
from direct_actor import coordinates
from features_data import NAVSIM_INDEX, TASK
from score_pack import PackedDriveSuprim, label_proxy
from witness_audit_core import METHODS, POPULATION_COUNTS, VALIDATION, fit_scene, material_population, nearest_geometry, validation_scene


PROTOCOLS = ("average", "v1", "v2")
SELECTION_NAMES = ("edge_q_gap", "edge_phi_distance", "w_inside", "w_inclusion_gap", "all_w_high_inside")
COUNTS = ("e_possible", "e_material", "w_nontrivial", "w_matchable", "w_full_high_material", "w_full_high_nontrivial",
          "w_high", "w_low", "w_middle", "w_groups_enough")
NEAREST = ("w_high_centroid", "w_high_medoid", "train_expert", "random")


def local(path, prefix):
    path, root = Path(path).resolve(), TASK / prefix
    allowed = "witness_audit" if prefix == "runtime" else "witness-audit"
    if path == root or not path.is_relative_to(root) or not path.relative_to(root).parts[0].startswith(allowed):
        raise ValueError(f"Use {prefix}/{allowed}* under the current task")
    return path


def phi(poses):
    with torch.inference_mode():
        return coordinates(torch.from_numpy(np.array(poses, copy=True))).numpy().astype(np.float64)


def save(path, data):
    with path.open("xb") as out:
        np.savez(out, **data)


def verify_configuration(conf):
    subsets = conf["partition_sizes"]
    if (len(subsets) != 3 or min(subsets) < 4 or sum(subsets) != 64 or conf["high_drop"] >= conf["low_drop"]
            or not 0 < conf["min_w_side_fraction"] < .5 or conf["edge_budget"] < 1 or conf["min_per_group"] < 2
            or min(conf["gap_bin_width"], conf["distance_bin_octaves"], conf["occupation_bin_width"], conf["min_phi_length"],
                   conf["side_epsilon"], conf["edge_delta"]) <= 0):
        raise ValueError("Invalid frozen witness configuration")


def external(train_tokens, pool, conf):
    """Read chosen TRAIN rows of the published-label cache, without reopening TUNE labels."""
    v2_path = TASK / "results/drivesuprim-pack"
    v1_path = TASK / "results/dawam-v1-pack"
    v2 = PackedDriveSuprim(v2_path)
    v1_receipt = read(v1_path / "complete.json")
    index_hash = digest(v1_path / "tokens.npy")
    if (v1_receipt["status"] != "complete" or v1_receipt["vocabulary_sha256"] != digest(v2_path / "vocab_10hz.npy")
            or v1_receipt["files_sha256"]["tokens.npy"] != index_hash or digest(v2_path / "tokens.npy") != index_hash
            or v1_receipt["split_rows"]["TRAIN"] != v2.split_rows["TRAIN"]):
        raise ValueError("Published labels must share the verified vocabulary and scene index")
    v1 = np.load(v1_path / "TRAIN.npy", mmap_mode="r", allow_pickle=False)
    if v1.shape != (v2.split_rows["TRAIN"], 8192, 6) or v1.dtype != np.float16:
        raise ValueError("Published v1 TRAIN array dimensions changed")
    rng = np.random.default_rng(conf["seed"] + 17)
    ids = np.repeat(np.asarray([np.sort(rng.choice(8192, 64, replace=False)) for _ in pool]), 2, axis=0)
    scores = np.empty((*ids.shape, 2), np.float64)
    for i, (token, subset) in enumerate(zip(train_tokens, ids, strict=True)):
        row = v2.by_token[str(token)]
        if not 0 <= row < v2.split_rows["TRAIN"]:
            raise ValueError("Found a non-TRAIN fallback row")
        scores[i, :, 0] = v1[row, subset, v1_receipt["metric_names"].index("score")]
        scores[i, :, 1] = label_proxy(v2.targets_at("TRAIN", row, subset))
    return ids, np.asarray(v2.poses_2hz), scores, {"score_source": "published_training_proxy",
            "v1": "DA-WAM released scalar", "v2": "DriveSuprim component proxy", "vocabulary_actions": 8192,
            "v1_receipt_sha256": digest(v1_path / "complete.json"), "v2_receipt_sha256": digest(v2_path / "complete.json"),
            "index_sha256": index_hash, "vocabulary_sha256": v1_receipt["vocabulary_sha256"],
            "label_files_verified_by_published_pack_receipts": True}


def source_data(args, conf):
    plan = read(MENU / "complete.json")
    metadata = read(NAVSIM_INDEX)
    cleaned = cohort("TRAIN", metadata, plan)
    total = len(cleaned["tokens"]) // 2
    count = args.pairs if args.pairs is not None else (total if args.source == "clean" else min(total, 128))
    if not 1 <= count <= total:
        raise ValueError("Invalid complete-pair count for the requested diagnostic")
    pairs = np.sort(np.random.default_rng(conf["seed"] + 4).choice(total, count, replace=False))
    rows = (2 * pairs[:, None] + np.array([0, 1])).reshape(-1)
    selected = {key: cleaned[key][rows] for key in ("tokens", "sessions", "logs", "indices", "gt", "pair_id", "pair_side")}
    if args.source == "clean":
        _, bank, identity = clean_labels(plan, cleaned, metadata)
        info = read(LABELS / "complete.json")
        components = []
        for protocol, metric in (("v1", "score"), ("v2", "score_no_ec")):
            key = f"{protocol}-TRAIN"
            score = np.load(LABELS / f"{key}.npy", mmap_mode="r", allow_pickle=False)
            components.append(score[rows, :, info["cohorts"][key]["metric_names"].index(metric)])
        scores = np.stack(components, axis=-1)
        ids, identity = cleaned["candidate_ids"][rows], {**identity, "score_source": "official_single_proposal",
                "v1": "PDMS score", "v2": "one-stage ePDMS score_no_ec", "vocabulary_actions": 256}
    else:
        ids, bank, scores, identity = external(selected["tokens"], pairs, conf)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)) or not np.array_equal(ids[::2], ids[1::2]):
        raise ValueError("Invalid TRAIN score array or inconsistent paired action IDs")
    if any(len(set(row)) != 64 for row in ids[::2]):
        raise ValueError("Expected unique candidate IDs in each pair")
    values = np.concatenate((scores.mean(axis=-1, keepdims=True), scores), axis=-1)
    return selected, ids, bank, values, identity, total


def partition(ids, pair_ids, conf):
    assignment = []
    for row_ids, pair in zip(ids[::2], pair_ids[::2], strict=True):
        rng = np.random.default_rng(np.random.SeedSequence([conf["seed"], int(pair), 271]))
        order = np.argsort(row_ids, kind="stable")
        assignment.append(order[rng.permutation(len(row_ids))])
    assignment = np.repeat(np.asarray(assignment), 2, axis=0)
    boundaries = np.cumsum(conf["partition_sizes"])
    return np.split(assignment, boundaries[:-1], axis=1)


def prepare(args):
    start = monotonic()
    target = local(args.output, "runtime")
    if target.exists():
        raise FileExistsError(target)
    conf = read(args.config)
    verify_configuration(conf)
    torch.set_num_threads(1)
    rows, ids, bank, values, identity, pair_total = source_data(args, conf)
    bank_phi, expert = phi(bank), phi(rows["gt"])
    e, w, v = partition(ids, rows["pair_id"], conf)
    i = np.arange(len(ids))[:, None]
    identity_fields = {key: rows[key] for key in ("tokens", "indices", "sessions", "logs", "pair_id", "pair_side")}
    frozen = {**identity_fields, "ids_e": ids[i, e], "ids_w": ids[i, w], "phi_e": bank_phi[ids[i, e]], "phi_w": bank_phi[ids[i, w]],
              "q_e": values[i, e], "q_w": values[i, w], "expert_phi": expert}
    pending = target.with_name(f"witness_audit-stage-{uuid4().hex}")
    pending.mkdir(parents=True)
    save(pending / "ew.npz", frozen)
    save(pending / "v.npz", {**identity_fields, "ids_v": ids[i, v], "phi_v": bank_phi[ids[i, v]], "q_v": values[i, v]})
    # V is treated as an immutable artifact. The selection loop receives only disjoint E/W arrays.
    selections = []
    for k, pair in enumerate(rows["pair_id"]):
        by_proto = []
        for j in range(len(PROTOCOLS)):
            rng = np.random.default_rng(np.random.SeedSequence([conf["seed"], int(pair), int(rows["pair_side"][k]), 314]))
            by_proto.append(fit_scene(frozen["phi_e"][k], frozen["q_e"][k, :, j], frozen["phi_w"][k], frozen["q_w"][k, :, j],
                                      expert[k], conf, rng))
        selections.append(tuple(np.stack(items) for items in zip(*by_proto, strict=True)))
    endpoints, edge_metrics, strata, counts, centroid, medoid, centroid_error = (np.stack(block) for block in zip(*selections, strict=True))
    save(pending / "selection.npz", {"endpoints": endpoints, "edge_metrics": edge_metrics, "strata": strata, "counts": counts,
                                     "centroid": centroid, "medoid": medoid, "centroid_identity_error": centroid_error})
    payload = {"status": "prepared_train_only", "scenes": len(rows["tokens"]), "pairs": len(rows["tokens"]) // 2,
               "source_panel_pairs": pair_total, "source_kind": args.source, "source_receipt": identity,
               "train_panel_sha256": digest(MENU / "TRAIN.npz"), "config": conf, "config_sha256": digest(args.config),
               "methods": METHODS, "protocols": PROTOCOLS, "selection_names": SELECTION_NAMES, "count_names": COUNTS,
               "files_sha256": {f.name: digest(f) for f in pending.glob("*.npz")},
               "sources_sha256": {name: digest(TASK / "src" / name) for name in ("witness_audit.py", "witness_audit_core.py", "direct_actor.py")},
               "elapsed_s": monotonic() - start}
    write(pending / "complete.json", payload)
    pending.rename(target)
    print(f"Prepared {payload['pairs']} complete TRAIN pairs, {payload['scenes']} scenes, {payload['elapsed_s']:.2f}s")


def average(values, axis=None):
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    total = np.sum(np.where(finite, values, 0), axis=axis)
    return np.divide(total, count, where=count > 0, out=np.full(np.shape(total), np.nan))


def vector(values):
    return [float(value) if np.isfinite(value) else None for value in values]


def contain_summary(scores, joint, exists, qualified, sessions):
    valid = exists & qualified
    n = len(valid)
    complete = valid.reshape(-1, 2).all(axis=-1)
    by_pair = scores.reshape(-1, 2, scores.shape[-1])
    scene_rows = scores[valid]
    labels = np.unique(sessions[valid])
    by_session = np.asarray([average(scores[valid & (sessions == s)], axis=0) for s in labels]).reshape(-1, scores.shape[-1])
    finite_n = np.isfinite(scene_rows).sum(axis=0)
    values = {"covered_scenes": int(exists.sum()), "sufficient_scenes": int(valid.sum()), "unconditional_coverage": float(exists.mean()),
              "qualifying_scene_fraction": float(valid.mean()), "complete_pairs": int(complete.sum()), "all_pairs": n//2,
              "sessions": len(labels), "mean_available_scenes": dict(zip(VALIDATION, vector(average(scores[exists], axis=0)), strict=True)),
              "mean_sufficient_scenes": dict(zip(VALIDATION, vector(average(scene_rows, axis=0)), strict=True)),
              "sufficient_scene_denominators": dict(zip(VALIDATION, finite_n.tolist(), strict=True)),
              "mean_complete_pairs": dict(zip(VALIDATION, vector(average(average(by_pair[complete], axis=1), axis=0)), strict=True)),
              "mean_session_balanced": dict(zip(VALIDATION, vector(average(by_session, axis=0)), strict=True)),
              "intersection_high_low_gap_sufficient": vector(average(joint[valid], axis=0))}
    return values


def compare(left, right, keep, sessions):
    finite = keep & np.isfinite(left) & np.isfinite(right)
    values = left - right
    session_values = [values[finite & (sessions == name)].mean() for name in np.unique(sessions[finite])]
    pairs = finite.reshape(-1, 2).all(axis=1)
    values_pair = values.reshape(-1, 2)[pairs]
    return {"scenes": int(finite.sum()), "complete_pairs": int(pairs.sum()), "sessions": len(session_values),
            "mean_scene_delta": float(values[finite].mean()) if finite.any() else None,
            "mean_complete_pair_delta": float(values_pair.mean()) if pairs.any() else None,
            "mean_session_balanced_delta": float(np.mean(session_values)) if session_values else None}


def edge_overlap(endpoints, keep, compared):
    shares = []
    for row in endpoints[keep]:
        witness = {tuple(pair) for pair in row[2] if pair[0] >= 0}
        control = {tuple(pair) for pair in row[compared] if pair[0] >= 0}
        shares.append(len(witness & control) / len(witness))
    return float(np.mean(shares)) if shares else None


def full_edge_summary(counts, sufficient, sessions):
    covered = counts[:, 0] > 0
    rates = np.divide(counts[:, 1], counts[:, 0], out=np.full(len(counts), np.nan), where=covered)
    result = {}
    for name, keep in (("available", covered), ("v_groups_sufficient", covered & sufficient)):
        totals = counts[keep].sum(axis=0)
        by_pair = keep.reshape(-1, 2).all(axis=1)
        session_rates = np.asarray([rates[keep & (sessions == tag)].mean() for tag in np.unique(sessions[keep])])
        result[name] = {"scenes": int(keep.sum()), "complete_pairs": int(by_pair.sum()), "sessions": len(session_rates),
                        "counts": dict(zip(POPULATION_COUNTS, map(int, totals), strict=True)),
                        "material_edges_excluding_any_high_fraction": float(totals[1] / totals[0]) if totals[0] else None,
                        "mean_scene_conflict_fraction": float(rates[keep].mean()) if keep.any() else None,
                        "mean_pair_conflict_fraction": float(rates.reshape(-1, 2)[by_pair].mean()) if by_pair.any() else None,
                        "mean_session_conflict_fraction": float(session_rates.mean()) if session_rates.size else None}
    return result


def evaluate(args):
    start = monotonic()
    root = local(args.input, "runtime").resolve(strict=True)
    output = local(args.output, "records")
    if output.exists():
        raise FileExistsError(output)
    plan = read(root / "complete.json")
    if (plan["status"] != "prepared_train_only" or tuple(plan["protocols"]) != PROTOCOLS or tuple(plan["methods"]) != METHODS
            or any(digest(root / name) != value for name, value in plan["files_sha256"].items())
            or any(digest(TASK / "src" / name) != value for name, value in plan["sources_sha256"].items())):
        raise ValueError("Unverified frozen witness input")
    with np.load(root / "ew.npz", allow_pickle=False) as ew, np.load(root / "v.npz", allow_pickle=False) as hold, \
            np.load(root / "selection.npz", allow_pickle=False) as fitted:
        tokens, sessions, pair_ids, logs = (ew[name] for name in ("tokens", "sessions", "pair_id", "logs"))
        for name in ("tokens", "sessions", "logs", "pair_id", "pair_side", "indices"):
            if not np.array_equal(ew[name], hold[name]):
                raise ValueError("Frozen V identity diverged from E/W")
        split_ids = np.concatenate((ew["ids_e"], ew["ids_w"], hold["ids_v"]), axis=1)
        if any(len(set(row)) != 64 for row in split_ids[::2]) or not np.array_equal(split_ids[::2], split_ids[1::2]):
            raise ValueError("E/W/V action IDs overlap or rows are not paired")
        phenotypes, phenov = ew["phi_e"], hold["phi_v"]
        expert, qe, val = ew["expert_phi"], ew["q_e"], hold["q_v"]
        endpoint, details, strata, counts, centroid, medoid, identity_error = (fitted[name] for name in (
            "endpoints", "edge_metrics", "strata", "counts", "centroid", "medoid", "centroid_identity_error"))
    matched = endpoint[:, :, 2:, :, 0] >= 0
    if not np.all(matched.sum(axis=-1) == matched[:, :, :1].sum(axis=-1)):
        raise ValueError("Edge count matching failed")
    for a in range(len(tokens)):
        for p in range(len(PROTOCOLS)):
            hist = sorted(map(tuple, strata[a, p, 2, matched[a, p, 0]]))
            if any(sorted(map(tuple, strata[a, p, m, matched[a, p, m-2]])) != hist for m in range(3, len(METHODS))):
                raise ValueError("Gap, geometry or W occupancy strata diverged across controls")
    conf = plan["config"]
    shape = (len(tokens), len(PROTOCOLS))
    audit = np.full((*endpoint.shape[:-1], len(VALIDATION)), np.nan)
    joint = np.full((*shape, len(METHODS), 3), np.nan)
    group_counts = np.zeros((*shape, 4), dtype=int)
    population_counts = np.zeros((*shape, len(POPULATION_COUNTS)), dtype=int)
    nearest_index = np.zeros((*shape, len(NEAREST)), dtype=int)
    nearest_distance = np.full((*shape, len(NEAREST)), np.nan)
    nearest_scores = np.zeros((*shape, len(NEAREST)))
    nearest_is_high = np.zeros((*shape, len(NEAREST)), dtype=bool)
    v_max = val.max(axis=1)
    for i in range(len(tokens)):
        for p in range(len(PROTOCOLS)):
            candidates, intersection, high, low, sufficient = validation_scene(phenotypes[i], endpoint[i, p], details[i, p],
                                                                             phenov[i], val[i, :, p], conf)
            audit[i, p], joint[i, p] = candidates, intersection
            group_counts[i, p] = (high.sum(), low.sum(), len(high) - high.sum() - low.sum(), sufficient)
            population_counts[i, p] = material_population(phenotypes[i], qe[i, :, p], phenov[i], high, low, conf)
            rng = np.random.default_rng(np.random.SeedSequence([conf["seed"], int(pair_ids[i]), i % 2, 155]))
            nearest_index[i, p], nearest_distance[i, p] = nearest_geometry(np.stack((centroid[i, p], medoid[i, p], expert[i])), phenov[i], rng)
            nearest_scores[i, p] = val[i, nearest_index[i, p], p]
            nearest_is_high[i, p] = high[nearest_index[i, p]]
    exists = (endpoint[..., 0] >= 0).any(axis=-1)
    if not np.array_equal(population_counts[..., 0], counts[..., COUNTS.index("e_material")]):
        raise ValueError("Held-out material E census differs from frozen eligibility")
    per_scene = average(audit, axis=-2)
    summary = {}
    for p, protocol in enumerate(PROTOCOLS):
        w_ok = counts[:, p, -1].astype(bool)
        v_ok = group_counts[:, p, -1].astype(bool)
        has_edge = counts[:, p, COUNTS.index("e_material")] > 0
        common = w_ok & v_ok & exists[:, p, 2]
        result = {"denominator_scenes": len(tokens), "denominator_pairs": len(tokens)//2,
                  "all_sessions": int(len(set(sessions))),
                  "coverage": {name: {"scenes": int(mask.sum()), "fraction": float(mask.mean()),
                                       "complete_pairs": int(mask.reshape(-1, 2).all(axis=1).sum())}
                               for name, mask in (("material_e", has_edge), ("sufficient_w", w_ok), ("sufficient_v", v_ok),
                                                  ("sufficient_w_and_v", w_ok & v_ok), ("matched_comparison", common))},
                  "edge_denominators": dict(zip(COUNTS[:6], map(int, counts[:, p, :6].sum(axis=0)), strict=True)),
                  "all_material_e_edges": full_edge_summary(population_counts[:, p], v_ok, sessions),
                  "mean_counts_w_high_low_middle": counts[:, p, 6:9].mean(axis=0).tolist(),
                  "mean_counts_v_high_low_middle": group_counts[:, p, :3].mean(axis=0).tolist(),
                  "max_centroid_margin_identity_error": float(identity_error[:, p].max()), "methods": {}, "contrasts": {},
                  "mean_matched_edge_count": float((endpoint[common, p, 2, :, 0] >= 0).sum(axis=1).mean()) if common.any() else None,
                  "full_budget_matched_scenes": int((common & ((endpoint[:, p, 2, :, 0] >= 0).sum(axis=1) == conf["edge_budget"])).sum()),
                  "nearest_action": {}, "v_oracle_mean": float(v_max[:, p].mean())}
        for j, arm in enumerate(METHODS):
            metrics = contain_summary(per_scene[:, p, j], joint[:, p, j], exists[:, p, j], v_ok, sessions)
            tests = int((endpoint[:, p, j, :, 0] >= 0).sum())
            high_total = np.isfinite(audit[:, p, j, :, 3]) * group_counts[:, p, 0, None]
            low_total = np.isfinite(audit[:, p, j, :, 4]) * group_counts[:, p, 1, None]
            metrics["v_margin_ambiguity_counts"] = {
                "high_candidates_tested": int(high_total.sum()), "low_candidates_tested": int(low_total.sum()),
                "high_ambiguous": int(round(np.nansum(audit[:, p, j, :, 3] * group_counts[:, p, 0, None]))),
                "low_ambiguous": int(round(np.nansum(audit[:, p, j, :, 4] * group_counts[:, p, 1, None]))),
                "all_candidates_tested": int(tests * val.shape[1]),
                "all_ambiguous": int(round(np.nansum(audit[:, p, j, :, 14] * val.shape[1])))}
            result["methods"][arm] = metrics
            if arm != "witness":
                result["contrasts"][arm] = {name: compare(per_scene[:, p, 2, idx], per_scene[:, p, j, idx], common, sessions)
                                            for idx, name in enumerate(VALIDATION) if name in ("high_inside", "low_inside", "inclusion_gap",
                                                "nontrivial_v", "all_inside", "edge_q_gap", "edge_phi_distance", "w_inside")}
                result["contrasts"][arm]["overlap_with_witness"] = edge_overlap(endpoint[:, p], common, j)
        for j, arm in enumerate(NEAREST):
            values = nearest_scores[:, p, j]
            error = v_max[:, p] - values
            result["nearest_action"][arm] = {"scenes": len(values), "mean_native_or_proxy_q": float(values.mean()),
                "mean_v_oracle_regret": float(error.mean()), "v_high_fraction": float(nearest_is_high[:, p, j].mean()),
                "conditional_sufficient_w_and_v_q": float(values[w_ok & v_ok].mean()) if (w_ok & v_ok).any() else None,
                "distance_mean": float(np.nanmean(nearest_distance[:, p, j])) if j != len(NEAREST)-1 else None}
        result["nearest_action"]["distinct_centroid_medoid_choice_fraction"] = float((nearest_index[:, p, 0] != nearest_index[:, p, 1]).mean())
        summary[protocol] = result
    output.mkdir(parents=True)
    save(output / "rows.npz", {"tokens": tokens, "logs": logs, "sessions": sessions, "pair_id": pair_ids, "edge_results": audit,
                               "joint": joint, "w_counts": counts, "v_counts": group_counts, "all_material_counts": population_counts,
                               "nearest_index_in_v": nearest_index,
                               "nearest_q": nearest_scores, "nearest_distance": nearest_distance, "nearest_is_high": nearest_is_high,
                               "v_max": v_max})
    write(output / "summary.json", {"status": "complete_train_only", "source_kind": plan["source_kind"],
          "source_panel_pairs": plan["source_panel_pairs"], "scenes": len(tokens), "pairs": len(tokens)//2,
          "methods": METHODS, "metrics": VALIDATION, "profiles": PROTOCOLS, "witness_counts": COUNTS,
          "population_counts": POPULATION_COUNTS,
          "nearest_targets": NEAREST, "q": plan["source_receipt"], "protocols": summary,
          "prepared_sha256": digest(root / "complete.json"), "rows_sha256": digest(output / "rows.npz"),
          "elapsed_s": monotonic() - start})
    print(f"Evaluated {len(tokens)//2} complete TRAIN pairs in {monotonic() - start:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--source", choices=("clean", "public"), default="clean")
    prep.add_argument("--pairs", type=int)
    final = commands.add_parser("evaluate")
    final.add_argument("--input", type=Path, required=True)
    final.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.operation == "prepare" else evaluate)(args)
