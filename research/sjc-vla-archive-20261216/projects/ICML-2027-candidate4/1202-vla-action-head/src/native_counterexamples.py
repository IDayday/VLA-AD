"""Finite conservative corrections tested on independent, native TRAIN actions."""
import argparse
import json
from pathlib import Path
import shutil
from time import monotonic
import uuid

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from features_data import TASK
from features_pack import sha
from native_counterexamples_data import SCALAR, VERSIONS, load_all


THRESHOLDS = (.50, .70, .85, .95)
MAIN = .85
EPS = 1e-10  # squared distance, shared across all policies
METHODS = ("original", "counterexamples", "all_low", "matched_known_low", "all_high_low", "high_only",
           "score_matched_coverage", "margin_matched_coverage")
BASE = METHODS.index("original")
TARGET = METHODS.index("counterexamples")
MATCH = METHODS.index("matched_known_low")


def minima(distances, members):
    if not members.any():
        return np.full(len(distances), np.inf)
    return distances[:, members].min(axis=1)


def ranks(values, ids, distance):
    return ids[np.lexsort((ids, distance[ids], -values[ids]))]


def distance_match(bad, known, xy, phi):
    """Maximum cardinality within-scene match, then minimize |ΔXY| and normalized distance."""
    left, right = np.flatnonzero(bad), np.flatnonzero(known)
    out = np.zeros_like(bad)
    if not len(left) or not len(right):
        return out, np.empty(0), np.empty(0)
    diff = abs(xy[left, None] - xy[right])
    phi_diff = abs(phi[left, None] - phi[right])
    good = diff <= np.maximum(.05, .25 * xy[left, None])
    cost = np.where(good, diff + 1e-4 * phi_diff, 1e6)
    take_left, take_right = linear_sum_assignment(cost)
    keep = good[take_left, take_right]
    out[right[take_right[keep]]] = True
    return out, diff[take_left[keep], take_right[keep]], phi_diff[take_left[keep], take_right[keep]]


def evaluate_one(db, dd, qb, native, role, train, canonical, nontrivial, phi, xy, threshold):
    heldout = (role == 2) & canonical & nontrivial
    base_good = qb >= threshold
    orig_g = minima(db, base_good)
    orig_b = minima(db, ~base_good)
    orig_margin = orig_b - orig_g
    orig = orig_margin > EPS
    nearest_distance = db.min(1)
    orig_scalar = np.min(np.where(db <= nearest_distance[:, None] + EPS, qb[None], np.inf), axis=1)
    low = train & (native < threshold)
    high = train & (native >= threshold)
    target = low & orig
    known = low & ~orig
    control, xy_mismatch, phi_mismatch = distance_match(target, known, xy, phi)
    target_bad, all_bad, match_bad = [np.minimum(orig_b, minima(dd, subset)) for subset in (target, low, control)]
    all_good = np.minimum(orig_g, minima(dd, high))
    geometry = np.array([orig_margin, target_bad - orig_g, all_bad - orig_g, match_bad - orig_g,
                         all_bad - all_good, orig_b - all_good])
    decisions = np.zeros((len(METHODS), len(native)), dtype=np.bool_)
    decisions[:len(geometry)] = geometry > EPS
    if np.any(decisions[TARGET] & ~orig) or np.any(decisions[TARGET, target]) or np.any(decisions[2] & ~decisions[TARGET]):
        raise ValueError("Failure of fixed-good monotonicity or bad-point self rejection")
    if np.any(np.diag(dd)[target] > EPS):
        raise ValueError("Inserted prototypes do not include their own precise coordinates")
    rank_score = np.concatenate((geometry, np.stack((orig_scalar, orig_margin))))
    # Give each baseline the proposed method's exact number of accepted independent actions in each scene.
    # Matching uses only original proxy ranks and the size of the counterexample pass set, not held-out returns.
    candidates = np.flatnonzero(heldout & orig)
    count = int(np.count_nonzero(heldout & decisions[TARGET]))
    for row in (6, 7):
        selected = ranks(rank_score[row], candidates, phi)[:count]
        decisions[row, selected] = True
        if len(selected) != count:
            raise ValueError("Coverage matching failed")
    good_collision = target & (orig_g <= EPS)
    equivalent_holdout = (role == 2) & ((dd[:, (role == 1) | (role == 0)] <= EPS).any(axis=1))
    info = (int(low.sum()), int(target.sum()), int(control.sum()), bool(target.any() and target.sum() == control.sum()),
            int(good_collision.sum()), int(equivalent_holdout.sum()), float(xy_mismatch.sum()), float(phi_mismatch.sum()),
            bool(np.any(target & (dd[0] <= EPS))))
    return decisions, rank_score, info, target, control


INFO = ("all_true_low", "inserted_false_pass", "controls_matched", "full_distance_match", "bad_good_collisions",
        "heldout_equivalent_to_axis_or_center", "matched_abs_xy_mismatch_sum", "matched_abs_phi_mismatch_sum",
        "center_aliased_by_insertion")


def ratio(n, d):
    return float(n / d) if d else None


def clustered_change(a, b, denom, sessions):
    eligible = denom > 0
    if not eligible.any():
        return {"scenes": 0, "sessions": 0, "delta": None, "cluster_bootstrap95": None}
    labels, index = np.unique(sessions[eligible], return_inverse=True)
    diff = (a - b)[eligible]
    n = np.bincount(index, weights=diff)
    m = np.bincount(index, weights=denom[eligible])
    bound = None
    if len(labels) > 1:
        draw = np.random.default_rng(270722).integers(len(labels), size=(1500, len(labels)))
        bound = np.quantile(n[draw].sum(1) / m[draw].sum(1), [.025, .975]).tolist()
    return {"scenes": int(eligible.sum()), "sessions": len(labels), "delta": ratio(diff.sum(), denom[eligible].sum()),
            "cluster_bootstrap95": bound}


def metrics(accepted, valid, truth, selected, native, components, names, sessions):
    accepted = accepted & valid
    true = truth & valid
    fp = (accepted & ~true).sum(1)
    fn = (true & ~accepted).sum(1)
    hits = (true & accepted).sum(1)
    total, nacc, ngood = valid.sum(1), accepted.sum(1), true.sum(1)
    eligible = total > 0
    rows = np.arange(len(valid))
    actual = native[rows, selected]
    base = native[:, 0]
    comp = components[rows, selected] - components[:, 0]
    view = {"scene_count": int(eligible.sum()), "sessions": int(len(set(sessions[eligible]))),
            "action_count": int(total.sum()), "accepted": int(nacc.sum()), "true_high": int(ngood.sum()),
            "false_pass_count": int(fp.sum()), "false_fail_count": int(fn.sum()), "true_pass_count": int(hits.sum()),
            "false_pass_per_query": ratio(fp.sum(), total.sum()), "false_pass_per_accept": ratio(fp.sum(), nacc.sum()),
            "false_fail_per_query": ratio(fn.sum(), total.sum()), "false_fail_per_true_high": ratio(fn.sum(), ngood.sum()),
            "true_high_retention": ratio(hits.sum(), ngood.sum()), "coverage": ratio(nacc.sum(), total.sum()),
            "scene_mean_false_pass_per_query": float(np.mean(fp[eligible] / total[eligible])) if eligible.any() else None,
            "scene_mean_coverage": float(np.mean(nacc[eligible] / total[eligible])) if eligible.any() else None,
            "scene_mean_high_retention": float(np.mean(hits[ngood > 0] / ngood[ngood > 0])) if (ngood > 0).any() else None,
            "selected_alternative_count": int((eligible & (selected > 0)).sum()),
            "select_coverage": ratio((eligible & (selected > 0)).sum(), eligible.sum()),
            "native_selected_mean": ratio(actual[eligible].sum(), eligible.sum()),
            "native_center_mean": ratio(base[eligible].sum(), eligible.sum()),
            "net_native_selection_gain_vs_center": ratio((actual - base)[eligible].sum(), eligible.sum()),
            "selection_improved_scenes": int((eligible & (actual - base > EPS)).sum()),
            "selection_harmed_scenes": int((eligible & (actual - base < -EPS)).sum()),
            "selected_minus_center_component_mean": {k: ratio(comp[eligible, j].sum(), eligible.sum()) for j, k in enumerate(names)}}
    counts = dict(false_pass=fp, false_fail=fn, retained=hits, accepted=nacc, count=total, true_high=ngood,
                  selection=actual, selection_eligible=eligible.astype(int))
    return view, counts


def pick(accepted, valid, score, phi):
    chosen = np.zeros(len(valid), dtype=np.int16)
    for i in range(len(valid)):
        ids = np.flatnonzero(accepted[i] & valid[i])
        if len(ids):
            chosen[i] = ranks(score[i], ids, phi[i])[0]
    return chosen


def compare(a, b, sess):
    out = {}
    for key, d in (("false_pass", "count"), ("false_fail", "count"), ("retained", "true_high"),
                   ("accepted", "count"), ("selection", "selection_eligible")):
        out[key] = clustered_change(a[key], b[key], a[d], sess)
    return out


def run(args):
    bank, p, q, sources = load_all(args)
    n = len(p["tokens"])
    role = p["role"]
    speed = p["aux"][:, 16]
    mixed = np.broadcast_to(role == 2, (n, len(role)))
    independent = mixed & p["canonical"] & p["geometry_nontrivial"]
    endpoints = independent & (p["radius"] == 2)[None]
    low_speed = speed < .5
    physical_alias = np.zeros_like(mixed)
    insert_allowed = np.zeros_like(mixed)
    axes = np.flatnonzero(role == 1)
    db, dd = [], []
    for i, poses in enumerate(p["embedded"]):
        local = cdist(poses, poses, "sqeuclidean")
        db.append(cdist(poses, bank[p["bank_ids"][i]], "sqeuclidean"))
        dd.append(local)
        physical_alias[i] = (local[:, (role == 1) | (role == 0)] <= EPS).any(1)
        # Deduplicate among the 48 allowed source commands. A command equal to the
        # center is still an observed insertion-axis command, and is flagged below.
        _, unique_axes = np.unique(p["candidate_map"][i, axes], return_index=True)
        insert_allowed[i, axes[unique_axes]] = True
    # Separate nominal mixed-axis queries that collide in embedding with the center or an observed axis.
    independent &= ~physical_alias
    endpoints &= ~physical_alias
    canonical = p["canonical"].copy()
    # Coverage calibration must use the exact same non-overlapping held-out mask as the analysis.
    canonical[mixed & physical_alias] = False
    cube = np.empty((len(VERSIONS), len(THRESHOLDS), len(METHODS), n, len(role)), bool)
    selected_all = np.empty((len(VERSIONS), len(THRESHOLDS), len(METHODS), n), dtype=np.int16)
    info_all = np.empty((len(VERSIONS), len(THRESHOLDS), n, len(INFO)), dtype=np.float64)
    insertions = np.zeros((len(VERSIONS), len(THRESHOLDS), 2, n, len(role)), dtype=bool)
    report = {}
    for v, version in enumerate(VERSIONS):
        native = p["returns_by_protocol"][:, :, v]
        comp = p[f"{version}_components"]
        names = p["names"][version]
        report[version] = {}
        for t, tau in enumerate(THRESHOLDS):
            metrics_by_method = {}
            all_scores = []
            for i in range(n):
                accepted, scores, info, inserted, matched = evaluate_one(
                    db[i], dd[i], q[version][i], native[i], role, insert_allowed[i], canonical[i],
                    p["geometry_nontrivial"][i], p["phi_distance"][i],
                                                      p["waypoint_xy_rms_m"][i], tau)
                cube[v, t, :, i] = accepted
                info_all[v, t, i] = info
                insertions[v, t, 0, i] = inserted
                insertions[v, t, 1, i] = matched
                all_scores.append(scores)
            ranker = np.stack(all_scores, axis=1)
            info = info_all[v, t]
            match = info[:, 3] > 0
            has_insert = info[:, 1] > 0
            scalar = {"queried_scenes": n, "scenes_with_insertions": int(has_insert.sum()),
                      "scenes_with_full_distance_match": int(match.sum()), "scenes_with_insertions_but_no_match": int((has_insert & ~match).sum()),
                      "number_of_source_sessions_with_match": int(len(set(p["sessions"][match]))),
                      "added_low": int(info[:, 1].sum()), "all_low_eligible": int(info[:, 0].sum()),
                      "already_rejected_controls_matched": int(info[:, 2].sum()),
                      "control_mean_abs_xy_mismatch_m": ratio(info[match, 6].sum(), info[match, 2].sum()),
                      "control_mean_abs_phi_mismatch": ratio(info[match, 7].sum(), info[match, 2].sum()),
                      "insertions_coincident_with_good_prototype": int(info[:, 4].sum()),
                      "heldout_logical_slots_coincident_with_axis_or_center": int(info[:, 5].sum()),
                      "center_positions_also_inserted_as_axis": int(info[:, 8].sum())}
            views = {"mixed_independent": independent, "mixed_all_six_logical": mixed,
                     "mixed_endpoint_radius_2": endpoints, "mixed_independent_low_speed": independent & low_speed[:, None],
                     "mixed_independent_other_speed": independent & ~low_speed[:, None],
                     "mixed_independent_matched_scenes": independent & match[:, None]}
            for label, view in views.items():
                m, counts = {}, {}
                for j, name in enumerate(METHODS):
                    if (label == "mixed_independent_matched_scenes" and name not in ("original", "counterexamples", "matched_known_low")
                            or label == "mixed_all_six_logical" and j >= 6):
                        continue
                    valid = view & match[:, None] if name == "matched_known_low" else view
                    choice = pick(cube[v, t, j], valid, ranker[j], p["phi_distance"])
                    m[name], counts[name] = metrics(cube[v, t, j], valid, native >= tau, choice, native, comp, names, p["sessions"])
                    if label == "mixed_independent":
                        selected_all[v, t, j] = choice
                contrasts = {}
                if tau == MAIN and label in ("mixed_independent", "mixed_independent_matched_scenes", "mixed_endpoint_radius_2"):
                    for name in counts:
                        if name in ("counterexamples", "matched_known_low"):
                            continue
                        contrasts[f"counterexamples-minus-{name}"] = compare(counts["counterexamples"], counts[name], p["sessions"])
                    if label == "mixed_independent_matched_scenes":
                        contrasts["counterexamples-minus-matched_known_low"] = compare(counts["counterexamples"],
                                                                                       counts["matched_known_low"], p["sessions"])
                metrics_by_method[label] = {"methods": m, "paired_source_session_uncertainty": contrasts}
            centers = p["role"] == 0
            center_hi = native[:, 0] >= tau
            center = {"native_components_mean": dict(zip(names, comp[:, 0].mean(0).tolist(), strict=True)),
                      "native_high_scenes": int(center_hi.sum()), "controls": {}}
            for j, name in enumerate(METHODS[:6]):
                eligible = match if j == MATCH else np.ones(n, bool)
                pred = cube[v, t, j, :, centers].reshape(n)
                center["controls"][name] = {}
                for label, keep in (("full_center", eligible), ("without_targeted_center_alias", eligible & ~(info[:, 8] > 0))):
                    center["controls"][name][label] = {"scenes": int(keep.sum()), "predicted_high": int((keep & pred).sum()),
                                                        "false_pass": int((keep & pred & ~center_hi).sum()),
                                                        "false_fail": int((keep & ~pred & center_hi).sum())}
            expert_index = int(np.flatnonzero(role == 3)[0])
            expert = {"native_high_scenes": int((native[:, expert_index] >= tau).sum()),
                      "native_components_mean": dict(zip(names, comp[:, expert_index].mean(0).tolist(), strict=True)),
                      "native_mean_score_minus_center": float((native[:, expert_index] - native[:, 0]).mean())}
            report[version][str(tau)] = {"insertion_audit": scalar, "views": metrics_by_method,
                                         "center": center, "expert_reference_only": expert}
    return p, independent, physical_alias, cube, selected_all, info_all, insertions, report, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", choices=("main", "transfer"), default="main")
    parser.add_argument("--bank", type=int, choices=(64, 256), required=True)
    parser.add_argument("--v1-dir", type=Path, default=TASK / "runtime/proxy-certificate-v1")
    parser.add_argument("--v2-dir", type=Path, default=TASK / "runtime/proxy-certificate-v2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, choices=range(2, 33), metavar="[2..32]")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(TASK / "runtime") or not out.name.startswith("native_counterexamples") or out.exists():
        raise ValueError("Use a new runtime/native_counterexamples* directory")
    start = monotonic()
    p, independent, physical_alias, decisions, picked, stats, insertions, results, receipt = run(args)
    temp = out.with_name(f".{out.name}-{uuid.uuid4().hex}")
    temp.mkdir()
    try:
        np.savez_compressed(temp / "per_scene.npz", tokens=p["tokens"], logs=p["logs"], sessions=p["sessions"],
                            split=p["split"], query_roles=p["role"], radius=p["radius"], true_native=p["returns_by_protocol"],
                            v1_components=p["v1_components"], v2_components=p["v2_components"], names_v1=p["names"]["v1"],
                            names_v2=p["names"]["v2"], speed_mps=p["aux"][:, 16], canonical=p["canonical"],
                            geometry_nontrivial=p["geometry_nontrivial"], independent=independent, alias=physical_alias,
                            accepted=decisions, selection=picked, insertion_stats=stats, insertion_flags=insertions,
                            insertion_flag_names=["counterexamples", "matched_known_low"],
                            info_names=INFO, thresholds=THRESHOLDS, methods=METHODS, protocols=VERSIONS)
        receipt.update(status="complete", engineering=args.limit is not None, thresholds=THRESHOLDS, main_threshold=MAIN,
                       scalar_by_protocol=SCALAR,
                       tie_policy="good-distance squared + 1e-10 must be strictly smaller than bad-distance squared",
                       mixed_logical_queries=int(np.sum(p["role"] == 2) * len(p["tokens"])),
                       mixed_independent_queries=int(independent.sum()), low_speed_scenes=int((p["aux"][:, 16] < .5).sum()),
                       low_speed_mixed_aliases=int((physical_alias & (p["role"] == 2) & (p["aux"][:, 16] < .5)[:, None]).sum()),
                       per_scene_sha256=sha(temp / "per_scene.npz"), seconds=monotonic() - start, results=results)
        (temp / "summary.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temp.rename(out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(json.dumps({key: value for key, value in receipt.items() if key != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
