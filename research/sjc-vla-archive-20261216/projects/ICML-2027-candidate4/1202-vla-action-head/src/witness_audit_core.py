"""Fit scene-local preference halfspaces without consuming candidate holdout data."""

import numpy as np


METHODS = ("hard", "random_hard", "witness", "hard_matched", "random_matched", "shuffled_witness_matched",
           "expert_matched", "centroid_matched")
VALIDATION = ("high_inside", "low_inside", "inclusion_gap", "high_ambiguous", "low_ambiguous", "all_inside",
              "all_outside", "high_support_all_on_edge", "high_excluded_on_edge", "nontrivial_v", "v_inside",
              "edge_q_gap", "edge_phi_distance", "w_inside", "phi_ties")
POPULATION_COUNTS = ("material_edges", "excludes_any_high", "supports_all_high", "nontrivial_v", "all_v_inside", "all_v_outside",
                     "v_high_tests", "v_high_inside", "v_high_ambiguous", "v_low_tests", "v_low_inside", "v_low_ambiguous")


def groups(values, conf):
    best = values.max()
    high = values >= best - conf["high_drop"] - 1e-12
    low = values <= best - conf["low_drop"] + 1e-12
    enough = high.sum() >= conf["min_per_group"] and low.sum() >= conf["min_per_group"]
    return high, low, enough


def projection(a, b, candidates, min_length):
    delta = a - b
    length = np.linalg.norm(delta, axis=1)
    normal = delta / np.maximum(length, min_length)[:, None]
    offset = np.einsum("ij,ij->i", .5 * (a + b), normal)
    return normal @ candidates.T - offset[:, None], normal, offset, length


def test_regions(scores, high, low, epsilon):
    inside = scores > epsilon
    outside = scores < -epsilon
    ambiguous = ~(inside | outside)
    highs, lows = inside[:, high], inside[:, low]
    out_high = outside[:, high]
    h_rate, l_rate = highs.mean(axis=1), lows.mean(axis=1)
    return np.column_stack((h_rate, l_rate, h_rate - l_rate, ambiguous[:, high].mean(axis=1), ambiguous[:, low].mean(axis=1),
                            inside.all(axis=1), outside.all(axis=1), highs.all(axis=1), out_high.any(axis=1),
                            inside.any(axis=1) & outside.any(axis=1), inside.mean(axis=1), ambiguous.mean(axis=1)))


def edge_order(q):
    left, right = np.triu_indices(len(q), 1)
    forward = q[left] > q[right]
    a, b = np.where(forward, left, right), np.where(forward, right, left)
    return a, b, q[a] - q[b]


def fit_scene(phi_e, q_e, phi_w, q_w, expert, conf, rng):
    """The held-out V ids, geometries and scores are absent from this interface."""
    high, low, enough = groups(q_w, conf)
    centroid = phi_w[high].mean(axis=0)
    distance = np.linalg.norm(phi_w[high, None] - phi_w[None, high], axis=-1)
    medoid = phi_w[high][distance.sum(axis=1).argmin()]
    a, b, gap = edge_order(q_e)
    margin, normal, offset, edge_length = projection(phi_e[a], phi_e[b], phi_w, conf["min_phi_length"])
    epsilon = conf["side_epsilon"]
    qualified = (gap >= conf["edge_delta"] - 1e-12) & (edge_length >= conf["min_phi_length"])
    inside = margin > epsilon
    outside = margin < -epsilon
    occupation = inside.mean(axis=1)
    outside_share = outside.mean(axis=1)
    balanced = qualified & (occupation >= conf["min_w_side_fraction"]) & (outside_share >= conf["min_w_side_fraction"])
    all_high = inside[:, high].all(axis=1)
    wj = inside[:, high].mean(axis=1) - inside[:, low].mean(axis=1) if low.any() else np.zeros(len(gap))
    centroid_margin = normal @ centroid - offset
    centroid_error = float(np.max(np.abs(centroid_margin - margin[:, high].mean(axis=1))))
    if centroid_error > 1e-9 or np.any(all_high & (centroid_margin <= epsilon - 1e-9)):
        raise ValueError("Affine centroid check failed")
    bucket = np.column_stack((np.floor(gap / conf["gap_bin_width"] + 1e-12),
                              np.floor(np.log2(np.maximum(edge_length, conf["min_phi_length"])) / conf["distance_bin_octaves"]),
                              np.floor(occupation / conf["occupation_bin_width"] + 1e-12))).astype(int)
    _, membership, density = np.unique(bucket[balanced], axis=0, return_inverse=True, return_counts=True)
    band = np.full(len(gap), -1, dtype=int)
    band[balanced] = membership
    matchable = balanced.copy()
    matchable[balanced] = density[membership] >= 2
    budget = conf["edge_budget"]
    selected = np.full((len(METHODS), budget), -1, dtype=int)
    shuffled_high, shuffled_low, _ = groups(rng.permutation(q_w), conf)
    if not enough:
        matchable[:] = False
    eligible = np.flatnonzero(qualified)
    ranked = eligible[np.argsort(-gap[eligible], kind="stable")[:budget]]
    random = rng.permutation(eligible)[:budget]
    selected[0, :len(ranked)] = ranked
    selected[1, :len(random)] = random
    usable = np.flatnonzero(matchable)
    # Stable ties use the E order frozen before any score read.
    witness = []
    per_stratum = np.zeros_like(density)
    for edge in usable[np.argsort(-wj[usable], kind="stable")]:
        cell = band[edge]
        if per_stratum[cell] >= density[cell] // 2:
            continue
        witness.append(edge)
        per_stratum[cell] += 1
        if len(witness) == budget:
            break
    witness = np.asarray(witness, dtype=int)
    selected[2, :len(witness)] = witness
    if len(witness):
        shuffle_score = inside[:, shuffled_high].mean(axis=1) - inside[:, shuffled_low].mean(axis=1)
        alternatives = (gap, rng.random(len(gap)), shuffle_score, normal @ expert - offset, centroid_margin)
        for arm, score in enumerate(alternatives, start=3):
            i = 0
            for cell, count in zip(*np.unique(band[witness], return_counts=True), strict=True):
                candidates = usable[band[usable] == cell]
                choice = candidates[np.argsort(-score[candidates], kind="stable")[:count]]
                selected[arm, i:i+count] = choice
                i += count
            if i != len(witness):
                raise ValueError("Matched control lost the witness edge count")
    valid = selected >= 0
    endpoints = np.full((*selected.shape, 2), -1, dtype=np.int16)
    endpoints[valid] = np.column_stack((a[selected[valid]], b[selected[valid]]))
    details = np.full((*selected.shape, 5), np.nan)
    details[valid] = np.column_stack((gap[selected[valid]], edge_length[selected[valid]], occupation[selected[valid]],
                                     wj[selected[valid]], all_high[selected[valid]]))
    strata = np.full((*selected.shape, 3), -1000, dtype=np.int16)
    strata[valid] = bucket[selected[valid]]
    counts = np.array([len(gap), qualified.sum(), balanced.sum(), matchable.sum(), (qualified & all_high).sum(),
                       (balanced & all_high).sum(), high.sum(), low.sum(), len(q_w) - high.sum() - low.sum(), enough], dtype=np.int16)
    return endpoints, details, strata, counts, centroid, medoid, centroid_error


def nearest_geometry(targets, phi_v, rng):
    delta = targets[:, None] - phi_v[None]
    dist = np.linalg.norm(delta, axis=-1)
    nearest = dist.argmin(axis=1)
    random = rng.integers(len(phi_v))
    return np.append(nearest, random), np.r_[dist[np.arange(len(nearest)), nearest], np.nan]


def material_population(phi_e, q_e, phi_v, high, low, conf):
    a, b, gap = edge_order(q_e)
    keep = gap >= conf["edge_delta"] - 1e-12
    margin, _, _, length = projection(phi_e[a[keep]], phi_e[b[keep]], phi_v, conf["min_phi_length"])
    margin = margin[length >= conf["min_phi_length"]]
    inside, outside = (margin > conf["side_epsilon"]), (margin < -conf["side_epsilon"])
    tie = ~(inside | outside)
    return (len(margin), outside[:, high].any(axis=1).sum(), inside[:, high].all(axis=1).sum(),
            (inside.any(axis=1) & outside.any(axis=1)).sum(), inside.all(axis=1).sum(), outside.all(axis=1).sum(),
            len(margin) * high.sum(), inside[:, high].sum(), tie[:, high].sum(), len(margin) * low.sum(),
            inside[:, low].sum(), tie[:, low].sum())


def validation_scene(phi_e, endpoints, details, phi_v, q_v, conf):
    high, low, enough = groups(q_v, conf)
    output = np.full((*endpoints.shape[:2], len(VALIDATION)), np.nan)
    joint = np.full((len(METHODS), 3), np.nan)
    entries = endpoints[..., 0] >= 0
    a, b = endpoints[entries].T
    if not len(a):
        return output, joint, high, low, enough
    margin, _, _, length = projection(phi_e[a], phi_e[b], phi_v, conf["min_phi_length"])
    aligned = details[entries]
    if not np.allclose(aligned[:, 1], length, rtol=0, atol=1e-12):
        raise ValueError("Held-out edge geometry changed")
    # Record geometric outcomes and available single-group rates even when a two-group contrast is undefined.
    inside, outside = margin > conf["side_epsilon"], margin < -conf["side_epsilon"]
    ambiguous = ~(inside | outside)
    results = np.full((len(a), len(VALIDATION)), np.nan)
    if low.any():
        flags = test_regions(margin, high, low, conf["side_epsilon"])
        results[:, :11] = flags[:, :11]
    else:
        results[:, 0] = inside[:, high].mean(axis=1)
        results[:, 3] = ambiguous[:, high].mean(axis=1)
        results[:, 5:11] = np.column_stack((inside.all(axis=1), outside.all(axis=1), inside[:, high].all(axis=1),
                                            outside[:, high].any(axis=1), inside.any(axis=1) & outside.any(axis=1), inside.mean(axis=1)))
    results[:, 11:14] = aligned[:, :3]
    results[:, 14] = ambiguous.mean(axis=1)
    output[entries] = results
    expanded = np.zeros((*entries.shape, len(phi_v)), dtype=bool)
    expanded[entries] = inside
    for arm in np.flatnonzero(entries.any(axis=1)):
        intersection = expanded[arm, entries[arm]].all(axis=0)
        high_rate = intersection[high].mean()
        low_rate = intersection[low].mean() if low.any() else np.nan
        joint[arm] = (high_rate, low_rate, high_rate - low_rate)
    return output, joint, high, low, enough
