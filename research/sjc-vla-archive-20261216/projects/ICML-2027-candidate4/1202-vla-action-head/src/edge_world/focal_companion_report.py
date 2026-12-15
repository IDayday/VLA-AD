"""Pair direct focal and companion effects on the exact frozen real recordings."""

from itertools import combinations
from functools import lru_cache

import numpy as np

from export import read, teacher, write_json
from external_scorer import values
from focal_companion_roster import HOME, NAMES, RECORDING_COUNTS, bind, checked, freeze


@lru_cache(maxsize=3)
def bootstrap(groups):
    recordings, back, counts = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(271732)
    draw = rng.multinomial(len(recordings), np.full(len(recordings), 1 / len(recordings)), size=10000)
    return back, draw, draw @ counts


def intervals(values, groups):
    back, draw, denominator = bootstrap(tuple(groups))
    means = np.bincount(back, weights=values, minlength=draw.shape[1])
    sample = (draw @ means) / denominator
    return {"value": float(values.mean()), "recording_CI95": np.quantile(sample, [.025, .975]).tolist()}


def effect(a, groups, scale=1.):
    arr = np.asarray(a, np.float64) * scale
    same_axes = tuple(range(1, arr.ndim))
    return {"signed": intervals(arr.mean(axis=same_axes), groups),
            "mean_absolute": intervals(np.abs(arr).mean(axis=same_axes), groups),
            "absolute_q50_q95": np.quantile(np.abs(arr), [.5, .95]).tolist()}


def take_focal(tensor, ids):
    if tensor.ndim!=6 or ids.shape!=(tensor.shape[0],tensor.shape[2]):
        raise ValueError("Expected observation, fit, focal, context, focal-source and slot axes")
    return np.take_along_axis(tensor, ids[:, None, :, None, None, None], axis=-1).squeeze(-1)


def rank_metrics(scores, focals, groups):
    ordering = np.argsort(-scores, axis=-1, kind="stable")
    ranks = np.argsort(ordering, axis=-1, kind="stable") + 1
    f = take_focal(ranks, focals)
    overall = (ordering[:, :, :, 0, 0, 0] != ordering[:, :, :, 1, 1, 0])
    effects = {
        "focal_rank_delta_T_companions": effect(f[..., 0, 1] - f[..., 0, 0], groups),
        "focal_rank_delta_S_companions": effect(f[..., 1, 1] - f[..., 1, 0], groups),
        "focal_rank_delta_keep_T": effect(f[..., 1, 0] - f[..., 0, 0], groups),
        "focal_rank_delta_keep_S": effect(f[..., 1, 1] - f[..., 0, 1], groups),
        "top_slot_changed_between_original_complete_banks_percent": effect(overall, groups, 100)["signed"],
        "new_focal_top1_by_bank": [[effect(f[..., c, a] == 1, groups, 100)["signed"] for a in (0, 1)] for c in (0, 1)],
    }
    pair = np.array(list(combinations(range(64), 2)))
    x, y = (pair[:, k] for k in (0, 1))
    keep = (focals[:, :, None] != x) & (focals[:, :, None] != y)
    for c, label in [(0, "teacher"), (1, "student")]:
        diff = (ranks[..., c, 0, x] < ranks[..., c, 0, y]) != (ranks[..., c, 1, x] < ranks[..., c, 1, y])
        flips = np.sum(diff & keep[:, None], axis=-1) / keep.sum(axis=-1)[:, None]
        top = ordering[..., c, 0, 0] != ordering[..., c, 1, 0]
        effects[label + "_fixed_companion_pair_sort_reversal_percent"] = effect(flips, groups, 100)["signed"]
        effects[label + "_fixed_companion_top_slot_change_percent"] = effect(top, groups, 100)["signed"]
    return effects


def decompositions(tensor, ids, groups):
    v = take_focal(tensor, ids).astype(np.float64)
    tt, ts, st, ss = (v[..., c, a] for c, a in ((0, 0), (0, 1), (1, 0), (1, 1)))
    geometry_t, geometry_s = ts - tt, ss - st
    companion_t, companion_s = st - tt, ss - ts
    geometry = (geometry_t + geometry_s) / 2
    companion = (companion_t + companion_s) / 2
    interaction = geometry_s - geometry_t
    if not np.allclose(geometry + companion, ss - tt, atol=1e-14, rtol=0):
        raise ValueError("Declared focal and companion effects did not recompose the observed diagonal difference")
    changes = {"focal_at_teacher_companions": geometry_t, "focal_at_student_companions": geometry_s,
               "companion_for_unchanged_teacher_focal": companion_t, "companion_for_unchanged_student_focal": companion_s,
               "focal_main": geometry, "companion_main": companion, "interaction": interaction, "SS_minus_TT": ss - tt}
    result = {name: effect(shift, groups, 100) for name, shift in changes.items()}
    result["signed_companion_main_minus_signed_focal_main"] = effect(companion - geometry, groups, 100)["signed"]
    result["absolute_companion_main_minus_absolute_focal_main"] = effect(np.abs(companion) - np.abs(geometry), groups, 100)["signed"]
    result["absolute_companion_larger_percent"] = effect(np.abs(companion) > np.abs(geometry), groups, 100)["signed"]
    return {"cells_mean": {k: effect(cell, groups, 100)["signed"] for k, cell in (("TT", tt), ("TS", ts), ("ST", st), ("SS", ss))},
            "score_effects_in_soft_points": result, "rank_effects": rank_metrics(tensor, ids, groups)}


def main():
    frozen = freeze()
    p = HOME / "actual-complete.json"
    outcome = read(p)
    original = checked(outcome["whole_physical_cells"])
    rows = read(checked(frozen["held_rows"]))
    with np.load(original, allow_pickle=False) as f:
        tensor, tokens, geometry = (f[key] for key in ("cells_logits", "tokens", "focal_geometry"))
    if tokens.tolist() != [r["raw"]["token"] for r in rows] or not outcome["both_complete_original_diagonals_exact"]:
        raise ValueError("Changed exact production observations or original score proof")
    held_count, arms, focal, c, a, slots, logits = tensor.shape
    if (held_count, arms, focal, c, a, slots, logits) != (220, 4, 4, 2, 2, 64, 6):
        raise ValueError("Unexpected production cube")
    scores = values(tensor.reshape(-1, slots, logits)).reshape(held_count, arms, focal, c, a, slots, 2)
    indices = np.array([r["focal_slots"] for r in rows])
    axis = np.array([r["kind"] for r in rows])
    recording = np.array([r["recording"] for r in rows])
    report = {}
    for scope, total in RECORDING_COUNTS.items():
        choose = axis == scope
        clusters = recording[choose]
        if len(set(clusters)) != total or int(choose.sum()) != 4 * total:
            raise ValueError("A true source recording lost one of its frozen representative frames")
        results, by_seed, six = {}, {}, {}
        for bone, k in (("release", (0, 1)), ("sft-g2", (2, 3))):
            results[bone], by_seed[bone], six[bone] = {}, {}, {}
            for index, version in enumerate(("soft W4S-v1", "soft W4S-v2 author comfort 2.1")):
                z = np.take(scores[choose][..., index], k, axis=1)
                result = decompositions(z, indices[choose], clusters)
                results[bone][version] = result
                by_seed[bone][version] = {NAMES[seed]: decompositions(scores[choose][:, seed:seed + 1, :, :, :, :, index],
                                                                 indices[choose], clusters)["score_effects_in_soft_points"] for seed in k}
            raw = tensor[choose][:, k]
            for component, key in enumerate(teacher.KEYS):
                focal_logit = take_focal(raw[..., component], indices[choose]).astype(np.float64)
                tt, ts, st, ss = (focal_logit[..., c, a] for c, a in ((0, 0), (0, 1), (1, 0), (1, 1)))
                six[bone][key] = {"focal": effect(((ts - tt) + (ss - st))/2, clusters),
                                  "companion": effect(((st - tt) + (ss - ts))/2, clusters),
                                  "interaction": effect(ss - st - ts + tt, clusters)}
            by_seed[bone]["physical_focal_slot_difference"] = {
                name: np.quantile(geometry[choose][:, k, :, i], [.05, .5, .95, 1.]).tolist()
                for i, name in enumerate(("ADE_m", "final_position_m", "mean_abs_circular_yaw_rad"))}
        report[scope] = {"scenes": int(choose.sum()), "source_recordings": total, "fixed_unchanged_slots_per_experiment": 63,
                         "result_by_backbone_mean_two_seeds_and_four_focal_slots": results, "by_seed": by_seed, "native_component_logits": six}
    write_json(HOME / "paired-effects.json", {"frozen": bind(HOME / "frozen.json"), "native_teacher_inference": bind(p),
               "complete_diagonal_physical_identity": True, "signed_axes": {"T": "original teacher physical trajectory/bank",
               "S": "original student physical trajectory/bank", "cell_order": "companion source then focal source"},
               "exact_interpretation_scope": "Direct frozen soft-scoring sensitivity on held observations, conditional on the supplied bank and geometry; no downstream retraining allocation",
               "by_independent_panels": report})
    for scope, group in report.items():
        for backbone, results in group["result_by_backbone_mean_two_seeds_and_four_focal_slots"].items():
            for protocol, item in results.items():
                score = item["score_effects_in_soft_points"]
                print(scope, backbone, protocol, {k: score[k] for k in ("focal_main", "companion_main", "interaction")}, flush=True)


if __name__ == "__main__":
    main()
