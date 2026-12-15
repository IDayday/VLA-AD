"""Paired recording-level endpoint estimators with equal-weight alternatives."""
import numpy as np


COMPARISONS = ("local_optimal_768", "spread_paid_768", "joint_paid_only_768", "best_fixed")


def bootstrap(recordings):
    groups = np.unique(recordings)
    assignment = groups[:, None] == recordings[None, :]
    sampled = np.random.default_rng(20261229).integers(len(groups), size=(10_000, len(groups)))
    size = assignment.sum(axis=1)

    def summarize(value):
        sums = assignment @ value
        recording_rates = sums / size
        anchor_draws = sums[sampled].sum(axis=1) / size[sampled].sum(axis=1)
        recording_draws = recording_rates[sampled].mean(axis=1)
        return {"anchor_weighted": float(value.mean()), "recording_equal": float(recording_rates.mean()),
                "anchor_weighted_ci95": np.quantile(anchor_draws, [.025, .975]).tolist(),
                "recording_equal_ci95": np.quantile(recording_draws, [.025, .975]).tolist()}

    return summarize


def endpoint_arrays(a, truth, modes):
    progress, feasibility, recording = (a[f"test_{k}"] for k in ("progress", "feasible", "recordings"))
    canonical = a["test_canonical"]
    empty = ~feasibility.any(axis=1)
    allowed = feasibility.copy()
    allowed[empty] = canonical[empty] & (progress[empty] == progress[empty].max(axis=1, keepdims=True))
    fastest = progress.max(axis=1, keepdims=True)
    n = truth.shape[0]
    if not (truth.shape == (n, 6, 10) and progress.shape == allowed.shape == (n, 10)):
        raise ValueError("Endpoints must compare aligned worlds, anchors and original slots")
    codes = np.arange(10)
    rowid = np.arange(n)
    # True-best references are used only after the test truth gate.
    real = truth.mean(axis=1)
    oracle = np.lexsort((np.broadcast_to(codes, progress.shape), -progress, np.where(allowed, real, np.inf)), axis=1)[:, 0]
    slowest = np.lexsort((np.broadcast_to(codes, progress.shape), np.where(allowed, progress, np.inf)), axis=1)[:, 0]
    unrestricted_oracle = np.lexsort((np.broadcast_to(codes, progress.shape), -progress, np.where(canonical, real, np.inf)), axis=1)[:, 0]
    all_modes = modes + ["oracle_unrestricted", "oracle_restricted", "slowest_feasible"]
    sums = bootstrap(recording)
    choices = {name: (a[f"picks__{name}"], a[f"restricted__{name}"]) for name in modes}
    choices.update(oracle_unrestricted=(unrestricted_oracle[None, :], None), oracle_restricted=(None, oracle[None, :]),
                   slowest_feasible=(None, slowest[None, :]))
    data = {}
    anchor_values = [dict(), dict()]
    for name in all_modes:
        data[name] = {}
        for j, (kind, pick) in enumerate(zip(("unrestricted", "progress_restricted"), choices[name])):
            if pick is None:
                continue
            if pick.shape[1] != n or (j == 1 and not np.all(allowed[rowid, pick])):
                raise ValueError(f"Invalid frozen choice {name} {kind}")
            failed = real[rowid, pick]
            ok_progress = feasibility[rowid, a["test_aliases"][rowid, pick]]
            anchor_values[j][name] = failed.mean(axis=0)
            data[name][kind] = {"failure": sums(failed.mean(axis=0)), "progress_ge_80": sums(ok_progress.mean(axis=0)),
                                "forward_x_m": sums(progress[rowid, pick].mean(axis=0)), "training_streams": len(pick),
                                "chosen_failure_bits_sum_over_streams": int(np.rint(6 * failed.sum())),
                                "chosen_worlds_sum_over_streams": int(6 * n * len(pick)),
                                "per_stream_failure_rate": failed.mean(axis=1).tolist()}
    contrasts = {kind: {f"joint_gbs_768_minus_{other}": sums(value["joint_gbs_768"] - value[other])
                        for other in COMPARISONS}
                 for kind, value in zip(("unrestricted", "progress_restricted"), anchor_values)}
    return {"anchors": n, "recordings": int(len(np.unique(recording))), "worlds_per_anchor": 6,
            "world_opportunities_per_stream": n * 6, "original_slots_per_anchor": 10,
            "confirmation_feedback_cells": int(truth.size), "canonical_feedback_cells": int(6 * canonical.sum()),
            "anchors_with_any_slot_failure_difference": int((real.max(axis=1) != real.min(axis=1)).sum()),
            "anchors_with_any_feasible_slot_failure_difference": int(((np.where(allowed, real, -1.).max(axis=1) != np.where(allowed, real, 2.).min(axis=1)) & ~empty).sum()),
            "anchors_with_an_empty_feasible_set": int(empty.sum()), "minimum_feasible_slots": int(feasibility.sum(axis=1).min()),
            "maximum_feasible_slots": int(feasibility.sum(axis=1).max()), "repeated_streams_counted_as_independent": False,
            "failure_contrasts": contrasts, "modes": data}
