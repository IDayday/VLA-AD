"""Finish the frozen 24-head report, retaining the original scoring code and receipts."""
import numpy as np

import first_objective_confirmation as experiment
from qwen_final_report import hard_units


def unpack_checked_groups(rows, selected, cohort):
    # load_mapping keys the verified pairs by the two first-stage tokens.
    # The two-stage reducer accepts one (token, token, pairs) triple per group.
    triples = {key: (*key, pairs) for key, pairs in selected.items()}
    if len(triples) != 225 or set(rows) != set(cohort):
        raise ValueError("Incomplete official NavHard inputs")
    scores, first, second, recordings = hard_units(rows, triples, cohort)
    if scores.shape != (225,) or not np.isfinite(scores).any():
        raise ValueError("No valid official NavHard groups")
    return scores, first, second, recordings


if __name__ == "__main__":
    experiment.hard_units = unpack_checked_groups
    experiment.report()
