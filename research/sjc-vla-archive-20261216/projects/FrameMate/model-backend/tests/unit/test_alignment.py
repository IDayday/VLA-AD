import numpy as np
import pytest

from framing.alignment import alignment_features, aligned_box
from framing.composition import CENTER_TOLERANCE, box_guidance


FRAME = np.full((48, 64, 3), 128, np.uint8)
GRID = np.zeros((256, 3, 3), np.float32)
MOVE = ((.15, .05, 1.05, .95), .55)
HOLD = ((.02, .1, .92, .9), .52)
STRONG_MOVE = ((.25, .05, 1.15, .95), .55)


def rule(proposals):
    return dict(coefficients=np.zeros_like(alignment_features(proposals, FRAME, GRID)),
                bias=1., threshold=0., max_shift=.14)


def test_alignment_prefers_an_existing_ranked_hold_box():
    proposals = [MOVE, HOLD]
    assert aligned_box(proposals, FRAME, GRID, rule(proposals), CENTER_TOLERANCE) == HOLD[0]


def test_alignment_preserves_scale_when_recentering():
    adjusted = box_guidance(aligned_box([MOVE], FRAME, GRID, rule([MOVE]), CENTER_TOLERANCE))
    assert adjusted["direction"] == "hold"
    assert adjusted["box"] == pytest.approx(dict(left=.05, top=.05, right=.95, bottom=.95))


def test_large_pan_and_negative_gate_preserve_unic_decision():
    assert aligned_box([STRONG_MOVE], FRAME, GRID, rule([MOVE]), CENTER_TOLERANCE) == STRONG_MOVE[0]
    closed = rule([MOVE]) | {"bias": -1.}
    assert aligned_box([MOVE], FRAME, GRID, closed, CENTER_TOLERANCE) == MOVE[0]
