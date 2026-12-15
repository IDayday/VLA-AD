import numpy as np
import pytest

from framing.ranking import box_guidance, proposal_features, select_index
from training.reframing.ranker import ordered_pairs


LEFT = [-.2, 0., .8, 1.]
RIGHT = [.2, 0., 1.2, 1.]
CENTER = [0., 0., 1., 1.]
PROPOSALS = [(LEFT, .7), (RIGHT, .65), (CENTER, .6)]


def test_selector_preserves_original_rank_when_scores_tie():
    feature_count = proposal_features(PROPOSALS).shape[1]
    tied = {"coefficients": [0.] * feature_count, "margin": .25}
    assert select_index(PROPOSALS) == 0
    assert select_index(PROPOSALS, "learned", tied) == 0
    assert select_index([], "learned", tied) is None


def test_margin_and_existing_box_are_identical_for_json_and_runtime_tuples():
    coefficients = np.zeros(proposal_features(PROPOSALS).shape[1])
    coefficients[1] = 1.  # explicit upstream rank feature [0, .25, .5]
    weights = {"coefficients": coefficients.tolist(), "margin": .25}
    for proposals in (PROPOSALS, [[list(b), s] for b, s in PROPOSALS]):
        choice = select_index(proposals, "learned", weights)
        assert box_guidance(proposals[choice][0])["direction"] == "hold"
        assert select_index(proposals[:2], "learned", weights) == 0


def test_direction_wins_and_ambiguous_or_unreachable_examples_are_skipped():
    assert ordered_pairs(PROPOSALS, CENTER, "right") == [(1, 0), (1, 2)]
    assert ordered_pairs(PROPOSALS, [-.1, -.1, .8, .8], "up") == []
    near = [-.001, 0., .999, 1.]
    assert ordered_pairs([(CENTER, .8), (near, .7)], CENTER, "hold") == []
    small = [.2, .2, .8, .8]
    assert ordered_pairs([(CENTER, .8), (small, .7)], CENTER, "hold") == [(0, 1)]


def test_invalid_selector_has_actionable_error():
    with pytest.raises(ValueError, match="Unknown UNIC"):
        select_index(PROPOSALS, "invalid")


@pytest.mark.parametrize(("boxes", "expected"), [
    ([], None),
    ([CENTER, LEFT, LEFT], 0),                   # two agreeing boxes are insufficient
    ([CENTER, LEFT, LEFT, RIGHT], 0),            # tie
    ([CENTER, LEFT, LEFT, RIGHT, RIGHT], 0),     # moving votes split across directions
    ([CENTER, RIGHT, LEFT, LEFT, LEFT], 2),      # first box with the winning direction
    ([LEFT, RIGHT, CENTER, CENTER, CENTER], 2),
    ([LEFT, RIGHT, RIGHT, RIGHT, CENTER], 0),    # never change between two move directions
    ([CENTER, CENTER, CENTER, LEFT, LEFT], 0),
    ([LEFT, CENTER, CENTER], 0),
])
def test_stop_vote_uses_a_majority_of_at_least_three_for_stop_move_reversals(boxes, expected):
    proposals = [(b, 1 - .05 * i) for i, b in enumerate(boxes)]
    assert select_index(proposals, "stop_vote") == expected
